import json
import logging
import sys
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ai_service.core.config import Settings
from ai_service.knowledge.schemas import (
    SimilaritySearchResult,
    VectorDocumentMetadata,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand
from ai_service.prompt.schemas import PromptTemplate
from ai_service.prompt.service import PromptService
from ai_service.rag.application.agentic_ask_use_case import AgenticAskUseCase
from ai_service.rag.application.ask_command import AskCommand
from ai_service.rag.application.ask_use_case import AskUseCase
from ai_service.rag.application.command.agentic_ask_command import AgenticAskCommand
from ai_service.rag.application.conversational_query_rewriter_service import (
    ConversationalQueryRewriter,
)
from ai_service.rag.application.critique_generator_service import (
    CRITIQUE_PROMPT_NAME,
    DEFAULT_TENANT,
    MAX_CHUNK_TEXT_CHARS,
    MAX_CONTEXT_CHUNKS,
    MAX_TOTAL_CONTEXT_CHARS,
    CritiqueGeneratorService,
)
from ai_service.rag.application.filter.rag_content_validator import RagContentValidator
from ai_service.rag.application.filter.secret_pii_scanner import SecretPiiScanner
from ai_service.rag.application.hybrid_search_use_case import (
    HybridSearchResult,
    HybridSearchUseCase,
)
from ai_service.rag.application.query_refiner_service import QueryRefinerService
from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import IterationBudget


def _make_chunk(
    doc_id: str,
    file_name: str,
    chunk_index: int,
    text: str,
    *,
    parent_chunk_id: str | None = None,
    parent_text: str | None = None,
    score: float = 0.9,
) -> SimilaritySearchResult:
    return SimilaritySearchResult(
        text=text,
        score=score,
        metadata=VectorDocumentMetadata(
            document_id=doc_id,
            file_name=file_name,
            chunk_index=chunk_index,
            parent_chunk_id=parent_chunk_id,
            parent_text=parent_text,
        ),
    )


def _make_gateway(
    tokens: list[str],
    captured: list[GatewayCallCommand] | None = None,
) -> MagicMock:
    gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(command: GatewayCallCommand) -> AsyncIterator[str]:
        if captured is not None:
            captured.append(command)
        for token in tokens:
            yield token

    gateway.stream.side_effect = fake_stream
    return gateway


def _make_prompt_template() -> PromptTemplate:
    return PromptTemplate.create(
        "rag-qa-system",
        "CONTEXT_START\n{{context}}\nCONTEXT_END\nDate: {{currentDate}}",
        ["context", "currentDate"],
    )


@pytest.mark.asyncio
async def test_ac1_parent_text_800_chars_beyond_200_and_five_unique_sources():
    """수용 기준 1:
    Given parent_text가 800자이고 200자 이후에 핵심 수치("연차 15일")가 포함된
          청크 5건(서로 다른 parent_chunk_id)으로 생성된 답변을 평가할 때
    When CritiqueGeneratorService.generate가 실행되면
    Then LlmGatewayService.stream에 전달되는 사용자 프롬프트에 [출처 1:부터 [출처 5:까지
         모든 고유 출처와 200자 이후 핵심 수치("연차 15일")가 누락 없이 포함된다.
    """
    chunks: list[SimilaritySearchResult] = []
    for i in range(5):
        marker = f"핵심조항-{i} 연차 15일"
        prefix = "가" * 350
        suffix = "나" * (800 - len(prefix) - len(marker))
        parent_text = f"{prefix}{marker}{suffix}"
        assert len(parent_text) == 800

        chunks.append(
            _make_chunk(
                doc_id=f"doc-{i}",
                file_name=f"hr_policy_{i}.pdf",
                chunk_index=i,
                text=f"짧은 자식 청크 {i}",
                parent_chunk_id=f"parent-{i}",
                parent_text=parent_text,
                score=0.95 - i * 0.02,
            )
        )

    captured: list[GatewayCallCommand] = []
    gateway = _make_gateway(
        ['{"answered": true, "missing": [], "nextQuery": "", "confidence": 0.95}'],
        captured=captured,
    )
    service = CritiqueGeneratorService(gateway)

    critique = await service.generate(
        "연차 일수는 며칠인가요?",
        "연차는 15일입니다. [출처 5]",
        chunks,
        tenant="acme",
    )

    assert critique.is_satisfied(0.9) is True
    assert critique.get_confidence() == 0.95
    assert len(captured) == 1
    user_prompt = captured[0].messages[1].content

    for i in range(5):
        assert f"[출처 {i + 1}: hr_policy_{i}.pdf (섹션 {i + 1})]" in user_prompt
        assert f"핵심조항-{i} 연차 15일" in user_prompt
        assert f"짧은 자식 청크 {i}" not in user_prompt

    # 답변 생성기(AskUseCase._build_rag_messages)의 컨텍스트 구성과 정확히 일치하는지 검증
    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = _make_prompt_template()
    ask_use_case = AskUseCase(
        llm_gateway=gateway,
        hybrid_search=AsyncMock(spec=HybridSearchUseCase),
        get_active_prompt=prompt_service,
        llm_cache=AsyncMock(),
        semantic_cache=AsyncMock(),
        settings=Settings(semantic_cache_enabled=False),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=MagicMock(spec=ConversationSessionRepository),
        query_rewriter=MagicMock(spec=ConversationalQueryRewriter),
        critique_generator=service,
    )
    rag_messages = await ask_use_case._build_rag_messages("연차 일수는?", chunks, None, None)
    rendered_system = rag_messages[0].content
    rag_context = rendered_system.split("CONTEXT_START\n", 1)[1].split("\nCONTEXT_END", 1)[0]

    assert CritiqueGeneratorService._build_context_summary(chunks) == rag_context


def test_ac2_dedup_same_parent_chunk_id_contiguous_interleaved_and_empty_fallbacks():
    """수용 기준 2:
    Given 동일한 parent_chunk_id를 공유하는 자식 청크 3건과 다른 부모 청크 1건(총 4건)이
          검색 결과로 전달될 때
    When CritiqueGeneratorService._build_context_summary가 컨텍스트를 구성하면
    Then 동일 부모 청크는 1건([출처 1: ...])으로 중복 제거되고 4번째 청크가 [출처 2: ...]로
         포함되어 모든 고유 부모 근거가 보존된다.
    """
    contiguous_chunks = [
        _make_chunk("doc-1", "hr.pdf", 0, "c0", parent_chunk_id="parent-A", parent_text="부모 A"),
        _make_chunk("doc-1", "hr.pdf", 1, "c1", parent_chunk_id="parent-A", parent_text="부모 A"),
        _make_chunk("doc-1", "hr.pdf", 2, "c2", parent_chunk_id="parent-A", parent_text="부모 A"),
        _make_chunk("doc-2", "fin.pdf", 5, "c3", parent_chunk_id="parent-B", parent_text="부모 B"),
    ]
    assert CritiqueGeneratorService._build_context_summary(contiguous_chunks) == (
        "[출처 1: hr.pdf (섹션 1)]\n부모 A\n\n[출처 2: fin.pdf (섹션 6)]\n부모 B"
    )

    # 교차 배치([A, B, A, A])에서도 첫 등장 순서와 첫 번째 섹션 번호를 보존해야 함
    interleaved_chunks = [
        _make_chunk("doc-1", "hr.pdf", 2, "c0", parent_chunk_id="parent-A", parent_text="부모 A"),
        _make_chunk("doc-2", "fin.pdf", 0, "c1", parent_chunk_id="parent-B", parent_text="부모 B"),
        _make_chunk("doc-1", "hr.pdf", 7, "c2", parent_chunk_id="parent-A", parent_text="부모 A"),
        _make_chunk("doc-1", "hr.pdf", 9, "c3", parent_chunk_id="parent-A", parent_text="부모 A"),
    ]
    assert CritiqueGeneratorService._build_context_summary(interleaved_chunks) == (
        "[출처 1: hr.pdf (섹션 3)]\n부모 A\n\n[출처 2: fin.pdf (섹션 1)]\n부모 B"
    )

    # 빈 문자열 parent_chunk_id/parent_text도 None과 동일하게 폴백 처리
    empty_meta_chunks = [
        _make_chunk("doc-1", "a.pdf", 1, "자식 본문 1", parent_chunk_id="", parent_text=""),
        _make_chunk("doc-1", "a.pdf", 1, "중복 무시", parent_chunk_id="", parent_text=""),
        _make_chunk("doc-1", "a.pdf", 2, "자식 본문 2", parent_chunk_id="", parent_text=""),
    ]
    assert CritiqueGeneratorService._build_context_summary(empty_meta_chunks) == (
        "[출처 1: a.pdf (섹션 2)]\n자식 본문 1\n\n[출처 2: a.pdf (섹션 3)]\n자식 본문 2"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["claude", "gemini", "groq", "ollama", "openai"])
async def test_ac3_gateway_unification_across_all_providers_with_openai_key(provider: str):
    """수용 기준 3:
    Given Settings(openai_api_key="sk-live-key", llm_provider=...)로
          CritiqueGeneratorService를 초기화했을 때
    When generate(question, answer, chunks, tenant="acme")를 호출하면
    Then ChatOpenAI 직접 호출 없이 주입된 LlmGatewayService.stream이
         feature="rag-critique", tenant="acme"인 GatewayCallCommand로 1회 호출된다.
    """
    captured: list[GatewayCallCommand] = []
    # 스트리밍 토큰이 여러 조각으로 분할되어 전달되는 실제 시나리오 검증
    split_tokens = [
        '{"answered": ',
        "true, ",
        '"missing": [], ',
        '"nextQuery": "", ',
        '"confidence": 0.91}',
    ]
    gateway = _make_gateway(split_tokens, captured=captured)
    settings = Settings(openai_api_key="sk-live-key", llm_provider=provider)
    chunks = [_make_chunk("doc-1", "guide.pdf", 0, "가이드 본문")]

    with patch.dict(sys.modules, {"langchain_openai": None}):
        # rag_composition.py와 동일한 위치 인자 호출 호환성 검증
        service = CritiqueGeneratorService(gateway, settings)
        critique = await service.generate("질문", "답변", chunks, tenant="acme")

    assert critique.get_confidence() == 0.91
    assert critique.is_satisfied(0.9) is True
    assert gateway.stream.call_count == 1
    assert len(captured) == 1
    assert captured[0].feature == CRITIQUE_PROMPT_NAME
    assert captured[0].tenant == "acme"
    assert len(captured[0].messages) == 2
    assert captured[0].messages[0].role == "system"
    assert captured[0].messages[1].role == "user"


@pytest.mark.asyncio
@pytest.mark.parametrize("tenant", [None, ""])
async def test_ac3_empty_or_none_tenant_defaults_to_default_tenant(tenant: str | None):
    captured: list[GatewayCallCommand] = []
    gateway = _make_gateway(
        ['{"answered": true, "missing": [], "nextQuery": "", "confidence": 0.8}'],
        captured=captured,
    )
    service = CritiqueGeneratorService(gateway)
    chunks = [_make_chunk("doc-1", "guide.pdf", 0, "가이드 본문")]

    await service.generate("질문", "답변", chunks, tenant=tenant)

    assert len(captured) == 1
    assert captured[0].feature == CRITIQUE_PROMPT_NAME
    assert captured[0].tenant == DEFAULT_TENANT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "answer"),
    [
        ([], "검색 없이 생성된 답변입니다."),
        ([_make_chunk("doc-1", "guide.pdf", 0, "본문")], ""),
        ([_make_chunk("doc-1", "guide.pdf", 0, "본문")], "   "),
        ([_make_chunk("doc-1", "guide.pdf", 0, "본문")], "\n\t  \r\n"),
        ([], "   "),
    ],
)
async def test_ac4_early_fallback_without_gateway_call_on_empty_inputs(
    chunks: list[SimilaritySearchResult],
    answer: str,
):
    """수용 기준 4:
    Given 경계 케이스로 검색 청크가 비어 있거나(chunks=[]) 생성 답변이 공백(answer="   ")일 때
    When CritiqueGeneratorService.generate를 호출하면
    Then LlmGatewayService.stream을 호출하지 않고 즉시
         answered=False, confidence=0.0, missing=[], next_query=""를 반환한다.
    """
    gateway = _make_gateway(
        ['{"answered": true, "missing": [], "nextQuery": "", "confidence": 0.99}']
    )
    service = CritiqueGeneratorService(gateway)

    critique = await service.generate("질문", answer, chunks, tenant="acme")

    gateway.stream.assert_not_called()
    assert critique.is_satisfied(0.0) is False
    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""


def test_ac5_parse_critique_extra_braces_code_fences_and_field_normalization():
    """수용 기준 5:
    Given 경계 케이스로 LLM이 앞뒤 설명문에 별도 중괄호를 섞어 응답했을 때
    When CritiqueGeneratorService._parse_critique가 응답을 파싱하면
    Then 폴백(0.0)으로 떨어지지 않고 정상 추출 및 필드 정규화를 수행한다.
    """
    service = CritiqueGeneratorService(_make_gateway([]))

    # 1. 수용 기준 5 원문 케이스
    raw = (
        '참고 {초안}입니다. '
        '{"answered": true, "missing": ["  세부 조항 ", "", "세부 조항"], '
        '"nextQuery": "  세부 조항  ", "confidence": 0.88} '
        "확인 {끝}"
    )
    critique = service._parse_critique(raw)
    assert critique.is_satisfied(0.8) is True
    assert critique.get_confidence() == 0.88
    assert critique.get_missing() == ["세부 조항"]
    assert critique.get_next_query() == "세부 조항"

    # 2. 앞쪽 코드블록에 비평 JSON이 없고 두 번째 대문자 ```JSON 블록에 있는 경우
    multi_fence_raw = (
        "```text\n설명 {참고}\n```\n"
        "```JSON\n"
        '{"answered": false, "missing": ["  항목 1 ", "항목 2", "항목 1", "   "], '
        '"nextQuery": "  추가 검색  ", "confidence": 0.65}\n'
        "```"
    )
    critique2 = service._parse_critique(multi_fence_raw)
    assert critique2.is_satisfied(0.0) is False
    assert critique2.get_confidence() == 0.65
    assert critique2.get_missing() == ["항목 1", "항목 2"]
    assert critique2.get_next_query() == "추가 검색"

    # 3. 코드블록에는 비평 JSON이 없고 코드블록 바깥에 비평 JSON이 있는 경우
    outside_fence_raw = (
        "```text\n단순 메모\n```\n"
        '평가 결과: {"answered": true, "missing": [], "nextQuery": "", "confidence": 1}'
    )
    critique3 = service._parse_critique(outside_fence_raw)
    assert critique3.is_satisfied(1.0) is True
    assert critique3.get_confidence() == 1.0

    # 4. JSON 문자열 값 내부에 중괄호가 포함된 경우 및 비정상 타입 필드 정제
    mixed_types_raw = (
        '{"answered": "true", '
        '"missing": [123, null, {"k": "v"}, "  {필수} 조항 ", "{필수} 조항", "항목 B"], '
        '"nextQuery": 42, "confidence": 0}'
    )
    critique4 = service._parse_critique(mixed_types_raw)
    assert critique4.is_satisfied(0.0) is False  # answered가 bool True가 아니므로 False
    assert critique4.get_missing() == ["{필수} 조항", "항목 B"]
    assert critique4.get_next_query() == ""
    assert critique4.get_confidence() == 0.0

    # 5. missing이 리스트가 아닌 경우(문자열) 빈 리스트로 안전 처리
    non_list_missing_raw = (
        '{"answered": true, "missing": "세부 조항", "nextQuery": null, "confidence": 0.7}'
    )
    critique5 = service._parse_critique(non_list_missing_raw)
    assert critique5.is_satisfied(0.7) is True
    assert critique5.get_missing() == []
    assert critique5.get_next_query() == ""


@pytest.mark.parametrize(
    "raw",
    [
        "{}",
        '{"status": "ok"}',
        '{"meta": {"note": "no critique keys"}}',
    ],
)
def test_ac6_parse_critique_fallback_and_warning_when_no_critique_keys(
    raw: str,
    caplog: pytest.LogCaptureFixture,
):
    """수용 기준 6 (비평 키 부재):
    비평 키가 전혀 없는 JSON 객체는 예외 없이 경고 로그 후 _fallback_critique()를 반환한다.
    """
    service = CritiqueGeneratorService(_make_gateway([]))

    with caplog.at_level(logging.WARNING):
        critique = service._parse_critique(raw)

    assert critique.is_satisfied(0.0) is False
    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""
    assert len(caplog.records) >= 1


@pytest.mark.parametrize(
    "confidence_literal",
    ["true", "false", "NaN", "Infinity", "-Infinity", "1.5", "-0.01", '"0.9"', "null"],
)
def test_ac6_parse_critique_normalizes_invalid_confidence_without_losing_other_fields(
    confidence_literal: str,
):
    """수용 기준 6 (잘못된 confidence 정규화):
    confidence가 true/NaN/Infinity/1.5/음수 등 비정상 값이면 예외 없이 0.0으로 정규화하되
    나머지 정상 비평 필드는 유지한다.
    """
    service = CritiqueGeneratorService(_make_gateway([]))
    raw = (
        '{"answered": true, "missing": ["  보완 항목  "], '
        f'"nextQuery": "  보완 검색어  ", "confidence": {confidence_literal}}}'
    )

    critique = service._parse_critique(raw)

    assert critique.get_confidence() == 0.0
    assert critique.is_satisfied(0.0) is True
    assert critique.get_missing() == ["보완 항목"]
    assert critique.get_next_query() == "보완 검색어"


def test_ac7_context_truncation_exact_boundaries_and_minimum_one_source():
    """수용 기준 7:
    Given 단일 청크 본문이 3,000자이거나 고유 부모 청크 12건 합산 길이가 12,000자를 초과할 때
    When CritiqueGeneratorService._build_context_summary를 실행하면
    Then 개별 청크 본문은 MAX_CHUNK_TEXT_CHARS(1,600자, "..." 포함) 이내로 제한되고
         전체 요약 길이도 MAX_TOTAL_CONTEXT_CHARS를 초과하지 않으면서
         최소 1개 이상의 출처를 반환한다.
    """
    # 1. 정상 크기(1,536자) 및 정확히 상한(1,600자)은 절단 없이 보존
    for length in (1536, MAX_CHUNK_TEXT_CHARS):
        exact_text = "가" * length
        chunk = _make_chunk(
            "doc-1", "exact.pdf", 0, "child", parent_chunk_id="p-exact", parent_text=exact_text
        )
        summary = CritiqueGeneratorService._build_context_summary([chunk])
        _, body = summary.split("\n", 1)
        assert len(body) == length
        assert not body.endswith("...")

    # 2. 상한 1자 초과(1,601자) 및 3,000자는 정확히 1,600자("..." 포함)로 절단
    for length in (MAX_CHUNK_TEXT_CHARS + 1, 3000):
        over_text = "나" * length
        chunk = _make_chunk(
            "doc-1", "over.pdf", 0, "child", parent_chunk_id="p-over", parent_text=over_text
        )
        summary = CritiqueGeneratorService._build_context_summary([chunk])
        _, body = summary.split("\n", 1)
        assert len(body) == MAX_CHUNK_TEXT_CHARS
        assert body.endswith("...")

    # 3. 12건 고유 부모 청크 합산 > 12,000자: 모든 포함 본문 <= 1,600자, 전체 <= 12,000자, >= 1건
    twelve_large = [
        _make_chunk(
            f"doc-{i}",
            f"doc_{i}.pdf",
            i,
            "child",
            parent_chunk_id=f"p-{i}",
            parent_text="다" * 2500,
        )
        for i in range(MAX_CONTEXT_CHUNKS)
    ]
    summary_large = CritiqueGeneratorService._build_context_summary(twelve_large)
    assert len(summary_large) <= MAX_TOTAL_CONTEXT_CHARS
    blocks = summary_large.split("\n\n")
    assert 1 <= len(blocks) < MAX_CONTEXT_CHUNKS
    for idx, block in enumerate(blocks):
        header, body = block.split("\n", 1)
        assert header.startswith(f"[출처 {idx + 1}: ")
        assert len(body) == MAX_CHUNK_TEXT_CHARS
        assert body.endswith("...")

    # 4. 전체 길이 정확히 12,000자 경계는 포함, 12,001자는 생략
    # 8개 블록 합산이 정확히 12,000자가 되도록 블록당 길이 계산 (separator "\n\n" 7개 = 14자)
    # 12000 - 14 = 11986; 7 * 1500 + 1486 = 11986
    header_template = "[출처 {n}: f.pdf (섹션 1)]\n"
    boundary_chunks: list[SimilaritySearchResult] = []
    for i in range(8):
        header_len = len(header_template.format(n=i + 1))
        target_block_len = 1500 if i < 7 else 1486
        body_len = target_block_len - header_len
        boundary_chunks.append(
            _make_chunk(
                f"doc-{i}",
                "f.pdf",
                0,
                "c",
                parent_chunk_id=f"pb-{i}",
                parent_text="라" * body_len,
            )
        )
    exact_total = CritiqueGeneratorService._build_context_summary(boundary_chunks)
    assert len(exact_total) == MAX_TOTAL_CONTEXT_CHARS
    assert "[출처 8: f.pdf (섹션 1)]" in exact_total

    # 9번째 청크 추가 시 12,000자 초과로 생략됨
    boundary_chunks.append(
        _make_chunk("doc-8", "f.pdf", 0, "추가", parent_chunk_id="pb-8", parent_text="추가")
    )
    with_ninth = CritiqueGeneratorService._build_context_summary(boundary_chunks)
    assert len(with_ninth) == MAX_TOTAL_CONTEXT_CHARS
    assert "[출처 9:" not in with_ninth

    # 5. 빈 리스트 직접 호출 시 빈 문자열 반환
    assert CritiqueGeneratorService._build_context_summary([]) == ""


@pytest.mark.asyncio
async def test_wiring_ask_use_case_with_real_critique_generator_and_gateway_error_fallback():
    """실제 AskUseCase + 실제 CritiqueGeneratorService 연동 검증:
    1) 답변 생성과 비평 모두 동일 LlmGatewayService.stream 단일 경로로 실행되고
       정규화된 confidence/missing이 __CONFIDENCE 메타에 반영된다.
    2) 비평 단계에서 LlmGatewayService.stream이 예외를 던져도 답변 스트림은 유지되고
       안전 폴백(__CONFIDENCE confidence=0.0, missing=[])이 발행된다.
    """
    chunks = [
        _make_chunk(
            f"doc-{i}",
            f"policy_{i}.pdf",
            i,
            f"자식 {i}",
            parent_chunk_id=f"parent-{i}",
            parent_text=("가" * 250) + f"조항-{i} 연차 15일",
        )
        for i in range(5)
    ]

    captured_commands: list[GatewayCallCommand] = []
    gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(command: GatewayCallCommand) -> AsyncIterator[str]:
        captured_commands.append(command)
        if command.feature == CRITIQUE_PROMPT_NAME:
            yield (
                '참고 {검토} '
                '{"answered": true, "missing": ["  추가 확인 ", "", "추가 확인"], '
                '"nextQuery": "  추가 확인  ", "confidence": 0.87} 끝 {완료}'
            )
        else:
            yield "연차는 15일입니다. [출처 5]"

    gateway.stream.side_effect = fake_stream

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=chunks, query_embedding=[0.1])

    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = _make_prompt_template()

    llm_cache = AsyncMock()
    llm_cache.get.return_value = None
    semantic_cache = AsyncMock()
    semantic_cache.find_similar.return_value = None

    critique_service = CritiqueGeneratorService(
        gateway, Settings(openai_api_key="sk-live-key", llm_provider="claude")
    )
    use_case = AskUseCase(
        llm_gateway=gateway,
        hybrid_search=hybrid_search,
        get_active_prompt=prompt_service,
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        settings=Settings(semantic_cache_enabled=False),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=MagicMock(spec=ConversationSessionRepository),
        query_rewriter=MagicMock(spec=ConversationalQueryRewriter),
        critique_generator=critique_service,
    )

    with patch.dict(sys.modules, {"langchain_openai": None}):
        output = [
            token
            async for token in use_case.execute(AskCommand(question="연차 일수는?", tenant="acme"))
        ]

    # gateway.stream이 답변(rag-qa-system) + 비평(rag-critique) 총 2회 호출됨
    assert len(captured_commands) == 2
    assert captured_commands[0].feature == "rag-qa-system"
    assert captured_commands[1].feature == CRITIQUE_PROMPT_NAME
    assert captured_commands[1].tenant == "acme"
    assert "[출처 5: policy_4.pdf (섹션 5)]" in captured_commands[1].messages[1].content
    assert "조항-4 연차 15일" in captured_commands[1].messages[1].content

    confidence_tokens = [t for t in output if t.startswith("__CONFIDENCE:")]
    assert len(confidence_tokens) == 1
    meta = json.loads(confidence_tokens[0].removeprefix("__CONFIDENCE:"))
    assert meta == {"confidence": 0.87, "missing": ["추가 확인"]}

    # 비평 단계 게이트웨이 실패 시 안전 폴백 검증
    async def failing_critique_stream(command: GatewayCallCommand) -> AsyncIterator[str]:
        if command.feature == CRITIQUE_PROMPT_NAME:
            raise RuntimeError("gateway timeout")
        yield "정상 답변 본문"

    gateway.stream.side_effect = failing_critique_stream
    fallback_output = [
        token
        async for token in use_case.execute(AskCommand(question="연차 일수는?", tenant="acme"))
    ]
    assert any("정상 답변 본문" in t for t in fallback_output)
    fallback_meta = json.loads(
        next(t for t in fallback_output if t.startswith("__CONFIDENCE:")).removeprefix(
            "__CONFIDENCE:"
        )
    )
    assert fallback_meta == {"confidence": 0.0, "missing": []}


@pytest.mark.asyncio
async def test_wiring_agentic_ask_use_case_empty_chunks_skips_critique_gateway_call():
    """실제 AgenticAskUseCase + 실제 CritiqueGeneratorService 연동 검증:
    검색 결과가 0건(chunks=[])일 때 비평 단계에서 LlmGatewayService.stream을 호출하지 않고
    즉시 confidence=0.0, missing=[] 폴백을 반환한다.
    """
    captured_commands: list[GatewayCallCommand] = []
    gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(command: GatewayCallCommand) -> AsyncIterator[str]:
        captured_commands.append(command)
        yield "관련 문서를 찾지 못했습니다."

    gateway.stream.side_effect = fake_stream

    hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    hybrid_search.execute.return_value = HybridSearchResult(chunks=[], query_embedding=[0.1])

    prompt_service = AsyncMock(spec=PromptService)
    prompt_service.execute.return_value = _make_prompt_template()

    critique_service = CritiqueGeneratorService(
        gateway, Settings(openai_api_key="sk-live-key", llm_provider="ollama")
    )
    agentic_use_case = AgenticAskUseCase(
        hybrid_search=hybrid_search,
        llm_gateway=gateway,
        get_active_prompt=prompt_service,
        critique_generator=critique_service,
        query_refiner=QueryRefinerService(),
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
    )

    progress_events: list[dict[str, Any]] = []

    def on_progress(payload: dict[str, Any]) -> None:
        progress_events.append(payload)

    command = AgenticAskCommand(
        question="사내 미등록 정책은?",
        budget=IterationBudget.of(max_iterations=1, token_budget=10000, timeout_ms=30000),
        confidence_threshold=0.7,
        tenant="acme",
        on_progress=on_progress,
    )

    with patch.dict(sys.modules, {"langchain_openai": None}):
        tokens = [token async for token in agentic_use_case.execute(command)]

    assert any("관련 문서를 찾지 못했습니다." in t for t in tokens)
    # 답변 생성 1회만 게이트웨이 호출되고, rag-critique 호출은 0회여야 함
    assert len(captured_commands) == 1
    assert all(cmd.feature != CRITIQUE_PROMPT_NAME for cmd in captured_commands)

    final_critique_events = [e for e in progress_events if e["phase"] == "critiquing"]
    assert final_critique_events[-1]["confidence"] == 0.0
    assert final_critique_events[-1]["missing"] == []
