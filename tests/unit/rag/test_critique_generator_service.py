import asyncio
import logging
import sys
from collections.abc import AsyncIterator
from unittest.mock import MagicMock, patch

import pytest

from ai_service.core.config import Settings
from ai_service.knowledge.schemas import (
    SimilaritySearchResult,
    VectorDocumentMetadata,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.schemas import GatewayCallCommand
from ai_service.rag.application import critique_generator_service as critique_module
from ai_service.rag.application.critique_generator_service import (
    CRITIQUE_PROMPT_NAME,
    DEFAULT_TENANT,
    CritiqueGeneratorService,
)


def _create_fake_chunks() -> list[SimilaritySearchResult]:
    return [
        SimilaritySearchResult(
            text="문서 본문 내용입니다.",
            score=0.9,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="guide.pdf",
                chunk_index=0,
            ),
        )
    ]


def _make_gateway(
    mock_stream_responses: list[str],
    captured_commands: list[GatewayCallCommand] | None = None,
) -> MagicMock:
    mock_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(command: GatewayCallCommand) -> AsyncIterator[str]:
        if captured_commands is not None:
            captured_commands.append(command)
        for token in mock_stream_responses:
            yield token

    mock_gateway.stream.side_effect = fake_stream
    return mock_gateway


def _make_service(mock_stream_responses: list[str]) -> CritiqueGeneratorService:
    mock_gateway = _make_gateway(mock_stream_responses)
    settings = Settings(openai_api_key="")
    return CritiqueGeneratorService(llm_gateway=mock_gateway, settings=settings)


@pytest.mark.asyncio
async def test_critique_generator_normal_json():
    # 정상 JSON 응답 파싱
    raw_response = '{"answered": true, "missing": [], "nextQuery": "", "confidence": 0.85}'
    service = _make_service([raw_response])
    critique = await service.generate("질문", "답변", _create_fake_chunks())

    assert critique.is_satisfied(0.8) is True
    assert critique.get_confidence() == 0.85
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""


@pytest.mark.asyncio
async def test_critique_generator_markdown_wrapped_json():
    # 마크다운 코드블록 내 JSON 응답 파싱
    raw_response = (
        "```json\n"
        '{"answered": false, "missing": ["상세 규정"], '
        '"nextQuery": "상세 규정 안내", "confidence": 0.4}\n'
        "```"
    )
    service = _make_service([raw_response])
    critique = await service.generate("질문", "답변", _create_fake_chunks())

    assert critique.is_satisfied(0.6) is False
    assert critique.get_confidence() == 0.4
    assert critique.get_missing() == ["상세 규정"]
    assert critique.get_next_query() == "상세 규정 안내"


@pytest.mark.asyncio
async def test_critique_generator_fallback_on_invalid_json():
    # 유효하지 않은 JSON 응답 시 안전한 폴백 검증
    raw_response = "죄송하지만 이 질문에 대해서는 평가할 수 없습니다. 형식이 잘못되었습니다."
    service = _make_service([raw_response])
    critique = await service.generate("질문", "답변", _create_fake_chunks())

    assert critique.is_satisfied(0.1) is False
    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""


@pytest.mark.asyncio
async def test_critique_generator_fallback_on_empty_string():
    # 빈 문자열 응답 시 안전한 폴백 검증
    service = _make_service([""])
    critique = await service.generate("질문", "답변", _create_fake_chunks())

    assert critique.is_satisfied(0.1) is False
    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""


@pytest.mark.asyncio
async def test_critique_generator_fallback_on_broken_json():
    # 깨진 JSON 응답 시 안전한 폴백 검증
    raw_response = '{"answered": true, "missing": ["누락"], "confidence": '
    service = _make_service([raw_response])
    critique = await service.generate("질문", "답변", _create_fake_chunks())

    assert critique.is_satisfied(0.1) is False
    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""


@pytest.mark.asyncio
async def test_critique_generator_missing_confidence_field():
    # confidence 필드 누락 시 0.0으로 기본 처리
    raw_response = '{"answered": true, "missing": [], "nextQuery": ""}'
    service = _make_service([raw_response])
    critique = await service.generate("질문", "답변", _create_fake_chunks())

    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""


@pytest.mark.asyncio
async def test_critique_generator_invalid_confidence_values():
    # confidence가 음수 또는 1 초과 또는 잘못된 타입인 경우 0.0으로 정규화
    test_cases = [
        '{"answered": true, "confidence": -0.5}',
        '{"answered": true, "confidence": 1.5}',
        '{"answered": true, "confidence": "high"}',
        '{"answered": true, "confidence": None}',
    ]

    for raw in test_cases:
        service = _make_service([raw])
        critique = await service.generate("질문", "답변", _create_fake_chunks())
        assert critique.get_confidence() == 0.0


@pytest.mark.asyncio
async def test_critique_context_includes_parent_text_beyond_200_chars_and_five_sources():
    # 5개 고유 부모 청크와 200자 이후 핵심 수치가 프롬프트에 모두 포함되는지 검증
    prefix = "가" * 300
    suffix = "나" * 600
    chunks = [
        SimilaritySearchResult(
            text=f"자식 청크 {i}",
            score=0.9 - i * 0.05,
            metadata=VectorDocumentMetadata(
                document_id=f"doc-{i}",
                file_name=f"policy_{i}.pdf",
                chunk_index=i,
                parent_chunk_id=f"parent-{i}",
                parent_text=f"{prefix} 핵심규정-{i} 연차 15일 {suffix}",
            ),
        )
        for i in range(5)
    ]

    captured: list[GatewayCallCommand] = []
    gateway = _make_gateway(
        ['{"answered": true, "missing": [], "nextQuery": "", "confidence": 0.92}'],
        captured_commands=captured,
    )
    service = CritiqueGeneratorService(llm_gateway=gateway)
    critique = await service.generate("연차 일수는?", "연차는 15일입니다. [출처 5]", chunks)

    assert critique.get_confidence() == 0.92
    assert len(captured) == 1
    user_content = captured[0].messages[1].content
    for i in range(5):
        assert f"[출처 {i + 1}: policy_{i}.pdf (섹션 {i + 1})]" in user_content
        assert f"핵심규정-{i} 연차 15일" in user_content


def test_critique_context_deduplicates_same_parent_chunk_id_and_preserves_order():
    # 동일 parent_chunk_id 3건은 1건으로 합쳐지고 4번째 다른 부모 청크가 [출처 2]로 포함
    chunks = [
        SimilaritySearchResult(
            text="child-1",
            score=0.95,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="hr.pdf",
                chunk_index=0,
                parent_chunk_id="parent-A",
                parent_text="부모 A 전체 본문",
            ),
        ),
        SimilaritySearchResult(
            text="child-2",
            score=0.92,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="hr.pdf",
                chunk_index=1,
                parent_chunk_id="parent-A",
                parent_text="부모 A 전체 본문",
            ),
        ),
        SimilaritySearchResult(
            text="child-3",
            score=0.90,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="hr.pdf",
                chunk_index=2,
                parent_chunk_id="parent-A",
                parent_text="부모 A 전체 본문",
            ),
        ),
        SimilaritySearchResult(
            text="child-4",
            score=0.88,
            metadata=VectorDocumentMetadata(
                document_id="doc-2",
                file_name="finance.pdf",
                chunk_index=3,
                parent_chunk_id="parent-B",
                parent_text="부모 B 전체 본문",
            ),
        ),
    ]

    summary = CritiqueGeneratorService._build_context_summary(chunks)

    assert summary == (
        "[출처 1: hr.pdf (섹션 1)]\n부모 A 전체 본문\n\n"
        "[출처 2: finance.pdf (섹션 4)]\n부모 B 전체 본문"
    )


def test_critique_context_deduplicates_by_doc_and_chunk_index_when_parent_id_absent():
    # parent_chunk_id가 없으면 document_id:chunk_index로 중복 제거하고 c.text 사용
    chunks = [
        SimilaritySearchResult(
            text="첫 번째 본문",
            score=0.9,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="a.pdf",
                chunk_index=2,
            ),
        ),
        SimilaritySearchResult(
            text="중복 본문",
            score=0.85,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="a.pdf",
                chunk_index=2,
            ),
        ),
        SimilaritySearchResult(
            text="두 번째 본문",
            score=0.8,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="a.pdf",
                chunk_index=3,
            ),
        ),
    ]

    summary = CritiqueGeneratorService._build_context_summary(chunks)

    assert summary == (
        "[출처 1: a.pdf (섹션 3)]\n첫 번째 본문\n\n"
        "[출처 2: a.pdf (섹션 4)]\n두 번째 본문"
    )


def test_critique_context_truncates_single_long_chunk_within_max_chunk_chars():
    # 단일 청크 본문이 3,000자일 때 MAX_CHUNK_TEXT_CHARS(1,600자, "..." 포함) 이내로 절단
    long_text = "A" * 3000
    chunks = [
        SimilaritySearchResult(
            text="short",
            score=0.9,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="long.pdf",
                chunk_index=0,
                parent_chunk_id="parent-long",
                parent_text=long_text,
            ),
        )
    ]

    summary = CritiqueGeneratorService._build_context_summary(chunks)
    header, body = summary.split("\n", 1)

    assert header == "[출처 1: long.pdf (섹션 1)]"
    assert len(body) == critique_module.MAX_CHUNK_TEXT_CHARS
    assert body.endswith("...")
    assert len(summary) <= critique_module.MAX_TOTAL_CONTEXT_CHARS


def test_critique_context_enforces_max_chunks_and_max_total_chars():
    # 15개 고유 청크 중 최대 MAX_CONTEXT_CHUNKS(12)개만 포함
    short_chunks = [
        SimilaritySearchResult(
            text=f"본문 {i}",
            score=0.9,
            metadata=VectorDocumentMetadata(
                document_id=f"doc-{i}",
                file_name=f"doc_{i}.pdf",
                chunk_index=0,
                parent_chunk_id=f"p-{i}",
            ),
        )
        for i in range(15)
    ]
    short_summary = CritiqueGeneratorService._build_context_summary(short_chunks)
    assert "[출처 12: doc_11.pdf (섹션 1)]" in short_summary
    assert "[출처 13:" not in short_summary

    # 12개 청크 합산이 MAX_TOTAL_CONTEXT_CHARS(12,000자)를 초과하면 예산 내로 절단
    large_chunks = [
        SimilaritySearchResult(
            text="child",
            score=0.9,
            metadata=VectorDocumentMetadata(
                document_id=f"doc-{i}",
                file_name=f"large_{i}.pdf",
                chunk_index=i,
                parent_chunk_id=f"lp-{i}",
                parent_text="가" * 1500,
            ),
        )
        for i in range(12)
    ]
    large_summary = CritiqueGeneratorService._build_context_summary(large_chunks)
    assert len(large_summary) <= critique_module.MAX_TOTAL_CONTEXT_CHARS
    assert "[출처 1: large_0.pdf (섹션 1)]" in large_summary
    assert "[출처 12:" not in large_summary


def test_critique_context_keeps_at_least_one_chunk_when_first_chunk_exceeds_total_budget():
    # 첫 번째 청크 단독으로 MAX_TOTAL_CONTEXT_CHARS를 초과해도 최소 1개 출처를 예산 내로 포함
    huge_name = "f" * (critique_module.MAX_TOTAL_CONTEXT_CHARS + 500)
    chunks = [
        SimilaritySearchResult(
            text="첫 번째 청크 본문",
            score=0.9,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name=huge_name,
                chunk_index=0,
                parent_chunk_id="p-1",
            ),
        )
    ]

    summary = CritiqueGeneratorService._build_context_summary(chunks)

    assert summary != ""
    assert summary.startswith("[출처 1: ")
    assert len(summary) <= critique_module.MAX_TOTAL_CONTEXT_CHARS
    assert summary.endswith("...")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["claude", "ollama"])
async def test_critique_uses_llm_gateway_even_when_openai_api_key_is_set(provider: str):
    # openai_api_key가 설정되어 있어도 ChatOpenAI를 직접 호출하지 않고 LlmGatewayService.stream 경유
    captured: list[GatewayCallCommand] = []
    gateway = _make_gateway(
        ['{"answered": true, "missing": [], "nextQuery": "", "confidence": 0.9}'],
        captured_commands=captured,
    )
    settings = Settings(openai_api_key="sk-live-key", llm_provider=provider)

    with patch.dict(sys.modules, {"langchain_openai": None}):
        service = CritiqueGeneratorService(llm_gateway=gateway, settings=settings)
        critique = await service.generate(
            "휴가 규정은?",
            "연차는 15일입니다.",
            _create_fake_chunks(),
            tenant="acme",
        )

    assert not hasattr(service, "structured_model")
    assert critique.get_confidence() == 0.9
    assert gateway.stream.call_count == 1
    assert len(captured) == 1
    assert captured[0].feature == CRITIQUE_PROMPT_NAME
    assert captured[0].tenant == "acme"


@pytest.mark.asyncio
async def test_critique_defaults_tenant_and_includes_evaluation_criteria_in_system_prompt():
    captured: list[GatewayCallCommand] = []
    gateway = _make_gateway(
        ['{"answered": true, "missing": [], "nextQuery": "", "confidence": 0.8}'],
        captured_commands=captured,
    )
    service = CritiqueGeneratorService(llm_gateway=gateway)
    await service.generate("질문", "답변", _create_fake_chunks())

    assert len(captured) == 1
    assert captured[0].tenant == DEFAULT_TENANT
    system_prompt = captured[0].messages[0].content
    assert "answered" in system_prompt
    assert "confidence" in system_prompt
    assert "missing" in system_prompt
    assert "nextQuery" in system_prompt
    assert "[출처 N]" in system_prompt
    assert "JSON" in system_prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "answer"),
    [
        ([], "정상적인 답변입니다."),
        (_create_fake_chunks(), ""),
        (_create_fake_chunks(), "   \n\t  "),
    ],
)
async def test_critique_early_fallback_on_empty_chunks_or_blank_answer(
    chunks: list[SimilaritySearchResult],
    answer: str,
):
    # 근거 청크 부재 또는 빈/공백 답변 시 LLM 게이트웨이를 호출하지 않고 즉시 폴백 반환
    gateway = _make_gateway(
        ['{"answered": true, "missing": [], "nextQuery": "", "confidence": 0.99}']
    )
    service = CritiqueGeneratorService(llm_gateway=gateway)

    critique = await service.generate("질문", answer, chunks, tenant="acme")

    gateway.stream.assert_not_called()
    assert critique.is_satisfied(0.0) is False
    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""


def test_critique_parse_handles_extra_braces_in_surrounding_text():
    # 앞뒤 설명문에 부가 중괄호가 섞여 있어도 비평 JSON을 정상 추출하고 필드를 정규화
    service = _make_service([])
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


def test_critique_parse_prefers_code_fence_over_surrounding_braces():
    # 코드블록 외부 부가 텍스트와 중괄호가 있어도 코드블록 내부 JSON을 우선 추출
    service = _make_service([])
    raw = (
        '설명 {메모} {"answered": false, "confidence": 0.1}\n'
        "```\n"
        '{"answered": true, "missing": ["  조항 A ", "", "   ", "조항 A", "조항 B"], '
        '"nextQuery": "  추가 검색어  ", "confidence": 0.91}\n'
        "```\n"
        "끝 {종료}"
    )

    critique = service._parse_critique(raw)

    assert critique.is_satisfied(0.9) is True
    assert critique.get_confidence() == 0.91
    assert critique.get_missing() == ["조항 A", "조항 B"]
    assert critique.get_next_query() == "추가 검색어"


@pytest.mark.parametrize(
    "raw",
    [
        '{"answered": true, "confidence": true}',
        '{"answered": true, "confidence": false}',
        '{"answered": true, "confidence": NaN}',
        '{"answered": true, "confidence": Infinity}',
        '{"answered": true, "confidence": -Infinity}',
        '{"answered": true, "confidence": -0.1}',
        '{"answered": true, "confidence": 1.5}',
        '{"answered": true, "confidence": null}',
    ],
)
def test_critique_parse_normalizes_invalid_and_non_finite_confidence(raw: str):
    # bool, NaN, Infinity, 범위 초과 confidence는 예외 없이 0.0으로 정규화
    service = _make_service([])

    critique = service._parse_critique(raw)

    assert critique.get_confidence() == 0.0
    assert critique.is_satisfied(0.0) is True


@pytest.mark.parametrize("raw", ["{}", '{"status": "ok"}', '{"note": "ok"}'])
def test_critique_parse_fallback_when_no_critique_keys_present(
    raw: str, caplog: pytest.LogCaptureFixture
):
    # 비평 키가 하나도 없는 JSON 객체는 경고 로그 후 폴백 반환
    service = _make_service([])

    with caplog.at_level(logging.WARNING):
        critique = service._parse_critique(raw)

    assert critique.is_satisfied(0.0) is False
    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""
    assert any("유효한 비평 JSON" in record.message for record in caplog.records)


def test_critique_parse_skips_unrelated_json_and_extracts_critique_json():
    # 앞쪽에 비평 키가 없는 JSON 객체가 있더라도 뒤쪽 비평 JSON을 추출
    service = _make_service([])
    raw = '{"status": "ok"} {"answered": true, "missing": [], "nextQuery": "", "confidence": 0.77}'

    critique = service._parse_critique(raw)

    assert critique.is_satisfied(0.7) is True
    assert critique.get_confidence() == 0.77


class _TrackingCritiqueStream:
    def __init__(self, tokens: list[str], *, on_first_token: object | None = None) -> None:
        self._tokens = tokens
        self._index = 0
        self._on_first_token = on_first_token
        self.pulled: list[str] = []
        self.closed = False

    def __aiter__(self) -> "_TrackingCritiqueStream":
        return self

    async def __anext__(self) -> str:
        if self._index >= len(self._tokens):
            raise StopAsyncIteration
        token = self._tokens[self._index]
        self._index += 1
        self.pulled.append(token)
        if self._index == 1 and callable(self._on_first_token):
            self._on_first_token()
        return token

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_critique_cancels_before_llm_stream_without_warning(
    caplog: pytest.LogCaptureFixture,
):
    gateway = _make_gateway(
        ['{"answered": true, "missing": [], "nextQuery": "", "confidence": 0.9}']
    )
    service = CritiqueGeneratorService(llm_gateway=gateway)

    with caplog.at_level(logging.WARNING):
        critique = await service.generate(
            "질문",
            "답변",
            _create_fake_chunks(),
            is_cancelled=lambda: True,
        )

    gateway.stream.assert_not_called()
    assert critique.is_satisfied(0.0) is False
    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.asyncio
async def test_critique_cancels_mid_stream_closes_stream_without_parse_warning(
    caplog: pytest.LogCaptureFixture,
):
    cancelled = False

    def mark_cancelled() -> None:
        nonlocal cancelled
        cancelled = True

    stream = _TrackingCritiqueStream(
        ['{"answered": ', 'true, "confidence": ', "0.9}"],
        on_first_token=mark_cancelled,
    )
    gateway = MagicMock(spec=LlmGatewayService)
    gateway.stream.side_effect = lambda _cmd: stream
    service = CritiqueGeneratorService(llm_gateway=gateway)

    with caplog.at_level(logging.WARNING):
        critique = await service.generate(
            "질문",
            "답변",
            _create_fake_chunks(),
            is_cancelled=lambda: cancelled,
        )

    assert stream.pulled == ['{"answered": ']
    assert stream.closed is True
    assert critique.is_satisfied(0.0) is False
    assert critique.get_confidence() == 0.0
    assert critique.get_missing() == []
    assert critique.get_next_query() == ""
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.asyncio
async def test_critique_propagates_cancelled_error_and_closes_stream():
    call_count = 0

    async def cancelling_cb() -> bool:
        nonlocal call_count
        call_count += 1
        if call_count >= 2:
            raise asyncio.CancelledError()
        return False

    stream = _TrackingCritiqueStream(['{"answered": ', "true}"])
    gateway = MagicMock(spec=LlmGatewayService)
    gateway.stream.side_effect = lambda _cmd: stream
    service = CritiqueGeneratorService(llm_gateway=gateway)

    with pytest.raises(asyncio.CancelledError):
        await service.generate(
            "질문",
            "답변",
            _create_fake_chunks(),
            is_cancelled=cancelling_cb,
        )

    assert stream.closed is True


@pytest.mark.asyncio
async def test_critique_fail_open_when_is_cancelled_raises_exception(
    caplog: pytest.LogCaptureFixture,
):
    async def broken_cb() -> bool:
        raise RuntimeError("redis timeout")

    gateway = _make_gateway(
        ['{"answered": true, "missing": [], "nextQuery": "", "confidence": 0.91}']
    )
    service = CritiqueGeneratorService(llm_gateway=gateway)

    with caplog.at_level(logging.WARNING):
        critique = await service.generate(
            "질문",
            "답변",
            _create_fake_chunks(),
            is_cancelled=broken_cb,
        )

    assert critique.get_confidence() == 0.91
    assert critique.is_satisfied(0.9) is True
    assert any(r.levelno == logging.WARNING for r in caplog.records)
