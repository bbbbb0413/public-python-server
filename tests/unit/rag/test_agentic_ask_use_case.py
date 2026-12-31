import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest

from ai_service.knowledge.schemas import (
    SimilaritySearchResult,
    VectorDocumentMetadata,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.prompt.schemas import PromptTemplate
from ai_service.prompt.service import PromptService
from ai_service.rag.application.agentic_ask_use_case import AgenticAskUseCase
from ai_service.rag.application.command.agentic_ask_command import AgenticAskCommand
from ai_service.rag.application.conversational_query_rewriter_service import (
    ConversationalQueryRewriter,
)
from ai_service.rag.application.critique_generator_service import CritiqueGeneratorService
from ai_service.rag.application.filter.rag_content_validator import RagContentValidator
from ai_service.rag.application.filter.secret_pii_scanner import SecretPiiScanner
from ai_service.rag.application.hybrid_search_use_case import (
    HybridSearchResult,
    HybridSearchUseCase,
)
from ai_service.rag.application.query_refiner_service import QueryRefinerService
from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import ConversationSession, Critique, IterationBudget


def _make_prompt_template(name: str = "rag-qa-system") -> PromptTemplate:
    return PromptTemplate.create(
        name,
        "Context: {{context}}\nDate: {{currentDate}}",
        ["context", "currentDate"],
    )


@pytest.fixture
def mock_hybrid_search() -> AsyncMock:
    mock = AsyncMock(spec=HybridSearchUseCase)
    mock.execute.return_value = HybridSearchResult(chunks=[], query_embedding=[0.1, 0.2])
    return mock


@pytest.fixture
def mock_llm_gateway() -> MagicMock:
    mock = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        for token in ["테스트", " ", "답변입니다."]:
            yield token

    mock.stream.side_effect = fake_stream
    return mock


@pytest.fixture
def mock_get_active_prompt() -> AsyncMock:
    mock = AsyncMock(spec=PromptService)
    mock.execute.return_value = _make_prompt_template()
    return mock


@pytest.fixture
def mock_critique_generator() -> AsyncMock:
    mock = AsyncMock(spec=CritiqueGeneratorService)
    return mock


@pytest.fixture
def mock_query_refiner() -> MagicMock:
    mock = MagicMock(spec=QueryRefinerService)
    mock.refine.return_value = "개선된 질문"
    return mock


@pytest.fixture
def rag_validator() -> RagContentValidator:
    return RagContentValidator()


@pytest.fixture
def secret_pii_scanner() -> SecretPiiScanner:
    return SecretPiiScanner()


@pytest.mark.asyncio
async def test_agentic_ask_single_iteration_progress_events(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="환불 정책이 어떻게 되나요?",
        budget=IterationBudget.of(max_iterations=3, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    chunks = [c async for c in use_case.execute(command)]
    assert "".join(chunks) == "테스트 답변입니다."

    # 1회 반복에서 searching -> generating -> critiquing -> 완료 후 최종 이벤트
    assert len(events) == 4
    assert events[0] == {"iteration": 1, "phase": "searching", "confidence": 0.0, "missing": []}
    assert events[1] == {"iteration": 1, "phase": "generating", "confidence": 0.0, "missing": []}
    assert events[2] == {"iteration": 1, "phase": "critiquing", "confidence": 0.0, "missing": []}
    assert events[3] == {"iteration": 1, "phase": "critiquing", "confidence": 0.9, "missing": []}


@pytest.mark.asyncio
async def test_agentic_ask_multi_iteration_progress_events(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 1회차: 만족 못함 (missing: ["결제 취소 정책"], confidence: 0.5)
    # 2회차: 만족함 (missing: [], confidence: 0.95)
    mock_critique_generator.generate.side_effect = [
        Critique.of(
            answered=False,
            missing=["결제 취소 정책"],
            next_query="결제 취소 정책",
            confidence=0.5,
        ),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.95),
    ]

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="결제 및 환불 안내",
        budget=IterationBudget.of(max_iterations=3, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
        on_progress=on_progress,
    )

    chunks = [c async for c in use_case.execute(command)]
    assert "".join(chunks) == "테스트 답변입니다.\n\n테스트 답변입니다."

    # 1회차: searching -> generating -> critiquing -> refining
    # 2회차: searching -> generating -> critiquing -> 최종 완료
    assert len(events) == 8
    assert events[0] == {"iteration": 1, "phase": "searching", "confidence": 0.0, "missing": []}
    assert events[1] == {"iteration": 1, "phase": "generating", "confidence": 0.0, "missing": []}
    assert events[2] == {"iteration": 1, "phase": "critiquing", "confidence": 0.0, "missing": []}
    assert events[3] == {
        "iteration": 1,
        "phase": "refining",
        "confidence": 0.5,
        "missing": ["결제 취소 정책"],
        "nextQuery": "개선된 질문",
    }
    assert events[4] == {
        "iteration": 2,
        "phase": "searching",
        "confidence": 0.5,
        "missing": ["결제 취소 정책"],
        "nextQuery": "개선된 질문",
    }
    assert events[5] == {
        "iteration": 2,
        "phase": "generating",
        "confidence": 0.5,
        "missing": ["결제 취소 정책"],
    }
    assert events[6] == {
        "iteration": 2,
        "phase": "critiquing",
        "confidence": 0.5,
        "missing": ["결제 취소 정책"],
    }
    assert events[7] == {
        "iteration": 2,
        "phase": "critiquing",
        "confidence": 0.95,
        "missing": [],
        "refinedQueries": ["개선된 질문"],
    }


@pytest.mark.asyncio
async def test_agentic_ask_budget_exhausted_progress_events(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 1회차 완료(3토큰) 후 2회차 생성 완료 시점(누적 6토큰)에서
    # token_budget=6으로 자원 예산이 소진되는 경우
    mock_critique_generator.generate.return_value = Critique.of(
        answered=False,
        missing=["남은 정보"],
        next_query="남은 정보 검색",
        confidence=0.4,
    )

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="질문",
        budget=IterationBudget.of(max_iterations=2, token_budget=6, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    chunks = [c async for c in use_case.execute(command)]
    expected_text = "테스트 답변입니다.\n\n테스트 답변입니다."
    assert "".join(c for c in chunks if not c.startswith("__")) == expected_text
    assert any(c.startswith("__CONFIDENCE:") for c in chunks)

    assert len(events) == 7
    assert events[0] == {"iteration": 1, "phase": "searching", "confidence": 0.0, "missing": []}
    assert events[1] == {"iteration": 1, "phase": "generating", "confidence": 0.0, "missing": []}
    assert events[2] == {"iteration": 1, "phase": "critiquing", "confidence": 0.0, "missing": []}
    assert events[3] == {
        "iteration": 1,
        "phase": "refining",
        "confidence": 0.4,
        "missing": ["남은 정보"],
        "nextQuery": "개선된 질문",
    }
    assert events[4] == {
        "iteration": 2,
        "phase": "searching",
        "confidence": 0.4,
        "missing": ["남은 정보"],
        "nextQuery": "개선된 질문",
    }
    assert events[5] == {
        "iteration": 2,
        "phase": "generating",
        "confidence": 0.4,
        "missing": ["남은 정보"],
    }
    assert events[6] == {
        "iteration": 2,
        "phase": "generating",
        "confidence": 0.0,
        "missing": [],
        "refinedQueries": ["개선된 질문"],
        "isBudgetExhausted": True,
    }


@pytest.mark.asyncio
async def test_agentic_ask_progress_callback_error_does_not_break_generation(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    async def failing_on_progress(_data: dict) -> None:
        raise ConnectionError("Redis connection lost")

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=failing_on_progress,
    )

    command = AgenticAskCommand(
        question="질문",
        budget=IterationBudget.of(max_iterations=2, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    chunks = [c async for c in use_case.execute(command)]
    assert "".join(chunks) == "테스트 답변입니다."


@pytest.mark.asyncio
async def test_agentic_ask_sources_include_snippet_and_mask_pii(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    chunk1_text = "이것은 일반적인 문서 본문입니다."
    chunk2_text = "사용자 연락처는 010-1234-5678 이며 개인정보입니다."
    chunk3_text = "B" * 500

    chunks = [
        SimilaritySearchResult(
            text=chunk1_text,
            score=0.9,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="guide.pdf",
                chunk_index=0,
            ),
        ),
        SimilaritySearchResult(
            text=chunk2_text,
            score=0.85,
            metadata=VectorDocumentMetadata(
                document_id="doc-2",
                file_name="privacy.pdf",
                chunk_index=1,
            ),
        ),
        SimilaritySearchResult(
            text=chunk3_text,
            score=0.8,
            metadata=VectorDocumentMetadata(
                document_id="doc-3",
                file_name="long_doc.pdf",
                chunk_index=2,
            ),
        ),
    ]

    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks,
        query_embedding=[0.1, 0.2],
    )

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="출처 확인 질문",
        budget=IterationBudget.of(max_iterations=1, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    results = [c async for c in use_case.execute(command)]

    assert len(results) > 0
    assert results[0].startswith("__SOURCES:")

    sources = json.loads(results[0][len("__SOURCES:") :])
    assert len(sources) == 3

    # chunk 1: 300자 이하 본문이 그대로 snippet에 들어있음
    assert sources[0]["fileName"] == "guide.pdf"
    assert sources[0]["chunkIndex"] == 0
    assert sources[0]["documentId"] == "doc-1"
    assert sources[0]["snippet"] == chunk1_text

    # chunk 2: PII (전화번호) 마스킹 확인
    assert sources[1]["fileName"] == "privacy.pdf"
    assert "010-1234-5678" not in sources[1]["snippet"]
    assert "[REDACTED_KR_PHONE]" in sources[1]["snippet"]

    # chunk 3: 300자 초과 본문은 300자 + '...' 로 잘림
    assert sources[2]["fileName"] == "long_doc.pdf"
    assert len(sources[2]["snippet"]) == 303
    assert sources[2]["snippet"] == "B" * 300 + "..."


@pytest.mark.asyncio
async def test_agentic_ask_fallback_critique_triggers_refining(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 1회차: 파싱 실패 폴백 (answered=False, missing=[], confidence=0.0)
    # 2회차: 정상 비평 (answered=True, missing=[], confidence=0.9)
    mock_critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=[], next_query="", confidence=0.0),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.9),
    ]

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="비평 실패 시 재시도 확인 질문",
        budget=IterationBudget.of(max_iterations=3, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.6,
    )

    chunks = [c async for c in use_case.execute(command)]
    assert "".join(chunks) == "테스트 답변입니다.\n\n테스트 답변입니다."
    assert mock_critique_generator.generate.call_count == 2
    assert mock_query_refiner.refine.call_count == 1


@pytest.mark.asyncio
async def test_agentic_ask_streams_tokens_immediately_as_they_arrive(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    tokens = ["안녕\n", "하세요\n", ", \n", "반갑\n", "습니다.\n"]
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        for t in tokens:
            yield t

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="인사 질문",
        budget=IterationBudget.of(max_iterations=1, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    streamed_tokens: list[str] = []
    async for chunk in use_case.execute(command):
        streamed_tokens.append(chunk)

    # 전체 한 번에 합쳐서 오는 것이 아니라, 각 토큰이 개별적으로 yield되어야 함
    assert [c for c in streamed_tokens if not c.startswith("__")] == tokens


@pytest.mark.asyncio
async def test_agentic_ask_masks_pii_during_token_streaming(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    tokens = ["연락처는 ", "010-1234-5678", " 입니다."]
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        for t in tokens:
            yield t

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="개인정보 질문",
        budget=IterationBudget.of(max_iterations=1, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    streamed_tokens = [c async for c in use_case.execute(command)]
    assert "010-1234-5678" not in streamed_tokens
    assert any("[REDACTED_KR_PHONE]" in t for t in streamed_tokens)


@pytest.mark.asyncio
async def test_agentic_ask_stops_streaming_when_token_budget_exhausted(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 각 청크당 40자 -> APPROX_CHARS_PER_TOKEN(4) 기준 청크당 10토큰
    long_tokens = ["A" * 40 for _ in range(10)]
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        for t in long_tokens:
            yield t

    mock_llm_gateway.stream.side_effect = fake_stream

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    # token_budget=25 -> 3번째 토큰(30토큰) 도달 시 중단되어야 함
    command = AgenticAskCommand(
        question="긴 답변 질문",
        budget=IterationBudget.of(max_iterations=1, token_budget=25, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    streamed_tokens = [c async for c in use_case.execute(command)]
    # 전체 10개가 아니라 버짓 소진 시점에서 스트림이 조기 종료되어야 함
    assert len(streamed_tokens) < len(long_tokens)
    assert len(streamed_tokens) <= 3


@pytest.mark.asyncio
async def test_agentic_ask_empty_chunks_handles_gracefully(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 검색된 청크가 0건인 상황
    mock_hybrid_search.execute.return_value = HybridSearchResult(chunks=[], query_embedding=[0.1])

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        for t in ["관련", " 정보를", " 찾을 수 없습니다."]:
            yield t

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="없는 정보 질문",
        budget=IterationBudget.of(max_iterations=1, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    streamed_tokens = [c async for c in use_case.execute(command)]
    # __SOURCES: 없이 토큰만 정상 방출됨
    assert not any(t.startswith("__SOURCES:") for t in streamed_tokens)
    streamed_text = "".join(t for t in streamed_tokens if not t.startswith("__"))
    assert streamed_text == "관련 정보를 찾을 수 없습니다."


async def test_agentic_ask_multi_turn_sources_accumulate_and_deduplicate(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 1회차: 만족 못함 -> 문서 A(청크 0, 점수 0.75) 검색
    # 2회차: 만족 못함 -> 문서 A(점수 0.88 갱신) + 문서 B(청크 1, 0.80 신규) 검색
    # 3회차: 만족함 -> 검색 결과 없음 (chunks=[])
    mock_critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["추가 정보 1"], next_query="질의 2", confidence=0.4),
        Critique.of(answered=False, missing=["추가 정보 2"], next_query="질의 3", confidence=0.7),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.95),
    ]

    chunk_a1 = SimilaritySearchResult(
        text="문서 A 본문입니다. 연락처: 010-9999-8888",
        score=0.75,
        metadata=VectorDocumentMetadata(
            document_id="doc-A",
            file_name="doc_a.pdf",
            chunk_index=0,
        ),
    )
    chunk_a2_higher_score = SimilaritySearchResult(
        text="문서 A 본문입니다. 연락처: 010-9999-8888",
        score=0.88,
        metadata=VectorDocumentMetadata(
            document_id="doc-A",
            file_name="doc_a.pdf",
            chunk_index=0,
        ),
    )
    chunk_b = SimilaritySearchResult(
        text="문서 B 본문입니다.",
        score=0.80,
        metadata=VectorDocumentMetadata(
            document_id="doc-B",
            file_name="doc_b.pdf",
            chunk_index=1,
        ),
    )

    mock_hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_a1], query_embedding=[0.1]),
        HybridSearchResult(chunks=[chunk_a2_higher_score, chunk_b], query_embedding=[0.2]),
        HybridSearchResult(chunks=[], query_embedding=[0.3]),
    ]

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="다회차 출처 누적 테스트",
        budget=IterationBudget.of(max_iterations=4, token_budget=2000, timeout_ms=5000),
        confidence_threshold=0.9,
    )

    yielded_items = [item async for item in use_case.execute(command)]

    # __SOURCES: 이벤트 추출
    sources_events = [
        json.loads(item[len("__SOURCES:") :])
        for item in yielded_items
        if item.startswith("__SOURCES:")
    ]

    # 1회차: doc-A (score: 0.75) 방출
    # 2회차: doc-A (score: 0.88로 갱신) + doc-B (신규) 방출
    # 3회차: chunks=[] 이므로 새로운 __SOURCES 방출 없음 (총 2회 방출)
    assert len(sources_events) == 2

    # 1회차 검증
    assert len(sources_events[0]) == 1
    assert sources_events[0][0]["documentId"] == "doc-A"
    assert sources_events[0][0]["chunkIndex"] == 0
    assert sources_events[0][0]["score"] == 0.75
    assert "[REDACTED_KR_PHONE]" in sources_events[0][0]["snippet"]

    # 2회차 누적 및 중복 제거(최고점 반영) 검증
    assert len(sources_events[1]) == 2
    doc_a_source = next(s for s in sources_events[1] if s["documentId"] == "doc-A")
    doc_b_source = next(s for s in sources_events[1] if s["documentId"] == "doc-B")

    assert doc_a_source["score"] == 0.88
    assert doc_a_source["chunkIndex"] == 0
    assert doc_b_source["score"] == 0.80
    assert doc_b_source["chunkIndex"] == 1
    assert doc_b_source["fileName"] == "doc_b.pdf"


async def test_agentic_ask_multi_turn_lower_score_does_not_override_or_emit(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 1회차: 문서 A(청크 0, score 0.9)
    # 2회차: 문서 A(청크 0, score 0.7) - 점수가 더 낮음
    mock_critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["추가 정보"], next_query="질의 2", confidence=0.5),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.95),
    ]

    chunk_a_high = SimilaritySearchResult(
        text="문서 A 본문",
        score=0.9,
        metadata=VectorDocumentMetadata(
            document_id="doc-A",
            file_name="doc_a.pdf",
            chunk_index=0,
        ),
    )
    chunk_a_low = SimilaritySearchResult(
        text="문서 A 본문",
        score=0.7,
        metadata=VectorDocumentMetadata(
            document_id="doc-A",
            file_name="doc_a.pdf",
            chunk_index=0,
        ),
    )

    mock_hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_a_high], query_embedding=[0.1]),
        HybridSearchResult(chunks=[chunk_a_low], query_embedding=[0.2]),
    ]

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="동일 문서 낮은 점수 재검색 테스트",
        budget=IterationBudget.of(max_iterations=3, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    yielded_items = [item async for item in use_case.execute(command)]

    sources_events = [
        json.loads(item[len("__SOURCES:") :])
        for item in yielded_items
        if item.startswith("__SOURCES:")
    ]

    # 1회차만 방출되고 2회차에서는 점수가 낮아 갱신되지 않으므로 방출되지 않음 (총 1회)
    assert len(sources_events) == 1
    assert sources_events[0][0]["score"] == 0.9


@pytest.mark.asyncio
async def test_agentic_ask_restores_session_history_and_rewrites_follow_up_query(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    session = ConversationSession.create("user-1", "프리미엄 요금제 안내해 줘").append_turn(
        "프리미엄 요금제 안내해 줘", "월 29,000원입니다."
    )
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)

    rewritten_question = "프리미엄 요금제의 환불 조건과 해지 절차를 비교해 줘"
    query_rewriter = MagicMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = True
    query_rewriter.rewrite = AsyncMock(return_value=rewritten_question)

    mock_critique_generator.generate.side_effect = [
        Critique.of(
            answered=False,
            missing=["해지 위약금"],
            next_query="프리미엄 요금제 해지 위약금",
            confidence=0.5,
        ),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.95),
    ]

    captured_gateway_commands = []
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(gw_cmd) -> AsyncIterator[str]:
        captured_gateway_commands.append(gw_cmd)
        yield "비교 답변입니다."

    mock_llm_gateway.stream.side_effect = fake_stream

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=session_repo,
        query_rewriter=query_rewriter,
    )

    original_question = "거기서 환불 조건과 해지 절차를 비교해 줘"
    command = AgenticAskCommand(
        question=original_question,
        budget=IterationBudget.of(max_iterations=3, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
        session_id=session.get_session_id(),
        conversation_history=None,
    )

    _ = [c async for c in use_case.execute(command)]

    session_repo.find_by_id.assert_awaited_once_with(session.get_session_id())
    expected_history = [
        {"role": "user", "content": "프리미엄 요금제 안내해 줘"},
        {"role": "assistant", "content": "월 29,000원입니다."},
    ]
    query_rewriter.is_follow_up.assert_called_once_with(original_question, expected_history)
    query_rewriter.rewrite.assert_awaited_once_with(original_question, expected_history)

    first_search_cmd = mock_hybrid_search.execute.await_args_list[0].args[0]
    assert first_search_cmd.query == rewritten_question

    first_critique_args = mock_critique_generator.generate.await_args_list[0].args
    assert first_critique_args[0] == rewritten_question

    second_critique_args = mock_critique_generator.generate.await_args_list[1].args
    assert second_critique_args[0] == rewritten_question

    refine_args = mock_query_refiner.refine.call_args_list[0].args
    assert refine_args[0] == rewritten_question

    assert len(captured_gateway_commands) == 2
    for gw_cmd in captured_gateway_commands:
        roles_and_contents = [(m.role, m.content) for m in gw_cmd.messages[1:]]
        assert roles_and_contents == [
            ("user", "프리미엄 요금제 안내해 줘"),
            ("assistant", "월 29,000원입니다."),
            ("user", original_question),
        ]


@pytest.mark.asyncio
async def test_agentic_ask_restores_session_history_without_rewrite_for_independent_question(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    session = ConversationSession.create("user-1", "프리미엄 요금제 안내해 줘").append_turn(
        "프리미엄 요금제 안내해 줘", "월 29,000원입니다."
    )
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)

    query_rewriter = MagicMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = False
    query_rewriter.rewrite = AsyncMock()

    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    captured_gateway_commands = []
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(gw_cmd) -> AsyncIterator[str]:
        captured_gateway_commands.append(gw_cmd)
        yield "독립 질문 답변입니다."

    mock_llm_gateway.stream.side_effect = fake_stream

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=session_repo,
        query_rewriter=query_rewriter,
    )

    independent_question = "기본 요금제와 엔터프라이즈 요금제의 차이를 비교해 줘"
    command = AgenticAskCommand(
        question=independent_question,
        budget=IterationBudget.of(max_iterations=2, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
        session_id=session.get_session_id(),
    )

    _ = [c async for c in use_case.execute(command)]

    query_rewriter.rewrite.assert_not_awaited()
    first_search_cmd = mock_hybrid_search.execute.await_args_list[0].args[0]
    assert first_search_cmd.query == independent_question

    first_critique_args = mock_critique_generator.generate.await_args_list[0].args
    assert first_critique_args[0] == independent_question

    assert len(captured_gateway_commands) == 1
    roles_and_contents = [(m.role, m.content) for m in captured_gateway_commands[0].messages[1:]]
    assert roles_and_contents == [
        ("user", "프리미엄 요금제 안내해 줘"),
        ("assistant", "월 29,000원입니다."),
        ("user", independent_question),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("session_state", ["missing", "empty_turns"])
async def test_agentic_ask_handles_missing_or_empty_session_gracefully(
    session_state: str,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    session_repo = MagicMock(spec=ConversationSessionRepository)
    if session_state == "missing":
        session_repo.find_by_id = AsyncMock(return_value=None)
    else:
        empty_session = ConversationSession.create("user-1", "첫 질문")
        session_repo.find_by_id = AsyncMock(return_value=empty_session)

    query_rewriter = MagicMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = True
    query_rewriter.rewrite = AsyncMock(return_value="호출되면 안 되는 재작성 질문")

    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    captured_gateway_commands = []
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(gw_cmd) -> AsyncIterator[str]:
        captured_gateway_commands.append(gw_cmd)
        yield "첫 질문 답변입니다."

    mock_llm_gateway.stream.side_effect = fake_stream

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=session_repo,
        query_rewriter=query_rewriter,
    )

    question = "거기서 환불 조건과 해지 절차를 비교해 줘"
    command = AgenticAskCommand(
        question=question,
        budget=IterationBudget.of(max_iterations=2, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
        session_id="session-empty-or-missing",
    )

    chunks = [c async for c in use_case.execute(command)]
    assert "".join(chunks) == "첫 질문 답변입니다."

    query_rewriter.is_follow_up.assert_not_called()
    query_rewriter.rewrite.assert_not_awaited()
    first_search_cmd = mock_hybrid_search.execute.await_args_list[0].args[0]
    assert first_search_cmd.query == question

    first_critique_args = mock_critique_generator.generate.await_args_list[0].args
    assert first_critique_args[0] == question

    assert len(captured_gateway_commands) == 1
    roles_and_contents = [(m.role, m.content) for m in captured_gateway_commands[0].messages[1:]]
    assert roles_and_contents == [("user", question)]


@pytest.mark.asyncio
async def test_agentic_ask_uses_provided_conversation_history_without_session_lookup(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock()

    provided_history = [
        {"role": "user", "content": "엔터프라이즈 보안 정책 알려줘"},
        {"role": "assistant", "content": "SSO와 감사 로그를 지원합니다."},
    ]
    rewritten_question = "엔터프라이즈 보안 정책의 SSO 설정 절차와 감사 로그 보관 주기를 비교해 줘"
    query_rewriter = MagicMock(spec=ConversationalQueryRewriter)
    query_rewriter.is_follow_up.return_value = True
    query_rewriter.rewrite = AsyncMock(return_value=rewritten_question)

    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.92
    )

    captured_gateway_commands = []
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(gw_cmd) -> AsyncIterator[str]:
        captured_gateway_commands.append(gw_cmd)
        yield "직접 전달된 이력 기반 답변입니다."

    mock_llm_gateway.stream.side_effect = fake_stream

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=session_repo,
        query_rewriter=query_rewriter,
    )

    original_question = "그것들의 설정 절차와 보관 주기를 비교해 줘"
    command = AgenticAskCommand(
        question=original_question,
        budget=IterationBudget.of(max_iterations=2, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
        session_id="session-should-not-be-queried",
        conversation_history=provided_history,
    )

    _ = [c async for c in use_case.execute(command)]

    session_repo.find_by_id.assert_not_awaited()
    query_rewriter.is_follow_up.assert_called_once_with(original_question, provided_history)
    query_rewriter.rewrite.assert_awaited_once_with(original_question, provided_history)

    first_search_cmd = mock_hybrid_search.execute.await_args_list[0].args[0]
    assert first_search_cmd.query == rewritten_question

    assert len(captured_gateway_commands) == 1
    roles_and_contents = [(m.role, m.content) for m in captured_gateway_commands[0].messages[1:]]
    assert roles_and_contents == [
        ("user", "엔터프라이즈 보안 정책 알려줘"),
        ("assistant", "SSO와 감사 로그를 지원합니다."),
        ("user", original_question),
    ]


@pytest.mark.asyncio
async def test_agentic_ask_filters_cot_inference_lines_and_masks_pii(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 수용 기준 1 검증:
    # LLM Gateway가 Step 1: 분석\n\n문서 내용에 따르면 정답입니다.\nThe final answer is 정답 방출 시
    # CoT 라인은 방출되지 않고 정제된 본문만 방출되며 PII 마스킹 유지
    raw_tokens = [
        "Step 1: 분석\n",
        "\n",
        "문서 내용에 따르면 담당자 연락처는 010-1234-5678 입니다.\n",
        "The final answer is 정답",
    ]
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        for t in raw_tokens:
            yield t

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="복합 질문",
        budget=IterationBudget.of(max_iterations=1, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    streamed_chunks = [c async for c in use_case.execute(command)]
    full_text = "".join(streamed_chunks)

    assert "Step 1: 분석" not in full_text
    assert "The final answer is 정답" not in full_text
    assert "문서 내용에 따르면 담당자 연락처는" in full_text
    assert "010-1234-5678" not in full_text
    assert "[REDACTED_KR_PHONE]" in full_text


@pytest.mark.asyncio
async def test_agentic_ask_fallback_confidence_when_budget_exhausted_with_chunks(
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 수용 기준 2 검증:
    # 1회차 실행 중 청크 2건(0.85, 0.72)이 검색되었으나 예산 소진으로 조기 종료될 때
    # confidence=0.85 (청크 최고점), missing=[]
    chunks = [
        SimilaritySearchResult(
            text="청크 내용 1",
            score=0.72,
            metadata=VectorDocumentMetadata(document_id="doc-1", file_name="f1.pdf", chunk_index=0),
        ),
        SimilaritySearchResult(
            text="청크 내용 2",
            score=0.85,
            metadata=VectorDocumentMetadata(document_id="doc-2", file_name="f2.pdf", chunk_index=1),
        ),
    ]
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    # 1회차 답변 생성 도중(또는 직후) 예산 소진 유도 (token_budget=1)
    command = AgenticAskCommand(
        question="1회차 예산 소진 질문",
        budget=IterationBudget.of(max_iterations=1, token_budget=1, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    # SPEC-116: 1회차 실행 중 청크가 있더라도 예산 소진 시 청크 점수로 둔갑하지 않고 0.0 정규화
    stream_chunks = [c async for c in use_case.execute(command)]

    # 비평(critique)은 예산 소진으로 호출되지 않아야 함
    mock_critique_generator.generate.assert_not_awaited()

    # 스트림 청크에 __CONFIDENCE 메타데이터 포함 확인
    confidence_chunks = [c for c in stream_chunks if c.startswith("__CONFIDENCE:")]
    assert len(confidence_chunks) == 1
    assert json.loads(confidence_chunks[0][len("__CONFIDENCE:") :]) == {
        "confidence": 0.0,
        "missing": [],
        "isBudgetExhausted": True,
    }

    # 마지막 progress 이벤트 확인
    assert len(events) >= 2
    final_event = events[-1]
    assert final_event["iteration"] == 1
    assert final_event["phase"] == "generating"
    assert final_event["confidence"] == 0.0
    assert final_event["missing"] == []
    assert final_event["isBudgetExhausted"] is True


@pytest.mark.asyncio
async def test_agentic_ask_fallback_confidence_when_budget_exhausted_with_no_chunks(
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 수용 기준 3 검증:
    # 1회차에 검색된 청크가 0건(chunks=[])이고 예산 소진 시
    # confidence=0.0, missing=[]
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[], query_embedding=[0.1, 0.2]
    )

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="문서 없는 예산 소진 질문",
        budget=IterationBudget.of(max_iterations=1, token_budget=1, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    _ = [c async for c in use_case.execute(command)]

    assert len(events) >= 2
    final_event = events[-1]
    assert final_event["iteration"] == 1
    assert final_event["phase"] == "generating"
    assert final_event["confidence"] == 0.0
    assert final_event["missing"] == []
    assert final_event["isBudgetExhausted"] is True


@pytest.mark.asyncio
async def test_agentic_ask_preserves_previous_confidence_when_exhausted_in_subsequent_iteration(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # SPEC-116 검증:
    # 1회차 비평에서 신뢰도 0.65가 산출된 후 2회차 생성 중 예산 소진 시
    # 비평이 수행되지 않았으므로 임의의 높은 점수(0.65)를 유지하지 않고 0.0으로 정규화
    mock_critique_generator.generate.return_value = Critique.of(
        answered=False,
        missing=["추가 보충 필요 항목"],
        next_query="보충 검색",
        confidence=0.65,
    )

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    # 1회차 3토큰 통과 후 2회차 6토큰 도달 시 토큰 예산 소진 유도
    command = AgenticAskCommand(
        question="2회차 예산 소진 질문",
        budget=IterationBudget.of(max_iterations=2, token_budget=6, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    _ = [c async for c in use_case.execute(command)]

    final_event = events[-1]
    assert final_event["iteration"] == 2
    assert final_event["phase"] == "generating"
    assert final_event["confidence"] == 0.0
    assert final_event["missing"] == []
    assert final_event["isBudgetExhausted"] is True


@pytest.mark.asyncio
async def test_agentic_ask_streams_exact_acceptance_criterion_1(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 수용 기준 1 전용 검증:
    # Given 복합 질문에 대해 LLM Gateway가
    # `Step 1: 분석\n\n문서 내용에 따르면 정답입니다.\nThe final answer is 정답` 생성 시
    # When AgenticAskUseCase.execute를 통해 스트리밍을 수신하면
    # Then 추론 라인은 방출되지 않고 정제된 답변 본문만 방출되어야 한다.
    raw_tokens = [
        "Step 1: 분석\n",
        "\n",
        "문서 내용에 따르면 정답입니다.\n",
        "The final answer is 정답",
    ]
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        for t in raw_tokens:
            yield t

    mock_llm_gateway.stream.side_effect = fake_stream

    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.95
    )

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="복합 질문 수용 기준 1",
        budget=IterationBudget.of(max_iterations=1, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    streamed_tokens = [c async for c in use_case.execute(command)]
    emitted_text = "".join(t for t in streamed_tokens if not t.startswith("__"))

    assert "Step 1: 분석" not in emitted_text
    assert "The final answer is 정답" not in emitted_text
    assert emitted_text.strip() == "문서 내용에 따르면 정답입니다."


@pytest.mark.asyncio
async def test_agentic_ask_preserves_zero_confidence_from_previous_critique_when_exhausted(
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # 2회차 이상에서 1회차 비평 신뢰도가 0.0이었을 때도 청크 점수로 왜곡되지 않고 보존되는지 검증
    chunks = [
        SimilaritySearchResult(
            text="청크 내용 1",
            score=0.92,
            metadata=VectorDocumentMetadata(document_id="doc-1", file_name="f1.pdf", chunk_index=0),
        )
    ]
    mock_hybrid_search = AsyncMock(spec=HybridSearchUseCase)
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    # 1회차 비평에서 0.0과 사유 산출
    mock_critique_generator.generate.return_value = Critique.of(
        answered=False,
        missing=["질문과 무관한 오답"],
        next_query="보충 쿼리",
        confidence=0.0,
    )

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "생성된 답변 라인\n"

    mock_llm_gateway.stream.side_effect = fake_stream

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="2회차 예산 소진 시 0.0 보존 질문",
        budget=IterationBudget.of(max_iterations=2, token_budget=6, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    _ = [c async for c in use_case.execute(command)]

    final_event = events[-1]
    assert final_event["iteration"] == 2
    assert final_event["phase"] == "generating"
    # SPEC-116: 예산 소진 시 안전한 미검증 기본 신뢰도(0.0)와 빈 missing 및 플래그 설정
    assert final_event["confidence"] == 0.0
    assert final_event["missing"] == []
    assert final_event["isBudgetExhausted"] is True


@pytest.mark.asyncio
async def test_agentic_ask_final_iteration_runs_critique_and_completes_when_satisfied(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # SPEC-129 AC 1:
    # max_iterations=2, 충분한 자원 예산에서 1회차 미충족 -> 2회차 비평 정상 실행 후 만족 완료
    mock_critique_generator.generate.side_effect = [
        Critique.of(
            answered=False,
            missing=["환불 기한"],
            next_query="환불 기한 세부 규정",
            confidence=0.5,
        ),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.92),
    ]
    mock_query_refiner.refine.return_value = "환불 기한 세부 규정"

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="환불 정책 안내",
        budget=IterationBudget.of(max_iterations=2, token_budget=30000, timeout_ms=20000),
        confidence_threshold=0.8,
    )

    chunks = [c async for c in use_case.execute(command)]

    assert "".join(chunks) == "테스트 답변입니다.\n\n테스트 답변입니다."
    assert not any(c.startswith("__CONFIDENCE:") for c in chunks)
    assert mock_critique_generator.generate.await_count == 2
    assert mock_query_refiner.refine.call_count == 1

    final_event = events[-1]
    assert final_event == {
        "iteration": 2,
        "phase": "critiquing",
        "confidence": 0.92,
        "missing": [],
        "refinedQueries": ["환불 기한 세부 규정"],
    }
    assert "isBudgetExhausted" not in final_event


@pytest.mark.asyncio
async def test_agentic_ask_final_iteration_runs_critique_and_preserves_unsatisfied_result(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # SPEC-129 AC 2:
    # max_iterations=2에서 2회차 비평이 기준 미달이어도 3회차로 넘어가지 않고 실제 비평 결과 유지
    mock_critique_generator.generate.side_effect = [
        Critique.of(
            answered=False,
            missing=["환불 기한"],
            next_query="환불 기한",
            confidence=0.4,
        ),
        Critique.of(
            answered=False,
            missing=["수수료 예외 규정"],
            next_query="수수료 예외 규정",
            confidence=0.55,
        ),
    ]
    mock_query_refiner.refine.return_value = "환불 기한 검색"

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="환불 및 수수료 정책",
        budget=IterationBudget.of(max_iterations=2, token_budget=30000, timeout_ms=20000),
        confidence_threshold=0.8,
    )

    chunks = [c async for c in use_case.execute(command)]

    assert "".join(chunks) == "테스트 답변입니다.\n\n테스트 답변입니다."
    assert not any(c.startswith("__CONFIDENCE:") for c in chunks)
    assert mock_hybrid_search.execute.await_count == 2
    assert mock_critique_generator.generate.await_count == 2
    assert mock_query_refiner.refine.call_count == 1

    final_event = events[-1]
    assert final_event == {
        "iteration": 2,
        "phase": "critiquing",
        "confidence": 0.55,
        "missing": ["수수료 예외 규정"],
        "refinedQueries": ["환불 기한 검색"],
    }
    assert "isBudgetExhausted" not in final_event


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answered", "confidence", "missing"),
    [
        (True, 0.91, []),
        (False, 0.52, ["추가 근거 필요"]),
    ],
)
async def test_agentic_ask_max_iterations_one_runs_critique_without_refining(
    answered: bool,
    confidence: float,
    missing: list[str],
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # SPEC-129 AC 3:
    # max_iterations=1, 충분한 자원 예산에서 1회차 비평이 정상 실행되고 정제 없이 종료
    mock_critique_generator.generate.return_value = Critique.of(
        answered=answered,
        missing=missing,
        next_query="보완 쿼리",
        confidence=confidence,
    )

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="단일 회차 비평 검증 질문",
        budget=IterationBudget.of(max_iterations=1, token_budget=30000, timeout_ms=20000),
        confidence_threshold=0.8,
    )

    chunks = [c async for c in use_case.execute(command)]

    assert "".join(chunks) == "테스트 답변입니다."
    assert not any(c.startswith("__CONFIDENCE:") for c in chunks)
    assert mock_critique_generator.generate.await_count == 1
    mock_query_refiner.refine.assert_not_called()

    final_event = events[-1]
    assert final_event == {
        "iteration": 1,
        "phase": "critiquing",
        "confidence": confidence,
        "missing": missing,
    }
    assert "isBudgetExhausted" not in final_event


@pytest.mark.asyncio
async def test_agentic_ask_stops_after_critique_when_timeout_exhausted_during_critique(
    monkeypatch: pytest.MonkeyPatch,
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # SPEC-129 AC 5:
    # 1회차 비평 도중 timeout_ms에 도달하면 2회차로 넘어가지 않고 방금 수행한 실제 비평 결과 유지
    current_time = 100.0

    def fake_monotonic() -> float:
        return current_time

    monkeypatch.setattr(
        "ai_service.rag.application.agentic_ask_use_case.time.monotonic", fake_monotonic
    )

    async def slow_critique(_q, _raw, _chunks, _tenant) -> Critique:
        nonlocal current_time
        # 비평 수행 중 6초 경과 -> timeout_ms=5000 초과
        current_time += 6.0
        return Critique.of(
            answered=False,
            missing=["상세 수수료 표"],
            next_query="상세 수수료 표",
            confidence=0.45,
        )

    mock_critique_generator.generate.side_effect = slow_critique

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="비평 중 타임아웃 테스트",
        budget=IterationBudget.of(max_iterations=3, token_budget=30000, timeout_ms=5000),
        confidence_threshold=0.8,
    )

    chunks = [c async for c in use_case.execute(command)]

    assert "".join(chunks) == "테스트 답변입니다."
    assert not any(c.startswith("__CONFIDENCE:") for c in chunks)
    assert mock_hybrid_search.execute.await_count == 1
    assert mock_critique_generator.generate.await_count == 1
    mock_query_refiner.refine.assert_not_called()

    final_event = events[-1]
    assert final_event == {
        "iteration": 1,
        "phase": "critiquing",
        "confidence": 0.45,
        "missing": ["상세 수수료 표"],
    }
    assert "isBudgetExhausted" not in final_event


@pytest.mark.asyncio
async def test_agentic_ask_critique_exception_falls_back_safely_without_aborting_stream(
    caplog: pytest.LogCaptureFixture,
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
):
    # SPEC-129 AC 6:
    # 비평 LLM 호출이 예외를 던지더라도 스트림을 에러로 중단시키지 않고 경고 로그 후 안전 폴백 종료
    mock_critique_generator.generate.side_effect = [
        Critique.of(
            answered=False,
            missing=["추가 항목"],
            next_query="추가 항목 검색",
            confidence=0.4,
        ),
        RuntimeError("Critique LLM 일시 장애"),
    ]
    mock_query_refiner.refine.return_value = "추가 항목 검색"

    events: list[dict] = []

    async def on_progress(data: dict) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=on_progress,
    )

    command = AgenticAskCommand(
        question="비평 예외 폴백 테스트",
        budget=IterationBudget.of(max_iterations=2, token_budget=30000, timeout_ms=20000),
        confidence_threshold=0.8,
    )

    with caplog.at_level("WARNING"):
        chunks = [c async for c in use_case.execute(command)]

    assert "".join(chunks) == "테스트 답변입니다.\n\n테스트 답변입니다."
    assert not any(c.startswith("__CONFIDENCE:") for c in chunks)
    assert mock_critique_generator.generate.await_count == 2
    assert any(
        "AgenticAskUseCase 비평 생성 실패 (안전 폴백 적용): iteration=2" in rec.message
        for rec in caplog.records
    )

    final_event = events[-1]
    assert final_event == {
        "iteration": 2,
        "phase": "critiquing",
        "confidence": 0.0,
        "missing": [],
        "refinedQueries": ["추가 항목 검색"],
    }
    assert "isBudgetExhausted" not in final_event


@pytest.mark.asyncio
async def test_agentic_ask_emits_updated_eval_contexts_across_iterations(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    parent_1 = ("1회차 원문 본문 " * 40) + "연락처 010-9876-5432"
    parent_2 = "2회차 고득점 원문 본문 " * 40
    assert len(parent_1) > 300
    assert len(parent_2) > 300

    chunk_iter1_a = SimilaritySearchResult(
        text="자식 1A",
        score=0.75,
        metadata=VectorDocumentMetadata(
            document_id="doc-1",
            file_name="doc1.pdf",
            chunk_index=0,
            parent_chunk_id="parent-1",
            parent_text=parent_1,
        ),
    )
    chunk_iter1_dup = SimilaritySearchResult(
        text="자식 1B (동일 부모)",
        score=0.70,
        metadata=VectorDocumentMetadata(
            document_id="doc-1",
            file_name="doc1.pdf",
            chunk_index=1,
            parent_chunk_id="parent-1",
            parent_text=parent_1,
        ),
    )
    chunk_iter2 = SimilaritySearchResult(
        text="자식 2",
        score=0.95,
        metadata=VectorDocumentMetadata(
            document_id="doc-2",
            file_name="doc2.pdf",
            chunk_index=0,
            parent_chunk_id="parent-2",
            parent_text=parent_2,
        ),
    )

    mock_hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_iter1_a, chunk_iter1_dup], query_embedding=[0.1, 0.2]),
        HybridSearchResult(chunks=[chunk_iter2], query_embedding=[0.2, 0.3]),
    ]
    mock_critique_generator.generate.side_effect = [
        Critique.of(answered=False, missing=["세부 기준"], next_query="세부 기준", confidence=0.4),
        Critique.of(answered=True, missing=[], next_query="", confidence=0.92),
    ]
    mock_query_refiner.refine.return_value = "세부 기준"

    emitted: list[list[str]] = []

    async def on_contexts(contexts: list[str]) -> None:
        emitted.append(contexts)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="다회차 컨텍스트 테스트",
        budget=IterationBudget.of(max_iterations=2, token_budget=30000, timeout_ms=20000),
        confidence_threshold=0.8,
        on_contexts=on_contexts,
    )
    _ = [chunk async for chunk in use_case.execute(command)]

    assert len(emitted) == 2
    # 1회차: 동일 부모 중복 제거 + PII 마스킹
    assert len(emitted[0]) == 1
    assert "010-9876-5432" not in emitted[0][0]
    assert "[REDACTED_KR_PHONE]" in emitted[0][0]
    assert len(emitted[0][0]) > 300
    # 2회차: score 내림차순 누적 (doc-2가 0.95로 먼저)
    assert len(emitted[1]) == 2
    assert emitted[1][0] == parent_2.strip()
    assert "[REDACTED_KR_PHONE]" in emitted[1][1]


@pytest.mark.asyncio
async def test_agentic_ask_emits_empty_contexts_on_first_iteration_with_no_chunks(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[], query_embedding=[0.1, 0.2]
    )
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    emitted: list[list[str]] = []
    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="청크 없음 테스트",
        budget=IterationBudget.of(max_iterations=1, token_budget=30000, timeout_ms=20000),
        on_contexts=lambda ctx: emitted.append(ctx),
    )
    _ = [chunk async for chunk in use_case.execute(command)]

    assert emitted == [[]]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async_callback", [False, True])
async def test_agentic_ask_isolates_on_contexts_exception(
    is_async_callback: bool,
    caplog: pytest.LogCaptureFixture,
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[
            SimilaritySearchResult(
                text="본문",
                score=0.9,
                metadata=VectorDocumentMetadata(
                    document_id="doc-1", file_name="doc.pdf", chunk_index=0
                ),
            )
        ],
        query_embedding=[0.1, 0.2],
    )
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.95
    )

    def failing_sync(_contexts: list[str]) -> None:
        raise RuntimeError("sync error")

    async def failing_async(_contexts: list[str]) -> None:
        raise RuntimeError("async error")

    callback = failing_async if is_async_callback else failing_sync

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="콜백 예외 테스트",
        budget=IterationBudget.of(max_iterations=1, token_budget=30000, timeout_ms=20000),
        on_contexts=callback,
    )

    with caplog.at_level("WARNING"):
        stream_items = [chunk async for chunk in use_case.execute(command)]

    assert any("테스트" in item for item in stream_items)
    assert any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async_callback", [False, True])
async def test_agentic_ask_cancels_immediately_on_entry(
    is_async_callback: bool,
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    mock_session_repo = AsyncMock(spec=ConversationSessionRepository)
    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    events: list[dict] = []

    async def async_cancelled() -> bool:
        return True

    callback = async_cancelled if is_async_callback else (lambda: True)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=lambda data: events.append(data),
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    command = AgenticAskCommand(
        question="즉시 취소 질문",
        budget=IterationBudget.of(max_iterations=3, token_budget=1000, timeout_ms=5000),
        session_id="sess-1",
        is_cancelled=callback,
    )
    results = [chunk async for chunk in use_case.execute(command)]

    assert results == []
    assert events == []
    mock_session_repo.find_by_id.assert_not_called()
    mock_query_rewriter.rewrite.assert_not_called()
    mock_hybrid_search.execute.assert_not_called()
    mock_llm_gateway.stream.assert_not_called()
    mock_critique_generator.generate.assert_not_called()


@pytest.mark.asyncio
async def test_agentic_ask_cancels_before_first_iteration_search(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    cancelled = False
    events: list[dict] = []

    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = True

    async def fake_rewrite(
        _question: str, _history: list[dict[str, str]], **_kwargs: object
    ) -> str:
        nonlocal cancelled
        cancelled = True
        return "재작성된 질문"

    mock_query_rewriter.rewrite.side_effect = fake_rewrite

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=lambda data: events.append(data),
        query_rewriter=mock_query_rewriter,
    )

    command = AgenticAskCommand(
        question="후속 질문",
        budget=IterationBudget.of(max_iterations=3, token_budget=1000, timeout_ms=5000),
        conversation_history=[{"role": "user", "content": "이전 질문"}],
        is_cancelled=lambda: cancelled,
    )
    results = [chunk async for chunk in use_case.execute(command)]

    assert results == []
    assert events == []
    mock_query_rewriter.rewrite.assert_awaited_once()
    mock_hybrid_search.execute.assert_not_called()
    mock_llm_gateway.stream.assert_not_called()


@pytest.mark.asyncio
async def test_agentic_ask_cancels_after_hybrid_search_before_generating(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    cancelled = False
    events: list[dict] = []

    async def fake_search(_cmd) -> HybridSearchResult:
        nonlocal cancelled
        cancelled = True
        return HybridSearchResult(
            chunks=[
                SimilaritySearchResult(
                    text="문서 본문",
                    score=0.9,
                    metadata=VectorDocumentMetadata(
                        document_id="doc-1", file_name="doc.pdf", chunk_index=0
                    ),
                )
            ],
            query_embedding=[0.1, 0.2],
        )

    mock_hybrid_search.execute.side_effect = fake_search

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=lambda data: events.append(data),
    )

    command = AgenticAskCommand(
        question="검색 후 생성 전 취소",
        budget=IterationBudget.of(max_iterations=3, token_budget=1000, timeout_ms=5000),
        is_cancelled=lambda: cancelled,
    )
    results = [chunk async for chunk in use_case.execute(command)]

    assert results == []
    assert [e["phase"] for e in events] == ["searching"]
    mock_hybrid_search.execute.assert_awaited_once()
    mock_llm_gateway.stream.assert_not_called()
    mock_critique_generator.generate.assert_not_called()


@pytest.mark.asyncio
async def test_agentic_ask_cancels_mid_raw_stream_skips_budget_exhausted_and_critique(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    cancelled = False
    raw_stream_closed = False
    pulled_tokens: list[str] = []
    events: list[dict] = []

    class TrackingRawStream:
        def __init__(self, tokens: list[str]) -> None:
            self._tokens = iter(tokens)

        def __aiter__(self) -> "TrackingRawStream":
            return self

        async def __anext__(self) -> str:
            nonlocal cancelled
            try:
                tok = next(self._tokens)
            except StopIteration as exc:
                raise StopAsyncIteration from exc
            pulled_tokens.append(tok)
            if len(pulled_tokens) == 2:
                cancelled = True
            return tok

        async def aclose(self) -> None:
            nonlocal raw_stream_closed
            raw_stream_closed = True

    mock_llm_gateway = MagicMock(spec=LlmGatewayService)
    # 1번째 토큰(10토큰 < 예산 15) 통과 후 2번째 토큰에서 개행 전 취소 발생
    mock_llm_gateway.stream.side_effect = lambda _cmd: TrackingRawStream(
        ["A" * 40, "B" * 40, "C" * 40]
    )

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=lambda data: events.append(data),
    )

    command = AgenticAskCommand(
        question="원시 스트림 중 취소",
        budget=IterationBudget.of(max_iterations=2, token_budget=15, timeout_ms=5000),
        is_cancelled=lambda: cancelled,
    )
    results = [chunk async for chunk in use_case.execute(command)]

    assert raw_stream_closed is True
    assert pulled_tokens == ["A" * 40, "B" * 40]
    assert not any(r.startswith("__CONFIDENCE:") for r in results)
    assert not any(e.get("isBudgetExhausted") for e in events)
    assert not any(e.get("phase") == "critiquing" for e in events)
    mock_critique_generator.generate.assert_not_called()


@pytest.mark.asyncio
async def test_agentic_ask_cancels_after_critique_before_second_iteration_refine(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    cancelled = False
    events: list[dict] = []

    async def fake_critique(*_args, **_kwargs) -> Critique:
        nonlocal cancelled
        cancelled = True
        return Critique.of(
            answered=False,
            missing=["추가 근거"],
            next_query="추가 근거 검색",
            confidence=0.4,
        )

    mock_critique_generator.generate.side_effect = fake_critique

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=lambda data: events.append(data),
    )

    command = AgenticAskCommand(
        question="비평 직후 2회차 진입 전 취소",
        budget=IterationBudget.of(max_iterations=3, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
        is_cancelled=lambda: cancelled,
    )
    results = [chunk async for chunk in use_case.execute(command)]

    assert "".join(results) == "테스트 답변입니다."
    assert mock_hybrid_search.execute.await_count == 1
    assert mock_llm_gateway.stream.call_count == 1
    assert mock_critique_generator.generate.await_count == 1
    mock_query_refiner.refine.assert_not_called()
    assert not any(e.get("phase") == "refining" for e in events)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async_callback", [False, True])
async def test_agentic_ask_isolates_is_cancelled_callback_exception(
    is_async_callback: bool,
    caplog: pytest.LogCaptureFixture,
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.95
    )

    def failing_sync() -> bool:
        raise RuntimeError("redis connection reset")

    async def failing_async() -> bool:
        raise RuntimeError("redis connection reset")

    callback = failing_async if is_async_callback else failing_sync

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="취소 콜백 예외 테스트",
        budget=IterationBudget.of(max_iterations=1, token_budget=1000, timeout_ms=5000),
        is_cancelled=callback,
    )

    with caplog.at_level("WARNING"):
        stream_items = [chunk async for chunk in use_case.execute(command)]

    assert "".join(stream_items) == "테스트 답변입니다."
    assert any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async_cb", [False, True])
async def test_agentic_ask_delivers_sources_and_budget_exhausted_via_callbacks(
    is_async_cb: bool,
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    chunk_iter1 = SimilaritySearchResult(
        text="1회차 근거 문서",
        score=0.85,
        metadata=VectorDocumentMetadata(
            document_id="doc-1",
            file_name="iter1.pdf",
            chunk_index=0,
        ),
    )
    chunk_iter2 = SimilaritySearchResult(
        text="2회차 근거 문서",
        score=0.92,
        metadata=VectorDocumentMetadata(
            document_id="doc-2",
            file_name="iter2.pdf",
            chunk_index=1,
        ),
    )
    mock_hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_iter1], query_embedding=[0.1, 0.2]),
        HybridSearchResult(chunks=[chunk_iter2], query_embedding=[0.3, 0.4]),
    ]
    mock_critique_generator.generate.return_value = Critique.of(
        answered=False,
        missing=["추가 근거"],
        next_query="추가 근거 검색",
        confidence=0.45,
    )

    received_sources: list[list[dict]] = []
    received_confidence: list[dict] = []

    if is_async_cb:

        async def on_sources(s: list[dict]) -> None:
            received_sources.append(s)

        async def on_confidence(m: dict) -> None:
            received_confidence.append(m)

    else:

        def on_sources(s: list[dict]) -> None:
            received_sources.append(s)

        def on_confidence(m: dict) -> None:
            received_confidence.append(m)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    assert use_case.supports_structured_metadata_callbacks is True

    # 1회차(3토큰) 후 2회차 생성 완료 시 누적 6토큰으로 예산 소진 유도
    command = AgenticAskCommand(
        question="다회차 출처 갱신 및 예산 소진 콜백 테스트",
        budget=IterationBudget.of(max_iterations=3, token_budget=6, timeout_ms=5000),
        confidence_threshold=0.8,
        on_sources=on_sources,
        on_confidence=on_confidence,
    )

    stream_items = [chunk async for chunk in use_case.execute(command)]

    assert not any(
        item.startswith(("__SOURCES:", "__CONFIDENCE:", "__REWRITTEN_QUERY:"))
        for item in stream_items
    )
    assert "".join(stream_items) == "테스트 답변입니다.\n\n테스트 답변입니다."
    assert len(received_sources) == 2
    assert [s["fileName"] for s in received_sources[0]] == ["iter1.pdf"]
    assert {s["fileName"] for s in received_sources[1]} == {"iter1.pdf", "iter2.pdf"}
    assert received_confidence == [
        {"confidence": 0.0, "missing": [], "isBudgetExhausted": True}
    ]


@pytest.mark.asyncio
async def test_agentic_ask_propagates_metadata_callback_exceptions(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[
            SimilaritySearchResult(
                text="근거",
                score=0.9,
                metadata=VectorDocumentMetadata(
                    document_id="doc-1", file_name="guide.pdf", chunk_index=0
                ),
            )
        ],
        query_embedding=[0.1, 0.2],
    )

    async def failing_on_sources(_sources: list[dict]) -> None:
        raise RuntimeError("publish sources error")

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
    )

    command = AgenticAskCommand(
        question="콜백 예외 전파 테스트",
        budget=IterationBudget.of(max_iterations=1, token_budget=1000, timeout_ms=5000),
        on_sources=failing_on_sources,
    )

    with pytest.raises(RuntimeError, match="publish sources error"):
        _ = [chunk async for chunk in use_case.execute(command)]


@pytest.mark.asyncio
async def test_agentic_ask_propagates_is_cancelled_to_rewrite_search_and_critique(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    chunk = SimilaritySearchResult(
        text="근거 문서",
        score=0.9,
        metadata=VectorDocumentMetadata(document_id="doc-1", file_name="doc.pdf", chunk_index=0),
    )
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[chunk], query_embedding=[0.1, 0.2]
    )
    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.return_value = "재작성된 복합 질문"
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.92
    )

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        query_rewriter=mock_query_rewriter,
    )

    def check_cb() -> bool:
        return False

    history = [{"role": "user", "content": "이전 질문"}]
    command = AgenticAskCommand(
        question="그것 상세히",
        budget=IterationBudget.of(max_iterations=2, token_budget=1000, timeout_ms=5000),
        conversation_history=history,
        is_cancelled=check_cb,
    )
    _ = [item async for item in use_case.execute(command)]

    mock_query_rewriter.rewrite.assert_awaited_once_with(
        "그것 상세히", history, is_cancelled=check_cb
    )
    search_cmd = mock_hybrid_search.execute.await_args.args[0]
    assert search_cmd.is_cancelled is check_cb
    mock_critique_generator.generate.assert_awaited_once_with(
        "재작성된 복합 질문",
        "테스트 답변입니다.",
        [chunk],
        "default",
        is_cancelled=check_cb,
    )


@pytest.mark.asyncio
async def test_agentic_ask_cancels_mid_real_critique_stream_closes_stream_and_stops_immediately(
    mock_get_active_prompt: AsyncMock,
    mock_query_refiner: MagicMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    from ai_service.core.config import Settings
    from ai_service.rag.application.hyde_service import HydeService
    from ai_service.rag.application.query_decomposer_service import QueryDecomposer
    from ai_service.rag.application.rrf_fusion_service import RrfFusionService

    cancelled = False
    critique_closed = False
    critique_pulled: list[str] = []
    events: list[dict] = []

    class TrackingCritiqueStream:
        def __init__(self, tokens: list[str]) -> None:
            self._tokens = tokens
            self._idx = 0

        def __aiter__(self) -> "TrackingCritiqueStream":
            return self

        async def __anext__(self) -> str:
            nonlocal cancelled
            if self._idx >= len(self._tokens):
                raise StopAsyncIteration
            tok = self._tokens[self._idx]
            self._idx += 1
            critique_pulled.append(tok)
            if self._idx == 1:
                cancelled = True
            return tok

        async def aclose(self) -> None:
            nonlocal critique_closed
            critique_closed = True

    llm_gateway = MagicMock(spec=LlmGatewayService)

    def stream_dispatch(cmd):
        if cmd.feature == "rag-critique":
            return TrackingCritiqueStream(['{"answered": ', 'false, "confidence": ', "0.3}"])

        async def answer_gen() -> AsyncIterator[str]:
            yield "1회차 답변입니다."

        return answer_gen()

    llm_gateway.stream.side_effect = stream_dispatch

    embedding_provider = AsyncMock()
    embedding_provider.embed.return_value = [[0.1, 0.2, 0.3]]
    vector_store = AsyncMock()
    vector_store.find_similar.return_value = [
        SimilaritySearchResult(
            text="근거 본문",
            score=0.9,
            metadata=VectorDocumentMetadata(
                document_id="doc-1", file_name="guide.pdf", chunk_index=0
            ),
        )
    ]
    lexical_search = AsyncMock()
    lexical_search.search_by_text.return_value = []
    reranker = AsyncMock()

    real_hybrid_search = HybridSearchUseCase(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        lexical_search=lexical_search,
        reranker=reranker,
        rrf_fusion=RrfFusionService(),
        hyde_service=HydeService(llm_gateway),
        query_decomposer=QueryDecomposer(llm_gateway),
        settings=Settings(reranker_enabled=False),
    )
    real_critique = CritiqueGeneratorService(llm_gateway=llm_gateway)
    real_rewriter = ConversationalQueryRewriter(llm_gateway=llm_gateway)

    use_case = AgenticAskUseCase(
        hybrid_search=real_hybrid_search,
        llm_gateway=llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=real_critique,
        query_refiner=mock_query_refiner,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        on_progress=lambda data: events.append(data),
        query_rewriter=real_rewriter,
    )

    received_confidence: list[dict] = []
    command = AgenticAskCommand(
        question="복합 질문 비평 중 취소 테스트",
        budget=IterationBudget.of(max_iterations=3, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
        is_cancelled=lambda: cancelled,
        on_confidence=lambda meta: received_confidence.append(meta),
    )
    results = [item async for item in use_case.execute(command)]

    assert critique_closed is True
    assert critique_pulled == ['{"answered": ']
    assert received_confidence == []
    assert not any(item.startswith("__CONFIDENCE:") for item in results)
    mock_query_refiner.refine.assert_not_called()
    critiquing_events = [e for e in events if e.get("phase") == "critiquing"]
    # 비평 시작 시 1회만 발행되고 취소 후 완료 critiquing 이벤트는 발행되지 않음
    assert len(critiquing_events) == 1
    assert not any(e.get("phase") == "refining" for e in events)




