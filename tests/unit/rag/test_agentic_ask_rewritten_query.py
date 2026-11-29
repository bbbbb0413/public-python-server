from collections.abc import AsyncIterator
from typing import Any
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
from ai_service.rag.schemas import Critique, IterationBudget


@pytest.fixture
def mock_hybrid_search() -> AsyncMock:
    mock = AsyncMock(spec=HybridSearchUseCase)
    chunk = SimilaritySearchResult(
        text="문서 본문",
        score=0.85,
        metadata=VectorDocumentMetadata(
            file_name="test.txt",
            chunk_index=0,
            document_id="doc-1",
        ),
    )
    mock.execute.return_value = HybridSearchResult(chunks=[chunk], query_embedding=[0.1, 0.2])
    return mock


@pytest.fixture
def mock_llm_gateway() -> MagicMock:
    mock = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        yield "답변입니다."

    mock.stream.side_effect = fake_stream
    return mock


@pytest.fixture
def mock_get_active_prompt() -> AsyncMock:
    mock = AsyncMock(spec=PromptService)
    mock.execute.return_value = PromptTemplate.create(
        "rag-qa-system", "Context: {{context}}", ["context"]
    )
    return mock


@pytest.fixture
def mock_critique_generator() -> AsyncMock:
    mock = AsyncMock(spec=CritiqueGeneratorService)
    mock.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.95
    )
    return mock


@pytest.fixture
def mock_query_refiner() -> MagicMock:
    return MagicMock(spec=QueryRefinerService)


@pytest.fixture
def mock_query_rewriter() -> AsyncMock:
    mock = AsyncMock(spec=ConversationalQueryRewriter)
    mock.is_follow_up.return_value = False
    return mock


@pytest.mark.asyncio
async def test_agentic_ask_emits_rewritten_query_in_first_searching_progress(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.return_value = "산업안전보건법 적용 대상"

    events: list[dict[str, Any]] = []

    async def on_progress(data: dict[str, Any]) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        query_rewriter=mock_query_rewriter,
    )

    command = AgenticAskCommand(
        question="그 법률의 적용 대상은 누구인가요?",
        conversation_history=[{"role": "user", "content": "산업안전보건법 알려줘"}],
        budget=IterationBudget.of(max_iterations=2, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
        on_progress=on_progress,
    )

    _ = [c async for c in use_case.execute(command)]

    # 1회차 searching 이벤트에 nextQuery가 재작성 검색어로 전달되었는지 검증
    first_searching_event = next(
        e for e in events if e.get("iteration") == 1 and e.get("phase") == "searching"
    )
    assert first_searching_event.get("nextQuery") == "산업안전보건법 적용 대상"


@pytest.mark.asyncio
async def test_agentic_ask_does_not_emit_next_query_in_first_searching_when_not_rewritten(
    mock_hybrid_search: AsyncMock,
    mock_llm_gateway: MagicMock,
    mock_get_active_prompt: AsyncMock,
    mock_critique_generator: AsyncMock,
    mock_query_refiner: MagicMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    mock_query_rewriter.is_follow_up.return_value = False

    events: list[dict[str, Any]] = []

    async def on_progress(data: dict[str, Any]) -> None:
        events.append(data)

    use_case = AgenticAskUseCase(
        hybrid_search=mock_hybrid_search,
        llm_gateway=mock_llm_gateway,
        get_active_prompt=mock_get_active_prompt,
        critique_generator=mock_critique_generator,
        query_refiner=mock_query_refiner,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        query_rewriter=mock_query_rewriter,
    )

    command = AgenticAskCommand(
        question="독립적인 질문",
        budget=IterationBudget.of(max_iterations=2, token_budget=1000, timeout_ms=5000),
        confidence_threshold=0.8,
        on_progress=on_progress,
    )

    _ = [c async for c in use_case.execute(command)]

    first_searching_event = next(
        e for e in events if e.get("iteration") == 1 and e.get("phase") == "searching"
    )
    assert first_searching_event.get("nextQuery") is None
