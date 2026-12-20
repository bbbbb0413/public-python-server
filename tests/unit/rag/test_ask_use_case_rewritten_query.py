import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from ai_service.core.config import Settings
from ai_service.knowledge.schemas import SimilaritySearchResult, VectorDocumentMetadata
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.prompt.schemas import PromptTemplate
from ai_service.prompt.service import PromptService
from ai_service.rag.application.ask_command import AskCommand
from ai_service.rag.application.ask_use_case import AskUseCase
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
from ai_service.rag.infrastructure.cache.redis_semantic_cache_adapter import SemanticCacheHit
from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import Critique


@pytest.fixture
def mock_hybrid_search() -> AsyncMock:
    mock = AsyncMock(spec=HybridSearchUseCase)
    chunk = SimilaritySearchResult(
        text="문서 내용입니다.",
        score=0.9,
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

    async def fake_stream(_command):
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
def mock_llm_cache() -> AsyncMock:
    mock = AsyncMock()
    mock.get.return_value = None
    mock.store.return_value = None
    return mock


@pytest.fixture
def mock_semantic_cache() -> AsyncMock:
    mock = AsyncMock()
    mock.find_similar.return_value = None
    mock.store.return_value = None
    return mock


@pytest.fixture
def mock_session_repo() -> AsyncMock:
    mock = AsyncMock(spec=ConversationSessionRepository)
    mock.find_by_id.return_value = None
    return mock


@pytest.fixture
def mock_query_rewriter() -> AsyncMock:
    mock = AsyncMock(spec=ConversationalQueryRewriter)
    mock.is_follow_up.return_value = False
    return mock


@pytest.fixture
def settings() -> Settings:
    return Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=False,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )


@pytest.mark.asyncio
async def test_ask_use_case_emits_rewritten_query_prefix_when_rewritten(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.return_value = "산업안전보건법 적용 대상"

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    command = AskCommand(
        question="그 법률의 적용 대상은 누구인가요?",
        conversation_history=[{"role": "user", "content": "산업안전보건법에 대해 알려줘"}],
    )
    chunks = [chunk async for chunk in use_case.execute(command)]

    assert "__REWRITTEN_QUERY:산업안전보건법 적용 대상" in chunks
    # 스트림 초기에 방출되는지 확인 (소스를 알리기 전 혹은 최상단)
    idx_rewritten = chunks.index("__REWRITTEN_QUERY:산업안전보건법 적용 대상")
    idx_sources = next(i for i, c in enumerate(chunks) if c.startswith("__SOURCES:"))
    assert idx_rewritten < idx_sources


@pytest.mark.asyncio
async def test_ask_use_case_does_not_emit_rewritten_query_when_same_question(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    mock_query_rewriter.is_follow_up.return_value = False

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    command = AskCommand(question="독립적인 질문")
    chunks = [chunk async for chunk in use_case.execute(command)]

    assert not any(c.startswith("__REWRITTEN_QUERY:") for c in chunks)


@pytest.mark.asyncio
async def test_ask_use_case_passes_rewritten_question_to_critique_on_new_generation(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.return_value = "산업안전보건법 적용 대상"

    call_order: list[tuple[str, object]] = []

    async def on_progress(payload: dict[str, object]) -> None:
        call_order.append(("progress", payload))

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)

    async def fake_generate(question: str, answer: str, chunks: list, tenant: str) -> Critique:
        call_order.append(("generate", question))
        return Critique.of(answered=True, missing=[], next_query="", confidence=0.92)

    mock_critique_generator.generate.side_effect = fake_generate

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(
        question="그 법률 적용 대상은?",
        conversation_history=[{"role": "user", "content": "산업안전보건법에 대해 알려줘"}],
        on_progress=on_progress,
    )
    results = [chunk async for chunk in use_case.execute(command)]

    expected_chunks = mock_hybrid_search.execute.return_value.chunks
    mock_critique_generator.generate.assert_awaited_once_with(
        "산업안전보건법 적용 대상", "답변입니다.", expected_chunks, "default"
    )
    assert call_order == [
        ("progress", {"iteration": 0, "phase": "critiquing"}),
        ("generate", "산업안전보건법 적용 대상"),
    ]
    assert json.loads(results[-1][len("__CONFIDENCE:") :]) == {"confidence": 0.92, "missing": []}


@pytest.mark.asyncio
async def test_ask_use_case_passes_rewritten_question_to_critique_on_l1_cache_hit(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.return_value = "산업안전보건법 적용 대상"
    mock_llm_cache.get.return_value = "L1 캐시된 답변입니다."

    call_order: list[tuple[str, object]] = []

    async def on_progress(payload: dict[str, object]) -> None:
        call_order.append(("progress", payload))

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)

    async def fake_generate(question: str, answer: str, chunks: list, tenant: str) -> Critique:
        call_order.append(("generate", question))
        return Critique.of(answered=True, missing=[], next_query="", confidence=0.95)

    mock_critique_generator.generate.side_effect = fake_generate

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(
        question="그 법률 적용 대상은?",
        conversation_history=[{"role": "user", "content": "산업안전보건법에 대해 알려줘"}],
        on_progress=on_progress,
    )
    results = [chunk async for chunk in use_case.execute(command)]

    expected_chunks = mock_hybrid_search.execute.return_value.chunks
    mock_critique_generator.generate.assert_awaited_once_with(
        "산업안전보건법 적용 대상", "L1 캐시된 답변입니다.", expected_chunks, "default"
    )
    assert call_order == [
        ("progress", {"iteration": 0, "phase": "critiquing"}),
        ("generate", "산업안전보건법 적용 대상"),
    ]
    assert json.loads(results[-1][len("__CONFIDENCE:") :]) == {"confidence": 0.95, "missing": []}
    mock_llm_gateway.stream.assert_not_called()


@pytest.mark.asyncio
async def test_ask_use_case_bypasses_l2_semantic_cache_and_passes_rewritten_question_to_critique(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    """SPEC-138: 다중 턴 후속 질문은 L2 시맨틱 캐시를 우회해 LLM 생성 경로를 타며
    재작성된 검색어를 비평 생성기에 전달한다.
    """
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.return_value = "산업안전보건법 적용 대상"
    mock_llm_cache.get.return_value = None
    settings.semantic_cache_enabled = True
    mock_semantic_cache.find_similar.return_value = SemanticCacheHit(
        answer="L2 시맨틱 캐시된 답변입니다.",
        score=0.93,
    )

    call_order: list[tuple[str, object]] = []

    async def on_progress(payload: dict[str, object]) -> None:
        call_order.append(("progress", payload))

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)

    async def fake_generate(question: str, answer: str, chunks: list, tenant: str) -> Critique:
        call_order.append(("generate", question))
        return Critique.of(answered=True, missing=[], next_query="", confidence=0.89)

    mock_critique_generator.generate.side_effect = fake_generate

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=RagContentValidator(),
        secret_pii_scanner=SecretPiiScanner(),
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(
        question="그 법률 적용 대상은?",
        conversation_history=[{"role": "user", "content": "산업안전보건법에 대해 알려줘"}],
        on_progress=on_progress,
    )
    results = [chunk async for chunk in use_case.execute(command)]

    expected_chunks = mock_hybrid_search.execute.return_value.chunks
    mock_semantic_cache.find_similar.assert_not_called()
    mock_semantic_cache.store.assert_not_called()
    mock_llm_gateway.stream.assert_called_once()
    mock_critique_generator.generate.assert_awaited_once_with(
        "산업안전보건법 적용 대상", "답변입니다.", expected_chunks, "default"
    )
    assert call_order == [
        ("progress", {"iteration": 0, "phase": "critiquing"}),
        ("generate", "산업안전보건법 적용 대상"),
    ]
    assert json.loads(results[-1][len("__CONFIDENCE:") :]) == {"confidence": 0.89, "missing": []}
