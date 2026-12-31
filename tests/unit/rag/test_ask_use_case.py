import asyncio
import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest

from ai_service.core.config import Settings
from ai_service.knowledge.schemas import (
    SimilaritySearchResult,
    VectorDocumentMetadata,
)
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
from ai_service.rag.infrastructure.cache.redis_semantic_cache_adapter import (
    SemanticCacheHit,
)
from ai_service.rag.repository import ConversationSessionRepository
from ai_service.rag.schemas import ConversationSession, Critique


def _make_prompt_template(name: str = "rag-qa-system") -> PromptTemplate:
    return PromptTemplate.create(
        name,
        "Context: {{context}}\nDate: {{currentDate}}",
        ["context", "currentDate"],
    )


@pytest.fixture
def mock_llm_gateway() -> MagicMock:
    mock = MagicMock(spec=LlmGatewayService)

    async def fake_stream(_command) -> AsyncIterator[str]:
        for token in ["테스트", " ", "답변입니다."]:
            yield token

    mock.stream.side_effect = fake_stream
    return mock


@pytest.fixture
def mock_hybrid_search() -> AsyncMock:
    mock = AsyncMock(spec=HybridSearchUseCase)
    mock.execute.return_value = HybridSearchResult(chunks=[], query_embedding=[0.1, 0.2])
    return mock


@pytest.fixture
def mock_get_active_prompt() -> AsyncMock:
    mock = AsyncMock(spec=PromptService)
    mock.execute.return_value = _make_prompt_template()
    return mock


@pytest.fixture
def mock_llm_cache() -> AsyncMock:
    mock = AsyncMock()
    mock.get.return_value = None
    mock.set_with_ttl.return_value = None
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
    mock.persist.return_value = None
    mock.update.return_value = None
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


@pytest.fixture
def rag_validator() -> RagContentValidator:
    return RagContentValidator()


@pytest.fixture
def secret_pii_scanner() -> SecretPiiScanner:
    return SecretPiiScanner()


@pytest.mark.asyncio
async def test_ask_use_case_sources_include_snippet_and_mask_pii(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
):
    chunk1_text = "이것은 일반적인 문서 본문입니다."
    chunk2_text = "사용자 연락처는 010-1234-5678 이며 개인정보입니다."
    chunk3_text = "A" * 500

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

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    command = AskCommand(question="출처 확인 질문")
    results = [chunk async for chunk in use_case.execute(command)]

    assert len(results) > 0
    assert results[0].startswith("__SOURCES:")

    sources = json.loads(results[0][len("__SOURCES:") :])
    assert len(sources) == 3

    assert sources[0]["fileName"] == "guide.pdf"
    assert sources[0]["chunkIndex"] == 0
    assert sources[0]["documentId"] == "doc-1"
    assert sources[0]["snippet"] == chunk1_text

    assert sources[1]["fileName"] == "privacy.pdf"
    assert "010-1234-5678" not in sources[1]["snippet"]
    assert "[REDACTED_KR_PHONE]" in sources[1]["snippet"]

    assert sources[2]["fileName"] == "long_doc.pdf"
    assert len(sources[2]["snippet"]) == 303
    assert sources[2]["snippet"] == "A" * 300 + "..."


@pytest.mark.asyncio
async def test_ask_use_case_yields_confidence_metadata_when_chunks_exist(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
):
    chunks = [
        SimilaritySearchResult(
            text="문서 본문 1",
            score=0.72,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="guide.pdf",
                chunk_index=0,
            ),
        ),
        SimilaritySearchResult(
            text="문서 본문 2",
            score=0.88,
            metadata=VectorDocumentMetadata(
                document_id="doc-2",
                file_name="privacy.pdf",
                chunk_index=1,
            ),
        ),
    ]

    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks,
        query_embedding=[0.1, 0.2],
    )

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.85
    )

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(question="신뢰도 테스트 질문")
    results = [chunk async for chunk in use_case.execute(command)]

    # 1. __SOURCES가 가장 먼저 방출되고, 조기 __CONFIDENCE는 방출되지 않음
    assert results[0].startswith("__SOURCES:")
    assert not results[1].startswith("__CONFIDENCE:")

    # 2. 토큰 스트리밍 후 마지막에 비평 기반 __CONFIDENCE 방출
    assert results[-1].startswith("__CONFIDENCE:")
    confidence_meta = json.loads(results[-1][len("__CONFIDENCE:") :])
    # 검색 점수 0.88이 아니라 실제 비평 신뢰도 0.85가 반영됨
    assert confidence_meta["confidence"] == 0.85
    assert confidence_meta["missing"] == []

    # 3. critique_generator.generate가 호출되었는지 검증
    mock_critique_generator.generate.assert_awaited_once_with(
        "신뢰도 테스트 질문", "테스트 답변입니다.", chunks, "default"
    )


@pytest.mark.asyncio
async def test_ask_use_case_yields_low_confidence_and_missing_when_critique_detects_hallucination(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
):
    chunks = [
        SimilaritySearchResult(
            text="정확한 사실 정보가 담긴 문서 청크",
            score=0.88,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="fact.pdf",
                chunk_index=0,
            ),
        ),
    ]

    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks,
        query_embedding=[0.1, 0.2],
    )

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    # LLM이 환각 답변을 생성하여 비평 점수가 낮고 결여 항목이 발견된 상황 모킹
    mock_critique_generator.generate.return_value = Critique.of(
        answered=False,
        missing=["핵심 수치 정보 불일치"],
        next_query="구체적 수치 재검색",
        confidence=0.35,
    )

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(question="환각 유발 질문")
    results = [chunk async for chunk in use_case.execute(command)]

    assert results[0].startswith("__SOURCES:")
    assert results[-1].startswith("__CONFIDENCE:")

    confidence_meta = json.loads(results[-1][len("__CONFIDENCE:") :])
    # 검색 점수 0.88이 아닌 비평 결과(0.35 및 missing 항목)가 반영됨
    assert confidence_meta["confidence"] == 0.35
    assert confidence_meta["missing"] == ["핵심 수치 정보 불일치"]


@pytest.mark.asyncio
async def test_ask_use_case_critique_fallback_on_exception(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
):
    chunks = [
        SimilaritySearchResult(
            text="문서 본문",
            score=0.9,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="guide.pdf",
                chunk_index=0,
            ),
        ),
    ]

    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks,
        query_embedding=[0.1, 0.2],
    )

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.side_effect = RuntimeError("LLM Gateway timeout")

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(question="예외 테스트 질문")
    results = [chunk async for chunk in use_case.execute(command)]

    # 비평 실패 시 안전 폴백(confidence=0.0, missing=[]) 방출
    assert results[-1].startswith("__CONFIDENCE:")
    confidence_meta = json.loads(results[-1][len("__CONFIDENCE:") :])
    assert confidence_meta["confidence"] == 0.0
    assert confidence_meta["missing"] == []


@pytest.mark.asyncio
async def test_ask_use_case_fallback_when_critique_generator_is_none(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
):
    chunks = [
        SimilaritySearchResult(
            text="문서 본문",
            score=0.95,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="guide.pdf",
                chunk_index=0,
            ),
        ),
    ]

    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks,
        query_embedding=[0.1, 0.2],
    )

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=None,
    )

    command = AskCommand(question="생성기 미주입 질문")
    results = [chunk async for chunk in use_case.execute(command)]

    assert results[-1].startswith("__CONFIDENCE:")
    confidence_meta = json.loads(results[-1][len("__CONFIDENCE:") :])
    assert confidence_meta["confidence"] == 0.0
    assert confidence_meta["missing"] == []


@pytest.mark.asyncio
async def test_ask_use_case_skips_critique_when_no_chunks(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
):
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[],
        query_embedding=[0.1, 0.2],
    )

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(question="청크 없음 질문")
    results = [chunk async for chunk in use_case.execute(command)]

    # 청크가 없으므로 비평 호출 건너뜀
    mock_critique_generator.generate.assert_not_called()

    assert results[0].startswith("__CONFIDENCE:")
    confidence_meta = json.loads(results[0][len("__CONFIDENCE:") :])
    assert confidence_meta["confidence"] == 0.0
    assert confidence_meta["missing"] == []


@pytest.mark.asyncio
async def test_ask_use_case_yields_zero_confidence_and_missing_when_no_chunks(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
):
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[],
        query_embedding=[0.1, 0.2],
    )

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    command = AskCommand(question="문서 없는 질문")
    results = [chunk async for chunk in use_case.execute(command)]

    assert len(results) >= 1
    # 첫 번째 chunk가 __CONFIDENCE 여야 함 (__SOURCES는 청크가 없으므로 방출되지 않음)
    assert results[0].startswith("__CONFIDENCE:")

    confidence_meta = json.loads(results[0][len("__CONFIDENCE:") :])
    assert confidence_meta["confidence"] == 0.0
    assert confidence_meta["missing"] == []


@pytest.mark.asyncio
async def test_ask_use_case_yields_confidence_metadata_on_llm_cache_hit_when_chunks_exist(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
):
    chunks = [
        SimilaritySearchResult(
            text="캐시 테스트 문서 본문",
            score=0.9,
            metadata=VectorDocumentMetadata(
                document_id="doc-cache-1",
                file_name="cache_guide.pdf",
                chunk_index=0,
            ),
        ),
    ]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks,
        query_embedding=[0.1, 0.2],
    )

    mock_llm_cache.get.return_value = "캐시된 LLM 답변입니다."

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.95
    )

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(question="캐시 적중 질문")
    results = [chunk async for chunk in use_case.execute(command)]

    assert len(results) == 3
    assert results[0].startswith("__SOURCES:")
    assert results[1] == "캐시된 LLM 답변입니다."
    assert results[2].startswith("__CONFIDENCE:")

    confidence_meta = json.loads(results[2][len("__CONFIDENCE:") :])
    assert confidence_meta["confidence"] == 0.95
    assert confidence_meta["missing"] == []

    mock_critique_generator.generate.assert_awaited_once_with(
        "캐시 적중 질문", "캐시된 LLM 답변입니다.", chunks, "default"
    )
    mock_llm_gateway.stream.assert_not_called()


@pytest.mark.asyncio
async def test_ask_use_case_yields_confidence_metadata_on_semantic_cache_hit_when_chunks_exist(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
):
    chunks = [
        SimilaritySearchResult(
            text="시맨틱 캐시 테스트 문서 본문",
            score=0.88,
            metadata=VectorDocumentMetadata(
                document_id="doc-sem-1",
                file_name="sem_guide.pdf",
                chunk_index=0,
            ),
        ),
    ]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks,
        query_embedding=[0.1, 0.2],
    )

    mock_llm_cache.get.return_value = None

    settings.semantic_cache_enabled = True
    mock_semantic_cache.find_similar.return_value = SemanticCacheHit(
        answer="시맨틱 캐시된 답변입니다.",
        score=0.92,
    )

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.return_value = Critique.of(
        answered=False, missing=["결여 항목 A"], next_query="", confidence=0.35
    )

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(question="시맨틱 캐시 적중 질문")
    results = [chunk async for chunk in use_case.execute(command)]

    assert len(results) == 3
    assert results[0].startswith("__SOURCES:")
    assert results[1] == "시맨틱 캐시된 답변입니다."
    assert results[2].startswith("__CONFIDENCE:")

    confidence_meta = json.loads(results[2][len("__CONFIDENCE:") :])
    assert confidence_meta["confidence"] == 0.35
    assert confidence_meta["missing"] == ["결여 항목 A"]

    mock_critique_generator.generate.assert_awaited_once_with(
        "시맨틱 캐시 적중 질문", "시맨틱 캐시된 답변입니다.", chunks, "default"
    )
    mock_llm_gateway.stream.assert_not_called()


@pytest.mark.asyncio
async def test_ask_use_case_llm_cache_hit_skips_duplicate_confidence_when_no_chunks(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
):
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[],
        query_embedding=[0.1, 0.2],
    )
    mock_llm_cache.get.return_value = "문서 없이 캐시된 답변"

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(question="청크 없는 캐시 질문")
    results = [chunk async for chunk in use_case.execute(command)]

    assert len(results) == 2
    assert results[0].startswith("__CONFIDENCE:")
    assert results[1] == "문서 없이 캐시된 답변"
    mock_critique_generator.generate.assert_not_called()


def _make_chunk(
    document_id: str = "doc-1",
    chunk_index: int = 0,
    text: str = "환불 정책 본문",
    parent_text: str | None = None,
) -> SimilaritySearchResult:
    return SimilaritySearchResult(
        text=text,
        score=0.9,
        metadata=VectorDocumentMetadata(
            document_id=document_id,
            file_name="policy.pdf",
            chunk_index=chunk_index,
            parent_text=parent_text,
        ),
    )


def test_build_cache_key_backward_compatible_and_deterministic() -> None:
    chunk_a = _make_chunk(document_id="doc-1", chunk_index=0, text="본문 A")
    chunk_b = _make_chunk(document_id="doc-2", chunk_index=1, text="본문 B")

    key_two_args = AskUseCase._build_cache_key("환불 정책 알려줘", [chunk_a, chunk_b])
    key_reversed = AskUseCase._build_cache_key("환불 정책 알려줘", [chunk_b, chunk_a])

    assert key_two_args.startswith("llm:cache:")
    assert key_two_args == key_reversed


def test_build_cache_key_isolates_tenant_user_prompt_rewrite_history_and_chunk_content() -> None:
    base_chunk = _make_chunk(document_id="doc-1", chunk_index=0, text="환불 기한은 7일입니다.")
    base_key = AskUseCase._build_cache_key(
        "환불 정책 알려줘",
        [base_chunk],
        tenant="default",
        user_id="user-a",
        search_question="환불 정책 알려줘",
        conversation_history=[{"role": "user", "content": "이전 질문"}],
        prompt_fingerprint="fp-v1",
    )

    # 동일 조건 -> 동일 키
    same_key = AskUseCase._build_cache_key(
        "환불 정책 알려줘",
        [base_chunk],
        tenant="default",
        user_id="user-a",
        search_question="환불 정책 알려줘",
        conversation_history=[{"role": "user", "content": "이전 질문"}],
        prompt_fingerprint="fp-v1",
    )
    assert same_key == base_key

    # 테넌트 변경
    diff_tenant = AskUseCase._build_cache_key(
        "환불 정책 알려줘",
        [base_chunk],
        tenant="tenant-b",
        user_id="user-a",
        search_question="환불 정책 알려줘",
        conversation_history=[{"role": "user", "content": "이전 질문"}],
        prompt_fingerprint="fp-v1",
    )
    assert diff_tenant != base_key

    # 사용자 변경
    diff_user = AskUseCase._build_cache_key(
        "환불 정책 알려줘",
        [base_chunk],
        tenant="default",
        user_id="user-b",
        search_question="환불 정책 알려줘",
        conversation_history=[{"role": "user", "content": "이전 질문"}],
        prompt_fingerprint="fp-v1",
    )
    assert diff_user != base_key

    # 프롬프트 지문 변경
    diff_prompt = AskUseCase._build_cache_key(
        "환불 정책 알려줘",
        [base_chunk],
        tenant="default",
        user_id="user-a",
        search_question="환불 정책 알려줘",
        conversation_history=[{"role": "user", "content": "이전 질문"}],
        prompt_fingerprint="fp-v2",
    )
    assert diff_prompt != base_key

    # 재작성 검색어 변경
    diff_rewrite = AskUseCase._build_cache_key(
        "환불 정책 알려줘",
        [base_chunk],
        tenant="default",
        user_id="user-a",
        search_question="유료 상품 환불 기한",
        conversation_history=[{"role": "user", "content": "이전 질문"}],
        prompt_fingerprint="fp-v1",
    )
    assert diff_rewrite != base_key

    # 대화 이력 변경
    diff_history = AskUseCase._build_cache_key(
        "환불 정책 알려줘",
        [base_chunk],
        tenant="default",
        user_id="user-a",
        search_question="환불 정책 알려줘",
        conversation_history=[{"role": "user", "content": "다른 대화 맥락"}],
        prompt_fingerprint="fp-v1",
    )
    assert diff_history != base_key

    # 동일 document_id, 동일 chunk_index에서 청크 본문 변경
    updated_text_chunk = _make_chunk(
        document_id="doc-1", chunk_index=0, text="환불 기한은 14일입니다."
    )
    diff_chunk_text = AskUseCase._build_cache_key(
        "환불 정책 알려줘",
        [updated_text_chunk],
        tenant="default",
        user_id="user-a",
        search_question="환불 정책 알려줘",
        conversation_history=[{"role": "user", "content": "이전 질문"}],
        prompt_fingerprint="fp-v1",
    )
    assert diff_chunk_text != base_key

    # parent_text 변경
    parent_chunk_v1 = _make_chunk(
        document_id="doc-1", chunk_index=0, text="짧은 청크", parent_text="부모 본문 v1"
    )
    parent_chunk_v2 = _make_chunk(
        document_id="doc-1", chunk_index=0, text="짧은 청크", parent_text="부모 본문 v2"
    )
    key_parent_v1 = AskUseCase._build_cache_key("질문", [parent_chunk_v1])
    key_parent_v2 = AskUseCase._build_cache_key("질문", [parent_chunk_v2])
    assert key_parent_v1 != key_parent_v2


def _make_in_memory_llm_cache() -> tuple[AsyncMock, dict[str, str]]:
    store: dict[str, str] = {}
    mock = AsyncMock()
    mock.get.side_effect = lambda key: store.get(key)

    async def _set(key: str, value: str, _ttl: int) -> None:
        store[key] = value

    mock.set_with_ttl.side_effect = _set
    return mock, store


@pytest.mark.asyncio
async def test_ask_use_case_isolates_cache_between_users_and_prompts_and_reuses_prompt(
    mock_hybrid_search: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk()]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    prompt_user_a_v1 = PromptTemplate.create(
        "rag-qa-system",
        "Answer in English (3 lines). {{context}} {{currentDate}}",
        ["context", "currentDate"],
        version=1,
        user_id="user-a",
    )
    prompt_user_a_v2 = PromptTemplate.create(
        "rag-qa-system",
        "한국어로 핵심만 요약해줘. {{context}} {{currentDate}}",
        ["context", "currentDate"],
        version=2,
        user_id="user-a",
    )
    prompt_global = PromptTemplate.create(
        "rag-qa-system",
        "기본 전역 프롬프트 {{context}} {{currentDate}}",
        ["context", "currentDate"],
        version=1,
        user_id=None,
    )

    active_prompts: dict[str | None, PromptTemplate] = {
        "user-a": prompt_user_a_v1,
        "user-b": prompt_global,
    }
    mock_prompt_service = AsyncMock(spec=PromptService)
    mock_prompt_service.execute.side_effect = lambda _name, uid=None: active_prompts[uid]

    call_count = 0
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    def fake_stream(_command) -> AsyncIterator[str]:
        nonlocal call_count
        call_count += 1
        current = call_count

        async def _gen() -> AsyncIterator[str]:
            yield f"응답-{current}"

        return _gen()

    mock_llm_gateway.stream.side_effect = fake_stream
    llm_cache, cache_store = _make_in_memory_llm_cache()

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_prompt_service,
        llm_cache=llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    # 1. 사용자 A 첫 질의 -> 캐시 미스, 프롬프트는 1회만 조회되어야 함
    res_a1 = [
        c async for c in use_case.execute(AskCommand(question="환불 정책 알려줘", user_id="user-a"))
    ]
    assert "응답-1" in res_a1
    assert mock_prompt_service.execute.await_count == 1
    assert call_count == 1

    # 2. 사용자 A 동일 조건 재질의 -> 캐시 적중
    res_a2 = [
        c async for c in use_case.execute(AskCommand(question="환불 정책 알려줘", user_id="user-a"))
    ]
    assert "응답-1" in res_a2
    assert call_count == 1
    assert mock_prompt_service.execute.await_count == 2

    # 3. 사용자 B 동일 질문 -> 캐시 미스 (사용자 A 캐시 오염 방지)
    res_b = [
        c async for c in use_case.execute(AskCommand(question="환불 정책 알려줘", user_id="user-b"))
    ]
    assert "응답-2" in res_b
    assert "응답-1" not in res_b
    assert call_count == 2

    # 4. 사용자 A가 프롬프트 v2로 전환 -> 캐시 미스
    active_prompts["user-a"] = prompt_user_a_v2
    res_a_v2 = [
        c async for c in use_case.execute(AskCommand(question="환불 정책 알려줘", user_id="user-a"))
    ]
    assert "응답-3" in res_a_v2
    assert call_count == 3
    assert len(cache_store) == 3


@pytest.mark.asyncio
async def test_ask_use_case_isolates_cache_for_different_conversation_context_and_rewrites(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-policy", chunk_index=0, text="공통 문서")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    mock_query_rewriter = AsyncMock(spec=ConversationalQueryRewriter)
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.side_effect = ["환불 조건 상세", "배송비 면제 조건 상세"]

    call_count = 0
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    def fake_stream(_command) -> AsyncIterator[str]:
        nonlocal call_count
        call_count += 1
        current = call_count

        async def _gen() -> AsyncIterator[str]:
            yield f"맥락-응답-{current}"

        return _gen()

    mock_llm_gateway.stream.side_effect = fake_stream
    llm_cache, _ = _make_in_memory_llm_cache()

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    res_1 = [
        c
        async for c in use_case.execute(
            AskCommand(
                question="그 조건은?",
                user_id="user-a",
                conversation_history=[{"role": "user", "content": "환불 정책 알려줘"}],
            )
        )
    ]
    res_2 = [
        c
        async for c in use_case.execute(
            AskCommand(
                question="그 조건은?",
                user_id="user-a",
                conversation_history=[{"role": "user", "content": "배송비 정책 알려줘"}],
            )
        )
    ]

    assert "맥락-응답-1" in res_1
    assert "맥락-응답-2" in res_2
    assert call_count == 2


@pytest.mark.asyncio
async def test_ask_use_case_misses_cache_when_reindexed_chunk_content_changes(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunk_v1 = _make_chunk(document_id="doc-1", chunk_index=0, text="구버전 정책: 7일 이내")
    chunk_v2 = _make_chunk(document_id="doc-1", chunk_index=0, text="신버전 정책: 14일 이내")
    mock_hybrid_search.execute.side_effect = [
        HybridSearchResult(chunks=[chunk_v1], query_embedding=[0.1, 0.2]),
        HybridSearchResult(chunks=[chunk_v2], query_embedding=[0.1, 0.2]),
    ]

    call_count = 0
    mock_llm_gateway = MagicMock(spec=LlmGatewayService)

    def fake_stream(_command) -> AsyncIterator[str]:
        nonlocal call_count
        call_count += 1
        current = call_count

        async def _gen() -> AsyncIterator[str]:
            yield f"버전-응답-{current}"

        return _gen()

    mock_llm_gateway.stream.side_effect = fake_stream
    llm_cache, _ = _make_in_memory_llm_cache()

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    res_1 = [c async for c in use_case.execute(AskCommand(question="환불 기한", user_id="user-a"))]
    res_2 = [c async for c in use_case.execute(AskCommand(question="환불 기한", user_id="user-a"))]

    assert "버전-응답-1" in res_1
    assert "버전-응답-2" in res_2
    assert call_count == 2


@pytest.mark.asyncio
async def test_build_rag_messages_fetches_prompt_when_template_not_passed(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    messages = await use_case._build_rag_messages("질문", [_make_chunk()], "user-x", None)

    assert len(messages) == 2
    mock_get_active_prompt.execute.assert_awaited_once_with("rag-qa-system", "user-x")


@pytest.mark.asyncio
async def test_ask_use_case_emits_critiquing_progress_before_critique_generate(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    call_order: list[tuple[str, object]] = []

    async def on_progress(payload: dict[str, object]) -> None:
        call_order.append(("progress", payload))

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)

    async def fake_generate(question: str, answer: str, used_chunks: list, tenant: str) -> Critique:
        call_order.append(("generate", question))
        return Critique.of(answered=True, missing=[], next_query="", confidence=0.9)

    mock_critique_generator.generate.side_effect = fake_generate

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(question="진행 이벤트 테스트 질문", on_progress=on_progress)
    results = [chunk async for chunk in use_case.execute(command)]

    assert call_order == [
        ("progress", {"iteration": 0, "phase": "critiquing"}),
        ("generate", "진행 이벤트 테스트 질문"),
    ]
    assert results[-1].startswith("__CONFIDENCE:")
    meta = json.loads(results[-1][len("__CONFIDENCE:") :])
    assert meta == {"confidence": 0.9, "missing": []}


@pytest.mark.asyncio
async def test_ask_use_case_skips_critiquing_progress_when_no_chunks(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[], query_embedding=[0.1, 0.2]
    )

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    progress_events: list[dict[str, object]] = []

    async def on_progress(payload: dict[str, object]) -> None:
        progress_events.append(payload)

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(question="청크 없음 질문", on_progress=on_progress)
    results = [chunk async for chunk in use_case.execute(command)]

    assert progress_events == []
    mock_critique_generator.generate.assert_not_called()
    assert results[0].startswith("__CONFIDENCE:")
    assert json.loads(results[0][len("__CONFIDENCE:") :]) == {"confidence": 0.0, "missing": []}


@pytest.mark.asyncio
async def test_ask_use_case_skips_critiquing_progress_when_critique_generator_is_none(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    progress_events: list[dict[str, object]] = []

    async def on_progress(payload: dict[str, object]) -> None:
        progress_events.append(payload)

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=None,
    )

    command = AskCommand(question="비평기 미주입 질문", on_progress=on_progress)
    results = [chunk async for chunk in use_case.execute(command)]

    assert progress_events == []
    assert results[-1].startswith("__CONFIDENCE:")
    assert json.loads(results[-1][len("__CONFIDENCE:") :]) == {"confidence": 0.0, "missing": []}


@pytest.mark.asyncio
async def test_ask_use_case_supports_sync_on_progress_callback(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    progress_events: list[dict[str, object]] = []

    def sync_on_progress(payload: dict[str, object]) -> None:
        progress_events.append(payload)

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.88
    )

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    command = AskCommand(question="동기 콜백 질문", on_progress=sync_on_progress)
    results = [chunk async for chunk in use_case.execute(command)]

    assert progress_events == [{"iteration": 0, "phase": "critiquing"}]
    assert results[-1].startswith("__CONFIDENCE:")
    assert json.loads(results[-1][len("__CONFIDENCE:") :]) == {"confidence": 0.88, "missing": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async_callback", [False, True])
async def test_ask_use_case_isolates_on_progress_exception_and_completes_critique(
    is_async_callback: bool,
    caplog: pytest.LogCaptureFixture,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    def failing_sync_callback(_payload: dict[str, object]) -> None:
        raise RuntimeError("sync progress error")

    async def failing_async_callback(_payload: dict[str, object]) -> None:
        raise RuntimeError("async progress error")

    callback = failing_async_callback if is_async_callback else failing_sync_callback

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.91
    )

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    with caplog.at_level("WARNING"):
        command = AskCommand(question="콜백 예외 질문", on_progress=callback)
        results = [chunk async for chunk in use_case.execute(command)]

    mock_critique_generator.generate.assert_awaited_once()
    assert results[-1].startswith("__CONFIDENCE:")
    assert json.loads(results[-1][len("__CONFIDENCE:") :]) == {"confidence": 0.91, "missing": []}
    assert any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
async def test_ask_use_case_emits_full_deduped_masked_truncated_eval_contexts(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    parent_body = ("환불 정책 원문 본문 " * 30) + "문의처 010-1234-5678 이후 추가 설명"
    assert len(parent_body) > 300
    long_parent = "A" * 2000

    chunks = [
        SimilaritySearchResult(
            text="짧은 자식 청크 1",
            score=0.95,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="policy.pdf",
                chunk_index=0,
                parent_chunk_id="parent-1",
                parent_text=parent_body,
            ),
        ),
        SimilaritySearchResult(
            text="짧은 자식 청크 2 (동일 부모)",
            score=0.90,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="policy.pdf",
                chunk_index=1,
                parent_chunk_id="parent-1",
                parent_text=parent_body,
            ),
        ),
        SimilaritySearchResult(
            text="긴 청크 자식",
            score=0.85,
            metadata=VectorDocumentMetadata(
                document_id="doc-2",
                file_name="long.pdf",
                chunk_index=0,
                parent_chunk_id="parent-2",
                parent_text=long_parent,
            ),
        ),
    ]
    # 최대 12개 청크 제한 검증을 위해 고유 부모 12개 추가 (총 고유 14개)
    for idx in range(12):
        chunks.append(
            SimilaritySearchResult(
                text=f"추가 청크 {idx}",
                score=0.5 - idx * 0.01,
                metadata=VectorDocumentMetadata(
                    document_id=f"doc-extra-{idx}",
                    file_name=f"extra-{idx}.pdf",
                    chunk_index=0,
                ),
            )
        )

    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    emitted: list[list[str]] = []

    async def on_contexts(contexts: list[str]) -> None:
        emitted.append(contexts)

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    command = AskCommand(question="환불 정책은?", on_contexts=on_contexts)
    stream_items = [item async for item in use_case.execute(command)]

    # 스트림 순서 불변: __SOURCES -> 토큰들 -> __CONFIDENCE
    assert stream_items[0].startswith("__SOURCES:")
    assert stream_items[-1].startswith("__CONFIDENCE:")
    assert "".join(stream_items[1:-1]) == "테스트 답변입니다."

    assert len(emitted) == 1
    contexts = emitted[0]
    assert len(contexts) == 12
    assert len(contexts[0]) > 300
    assert "010-1234-5678" not in contexts[0]
    assert "[REDACTED_KR_PHONE]" in contexts[0]
    assert "이후 추가 설명" in contexts[0]
    # 중복된 parent-1은 1건만 포함되고, 두 번째 요소는 long_parent(1600자 상한 절단)
    assert len(contexts[1]) == 1600
    assert contexts[1].endswith("...")


@pytest.mark.asyncio
async def test_ask_use_case_emits_empty_contexts_when_no_chunks(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[], query_embedding=[0.1, 0.2]
    )
    emitted: list[list[str]] = []

    def on_contexts(contexts: list[str]) -> None:
        emitted.append(contexts)

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    cmd = AskCommand(question="없는 내용", on_contexts=on_contexts)
    _ = [item async for item in use_case.execute(cmd)]

    assert emitted == [[]]


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_level", ["l1", "l2"])
async def test_ask_use_case_emits_contexts_before_cache_hit_early_return(
    cache_level: str,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    parent_text = "캐시 히트 경로에서도 전달되어야 하는 전체 부모 본문입니다." * 15
    chunks = [
        _make_chunk(
            document_id="doc-cache",
            chunk_index=0,
            text="짧은 스니펫",
            parent_text=parent_text,
        )
    ]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    if cache_level == "l1":
        mock_llm_cache.get.return_value = "L1 캐시 응답"
        cfg = Settings(semantic_cache_enabled=False)
    else:
        mock_llm_cache.get.return_value = None
        mock_semantic_cache.find_similar.return_value = SemanticCacheHit(
            answer="L2 캐시 응답", score=0.95
        )
        cfg = Settings(semantic_cache_enabled=True, semantic_cache_threshold=0.85)

    emitted: list[list[str]] = []

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    items = [
        item
        async for item in use_case.execute(
            AskCommand(question="캐시 질문", on_contexts=lambda ctx: emitted.append(ctx))
        )
    ]

    assert any("캐시 응답" in item for item in items)
    assert emitted == [[parent_text]]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async_callback", [False, True])
async def test_ask_use_case_isolates_on_contexts_exception(
    is_async_callback: bool,
    caplog: pytest.LogCaptureFixture,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    def failing_sync(_contexts: list[str]) -> None:
        raise RuntimeError("sync contexts error")

    async def failing_async(_contexts: list[str]) -> None:
        raise RuntimeError("async contexts error")

    callback = failing_async if is_async_callback else failing_sync

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    with caplog.at_level("WARNING"):
        cmd = AskCommand(question="예외 테스트", on_contexts=callback)
        results = [item async for item in use_case.execute(cmd)]

    assert "".join(results[1:-1]) == "테스트 답변입니다."
    assert any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async_callback", [False, True])
async def test_ask_use_case_cancels_immediately_on_entry(
    is_async_callback: bool,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)

    async def async_cancelled() -> bool:
        return True

    callback = async_cancelled if is_async_callback else (lambda: True)

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    cmd = AskCommand(
        question="즉시 취소 질문",
        session_id="sess-1",
        is_cancelled=callback,
    )
    results = [item async for item in use_case.execute(cmd)]

    assert results == []
    mock_session_repo.find_by_id.assert_not_called()
    mock_query_rewriter.rewrite.assert_not_called()
    mock_hybrid_search.execute.assert_not_called()
    mock_llm_gateway.stream.assert_not_called()
    mock_critique_generator.generate.assert_not_called()


@pytest.mark.asyncio
async def test_ask_use_case_cancels_after_query_rewrite_before_hybrid_search(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    cancelled = False

    async def fake_rewrite(
        _question: str, _history: list[dict[str, str]], **_kwargs: object
    ) -> str:
        nonlocal cancelled
        cancelled = True
        return "재작성된 질문"

    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.side_effect = fake_rewrite
    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    cmd = AskCommand(
        question="그건 얼마야?",
        conversation_history=[{"role": "user", "content": "환불 정책"}],
        is_cancelled=lambda: cancelled,
    )
    results = [item async for item in use_case.execute(cmd)]

    assert results == []
    mock_query_rewriter.rewrite.assert_awaited_once()
    mock_hybrid_search.execute.assert_not_called()
    mock_llm_gateway.stream.assert_not_called()
    mock_critique_generator.generate.assert_not_called()


@pytest.mark.asyncio
async def test_ask_use_case_cancels_after_hybrid_search_before_llm_stream(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    cancelled = False
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]

    async def fake_search(_cmd) -> HybridSearchResult:
        nonlocal cancelled
        cancelled = True
        return HybridSearchResult(chunks=chunks, query_embedding=[0.1, 0.2])

    mock_hybrid_search.execute.side_effect = fake_search
    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    cmd = AskCommand(question="검색 직후 취소", is_cancelled=lambda: cancelled)
    results = [item async for item in use_case.execute(cmd)]

    assert results == []
    mock_hybrid_search.execute.assert_awaited_once()
    mock_get_active_prompt.execute.assert_not_called()
    mock_llm_cache.get.assert_not_called()
    mock_llm_gateway.stream.assert_not_called()
    mock_llm_cache.set_with_ttl.assert_not_called()
    mock_semantic_cache.store.assert_not_called()
    mock_critique_generator.generate.assert_not_called()


@pytest.mark.asyncio
async def test_ask_use_case_cancels_mid_raw_stream_without_newline_closes_stream_and_skips_cache(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    cancelled = False
    raw_stream_closed = False
    pulled_tokens: list[str] = []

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
    # 개행 없는 토큰들 -> filter_token_stream 버퍼에 묶여 있는 구간
    mock_llm_gateway.stream.side_effect = lambda _cmd: TrackingRawStream(
        ["첫번째 ", "두번째 ", "세번째"]
    )

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    cfg = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    cmd = AskCommand(question="개행 없는 스트림 취소", is_cancelled=lambda: cancelled)
    results = [item async for item in use_case.execute(cmd)]

    assert raw_stream_closed is True
    assert pulled_tokens == ["첫번째 ", "두번째 "]
    assert not any(r.startswith("__CONFIDENCE:") for r in results)
    mock_llm_cache.set_with_ttl.assert_not_called()
    mock_semantic_cache.store.assert_not_called()
    mock_critique_generator.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_level", ["l1", "l2"])
async def test_ask_use_case_cancels_after_cache_hit_before_critique(
    cache_level: str,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    if cache_level == "l1":
        mock_llm_cache.get.return_value = "L1 캐시 답변"
        cfg = Settings(semantic_cache_enabled=False)
    else:
        mock_llm_cache.get.return_value = None
        mock_semantic_cache.find_similar.return_value = SemanticCacheHit(
            answer="L2 캐시 답변", score=0.95
        )
        cfg = Settings(semantic_cache_enabled=True, semantic_cache_threshold=0.85)

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    cancelled = False

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    results: list[str] = []
    cmd = AskCommand(question="캐시 히트 후 취소", is_cancelled=lambda: cancelled)
    async for item in use_case.execute(cmd):
        results.append(item)
        if not item.startswith("__"):
            cancelled = True

    assert any("캐시 답변" in r for r in results)
    assert not any(r.startswith("__CONFIDENCE:") for r in results)
    mock_critique_generator.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async_callback", [False, True])
async def test_ask_use_case_isolates_is_cancelled_callback_exception(
    is_async_callback: bool,
    caplog: pytest.LogCaptureFixture,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    def failing_sync() -> bool:
        raise RuntimeError("redis connection reset")

    async def failing_async() -> bool:
        raise RuntimeError("redis connection reset")

    callback = failing_async if is_async_callback else failing_sync

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    with caplog.at_level("WARNING"):
        cmd = AskCommand(question="취소 콜백 예외 테스트", is_cancelled=callback)
        results = [item async for item in use_case.execute(cmd)]

    assert "".join(results[1:-1]) == "테스트 답변입니다."
    assert any(record.levelname == "WARNING" for record in caplog.records)
    mock_llm_cache.set_with_ttl.assert_awaited_once()


def test_build_semantic_cache_scope_deterministic_and_isolates_dimensions() -> None:
    chunk_a = _make_chunk(document_id="doc-1", chunk_index=0, text="환불 기한은 7일입니다.")
    chunk_b = _make_chunk(document_id="doc-2", chunk_index=1, text="배송비는 무료입니다.")

    scope_ab = AskUseCase._build_semantic_cache_scope(
        [chunk_a, chunk_b],
        tenant="default",
        user_id="user-a",
        prompt_fingerprint="fp-v1",
    )
    scope_ba = AskUseCase._build_semantic_cache_scope(
        [chunk_b, chunk_a],
        tenant="default",
        user_id="user-a",
        prompt_fingerprint="fp-v1",
    )

    assert scope_ab == scope_ba
    assert scope_ab.startswith("default_")
    assert len(scope_ab.removeprefix("default_")) == 24

    # 테넌트 변경
    diff_tenant = AskUseCase._build_semantic_cache_scope(
        [chunk_a, chunk_b],
        tenant="org-1",
        user_id="user-a",
        prompt_fingerprint="fp-v1",
    )
    assert diff_tenant.startswith("org-1_")
    assert diff_tenant != scope_ab

    # 사용자 변경
    diff_user = AskUseCase._build_semantic_cache_scope(
        [chunk_a, chunk_b],
        tenant="default",
        user_id="user-b",
        prompt_fingerprint="fp-v1",
    )
    assert diff_user != scope_ab

    # 익명 사용자(None)
    anon_user = AskUseCase._build_semantic_cache_scope(
        [chunk_a, chunk_b],
        tenant="default",
        user_id=None,
        prompt_fingerprint="fp-v1",
    )
    assert anon_user != scope_ab

    # 프롬프트 지문 변경
    diff_prompt = AskUseCase._build_semantic_cache_scope(
        [chunk_a, chunk_b],
        tenant="default",
        user_id="user-a",
        prompt_fingerprint="fp-v2",
    )
    assert diff_prompt != scope_ab

    # 청크 본문 변경 (동일 document_id·chunk_index 재색인)
    updated_chunk_a = _make_chunk(
        document_id="doc-1", chunk_index=0, text="환불 기한은 14일입니다."
    )
    diff_chunk_text = AskUseCase._build_semantic_cache_scope(
        [updated_chunk_a, chunk_b],
        tenant="default",
        user_id="user-a",
        prompt_fingerprint="fp-v1",
    )
    assert diff_chunk_text != scope_ab

    # parent_text 변경
    parent_chunk_a = _make_chunk(
        document_id="doc-1",
        chunk_index=0,
        text="환불 기한은 7일입니다.",
        parent_text="확장된 부모 문맥 본문",
    )
    diff_parent_text = AskUseCase._build_semantic_cache_scope(
        [parent_chunk_a, chunk_b],
        tenant="default",
        user_id="user-a",
        prompt_fingerprint="fp-v1",
    )
    assert diff_parent_text != scope_ab

    # 빈 청크 vs 청크 존재
    empty_scope = AskUseCase._build_semantic_cache_scope(
        [],
        tenant="default",
        user_id="user-a",
        prompt_fingerprint="fp-v1",
    )
    assert empty_scope != scope_ab


@pytest.mark.asyncio
async def test_ask_use_case_semantic_cache_isolates_user_prompt_tenant_and_chunks(
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunk_v1 = _make_chunk(document_id="doc-1", chunk_index=0, text="환불 기한 7일")
    chunk_v2 = _make_chunk(document_id="doc-1", chunk_index=0, text="환불 기한 14일")

    prompt_user_a_v1 = PromptTemplate.create(
        "rag-qa-system",
        "User A v1: {{context}} {{currentDate}}",
        ["context", "currentDate"],
        user_id="user-a",
    )
    prompt_user_a_v2 = PromptTemplate.create(
        "rag-qa-system",
        "User A v2: {{context}} {{currentDate}}",
        ["context", "currentDate"],
        version=2,
        user_id="user-a",
    )
    prompt_global = _make_prompt_template()

    # 스코프별 인메모리 시맨틱 캐시
    semantic_store: dict[str, str] = {}
    queried_scopes: list[str] = []
    stored_scopes: list[str] = []

    semantic_cache = AsyncMock()

    async def fake_find_similar(
        _embedding: list[float], _threshold: float, tenant_scope: str
    ) -> SemanticCacheHit | None:
        queried_scopes.append(tenant_scope)
        answer = semantic_store.get(tenant_scope)
        if answer is None:
            return None
        return SemanticCacheHit(answer=answer, score=0.96)

    async def fake_store(
        _embedding: list[float],
        _question: str,
        answer: str,
        _ttl: int,
        tenant_scope: str,
    ) -> None:
        stored_scopes.append(tenant_scope)
        semantic_store[tenant_scope] = answer

    semantic_cache.find_similar.side_effect = fake_find_similar
    semantic_cache.store.side_effect = fake_store

    llm_answers = iter(
        [
            "user-a v1 답변",
            "user-b 기본 프롬프트 답변",
            "user-a v2 답변",
            "user-a 재색인 답변",
            "user-a 다른 테넌트 답변",
            "user-a 빈 청크 답변",
        ]
    )
    llm_gateway = MagicMock(spec=LlmGatewayService)

    def _stream(_command) -> AsyncIterator[str]:
        ans = next(llm_answers)

        async def _gen() -> AsyncIterator[str]:
            yield ans

        return _gen()

    llm_gateway.stream.side_effect = _stream

    cfg = Settings(
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    async def _run(
        question: str,
        *,
        chunks: list[SimilaritySearchResult],
        prompt: PromptTemplate,
        user_id: str | None,
        tenant: str = "default",
    ) -> str:
        mock_hybrid_search.execute.return_value = HybridSearchResult(
            chunks=chunks, query_embedding=[0.1, 0.2]
        )
        mock_get_active_prompt.execute.return_value = prompt
        items = [
            item
            async for item in use_case.execute(
                AskCommand(question=question, user_id=user_id, tenant=tenant)
            )
        ]
        return "".join(i for i in items if not i.startswith("__"))

    # 1. 사용자 A (개인 프롬프트 v1) 첫 질문 -> 미스 & 저장
    ans1 = await _run("환불 알려줘", chunks=[chunk_v1], prompt=prompt_user_a_v1, user_id="user-a")
    assert ans1 == "user-a v1 답변"

    # 2. 동일 사용자 A · 동일 프롬프트 · 동일 청크 -> 유사 질문 적중
    ans1_hit = await _run(
        "환불 기간이 궁금해요", chunks=[chunk_v1], prompt=prompt_user_a_v1, user_id="user-a"
    )
    assert ans1_hit == "user-a v1 답변"
    assert queried_scopes[0] == stored_scopes[0] == queried_scopes[1]

    # 3. 사용자 B (전역 프롬프트) -> 스코프 달라 미스
    ans2 = await _run("환불 알려줘", chunks=[chunk_v1], prompt=prompt_global, user_id="user-b")
    assert ans2 == "user-b 기본 프롬프트 답변"
    assert queried_scopes[2] != queried_scopes[0]

    # 4. 사용자 A 프롬프트 v2 변경 -> 스코프 달라 미스
    ans3 = await _run("환불 알려줘", chunks=[chunk_v1], prompt=prompt_user_a_v2, user_id="user-a")
    assert ans3 == "user-a v2 답변"
    assert queried_scopes[3] != queried_scopes[0]

    # 5. 사용자 A 청크 본문 재색인 변경 -> 스코프 달라 미스
    ans4 = await _run("환불 알려줘", chunks=[chunk_v2], prompt=prompt_user_a_v1, user_id="user-a")
    assert ans4 == "user-a 재색인 답변"
    assert queried_scopes[4] != queried_scopes[0]

    # 6. 사용자 A 테넌트 변경 -> 스코프 달라 미스
    ans5 = await _run(
        "환불 알려줘",
        chunks=[chunk_v1],
        prompt=prompt_user_a_v1,
        user_id="user-a",
        tenant="org-2",
    )
    assert ans5 == "user-a 다른 테넌트 답변"
    assert queried_scopes[5].startswith("org-2_")
    assert queried_scopes[5] != queried_scopes[0]

    # 7. 사용자 A 빈 청크 -> 스코프 달라 미스
    ans6 = await _run("환불 알려줘", chunks=[], prompt=prompt_user_a_v1, user_id="user-a")
    assert ans6 == "user-a 빈 청크 답변"
    assert queried_scopes[6] != queried_scopes[0]

    # 저장된 스코프 6개가 모두 서로 달라야 함
    assert len(set(stored_scopes)) == 6


@pytest.mark.asyncio
async def test_ask_use_case_bypasses_semantic_cache_when_conversation_history_provided(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )
    mock_semantic_cache.find_similar.return_value = SemanticCacheHit(
        answer="반환되면 안 되는 시맨틱 캐시 답변", score=0.99
    )

    cfg = Settings(
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    cmd = AskCommand(
        question="자세히 알려줘",
        conversation_history=[
            {"role": "user", "content": "환불 정책이 뭐야?"},
            {"role": "assistant", "content": "7일 이내 환불 가능합니다."},
        ],
    )
    results = [item async for item in use_case.execute(cmd)]
    answer = "".join(i for i in results if not i.startswith("__"))

    assert answer == "테스트 답변입니다."
    mock_semantic_cache.find_similar.assert_not_called()
    mock_semantic_cache.store.assert_not_called()
    mock_llm_cache.set_with_ttl.assert_awaited_once()


@pytest.mark.asyncio
async def test_ask_use_case_bypasses_semantic_cache_when_history_restored_from_session(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )
    session = ConversationSession.create("user-1", "환불 정책").append_turn(
        user_content="환불 정책이 뭐야?",
        assistant_content="7일 이내 환불 가능합니다.",
    )
    mock_session_repo.find_by_id.return_value = session
    mock_semantic_cache.find_similar.return_value = SemanticCacheHit(
        answer="반환되면 안 되는 시맨틱 캐시 답변", score=0.99
    )

    cfg = Settings(
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    cmd = AskCommand(
        question="조건이 뭐야?",
        user_id="user-1",
        session_id=session.get_session_id(),
    )
    results = [item async for item in use_case.execute(cmd)]
    answer = "".join(i for i in results if not i.startswith("__"))

    assert answer == "테스트 답변입니다."
    mock_semantic_cache.find_similar.assert_not_called()
    mock_semantic_cache.store.assert_not_called()
    mock_llm_cache.set_with_ttl.assert_awaited_once()


@pytest.mark.asyncio
async def test_ask_use_case_falls_back_to_llm_when_llm_cache_get_fails(
    caplog: pytest.LogCaptureFixture,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="환불 정책 문서")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )
    mock_llm_cache.get.side_effect = ConnectionError("redis connection lost")
    mock_semantic_cache.find_similar.return_value = None

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.91
    )

    cfg = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    secret_question = "비밀질문-SENSITIVE-QUERY-1234"
    with caplog.at_level("WARNING"):
        results = [
            item async for item in use_case.execute(AskCommand(question=secret_question))
        ]

    answer = "".join(r for r in results if not r.startswith("__"))
    confidence_items = [r for r in results if r.startswith("__CONFIDENCE:")]

    assert answer == "테스트 답변입니다."
    assert len(confidence_items) == 1
    assert json.loads(confidence_items[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.91
    mock_semantic_cache.find_similar.assert_awaited_once()
    mock_llm_gateway.stream.assert_called_once()
    mock_llm_cache.set_with_ttl.assert_awaited_once()
    mock_semantic_cache.store.assert_awaited_once()
    mock_critique_generator.generate.assert_awaited_once()

    warning_records = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warning_records) == 1
    assert warning_records[0].exc_info is not None
    assert secret_question not in warning_records[0].getMessage()
    assert answer not in warning_records[0].getMessage()


@pytest.mark.asyncio
async def test_ask_use_case_falls_back_to_semantic_cache_hit_when_llm_cache_get_fails(
    caplog: pytest.LogCaptureFixture,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="환불 정책 문서")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )
    mock_llm_cache.get.side_effect = ConnectionError("redis connection lost")
    mock_semantic_cache.find_similar.return_value = SemanticCacheHit(
        answer="시맨틱 캐시 폴백 답변", score=0.95
    )

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.88
    )

    cfg = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    with caplog.at_level("WARNING"):
        results = [item async for item in use_case.execute(AskCommand(question="환불 안내"))]

    answer = "".join(r for r in results if not r.startswith("__"))
    confidence_items = [r for r in results if r.startswith("__CONFIDENCE:")]

    assert answer == "시맨틱 캐시 폴백 답변"
    assert len(confidence_items) == 1
    assert json.loads(confidence_items[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.88
    mock_semantic_cache.find_similar.assert_awaited_once()
    mock_llm_gateway.stream.assert_not_called()
    assert any(r.levelname == "WARNING" for r in caplog.records)


@pytest.mark.asyncio
async def test_ask_use_case_falls_back_to_llm_when_semantic_cache_find_similar_fails(
    caplog: pytest.LogCaptureFixture,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )
    mock_semantic_cache.find_similar.side_effect = RuntimeError("WRONGTYPE / syntax error")

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.87
    )

    cfg = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    with caplog.at_level("WARNING"):
        results = [item async for item in use_case.execute(AskCommand(question="단일 턴 질문"))]

    answer = "".join(r for r in results if not r.startswith("__"))
    confidence_items = [r for r in results if r.startswith("__CONFIDENCE:")]

    assert answer == "테스트 답변입니다."
    assert len(confidence_items) == 1
    assert json.loads(confidence_items[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.87
    mock_llm_gateway.stream.assert_called_once()
    mock_llm_cache.set_with_ttl.assert_awaited_once()
    mock_critique_generator.generate.assert_awaited_once()
    warning_records = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warning_records) == 1
    assert warning_records[0].exc_info is not None


@pytest.mark.asyncio
async def test_ask_use_case_isolates_llm_cache_set_failure_and_continues_downstream(
    caplog: pytest.LogCaptureFixture,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )
    mock_llm_cache.set_with_ttl.side_effect = TimeoutError("redis set timeout")

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    cfg = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    with caplog.at_level("WARNING"):
        results = [item async for item in use_case.execute(AskCommand(question="저장 실패 테스트"))]

    answer = "".join(r for r in results if not r.startswith("__"))
    confidence_items = [r for r in results if r.startswith("__CONFIDENCE:")]

    assert answer == "테스트 답변입니다."
    assert len(confidence_items) == 1
    assert json.loads(confidence_items[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.9
    mock_semantic_cache.store.assert_awaited_once()
    mock_critique_generator.generate.assert_awaited_once()
    warning_records = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warning_records) == 1
    assert warning_records[0].exc_info is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("llm_set_fails", "semantic_store_fails", "expected_warnings"),
    [
        (False, True, 1),
        (True, True, 2),
    ],
)
async def test_ask_use_case_isolates_semantic_store_and_dual_cache_write_failures(
    llm_set_fails: bool,
    semantic_store_fails: bool,
    expected_warnings: int,
    caplog: pytest.LogCaptureFixture,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )
    if llm_set_fails:
        mock_llm_cache.set_with_ttl.side_effect = ConnectionError("llm cache down")
    if semantic_store_fails:
        mock_semantic_cache.store.side_effect = RuntimeError("semantic store failed")

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique_generator.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.82
    )

    cfg = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    with caplog.at_level("WARNING"):
        results = [item async for item in use_case.execute(AskCommand(question="동시 실패 테스트"))]

    answer = "".join(r for r in results if not r.startswith("__"))
    confidence_items = [r for r in results if r.startswith("__CONFIDENCE:")]

    assert answer == "테스트 답변입니다."
    assert len(confidence_items) == 1
    assert json.loads(confidence_items[0].removeprefix("__CONFIDENCE:"))["confidence"] == 0.82
    mock_llm_cache.set_with_ttl.assert_awaited_once()
    mock_semantic_cache.store.assert_awaited_once()
    mock_critique_generator.generate.assert_awaited_once()
    warning_records = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warning_records) == expected_warnings


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_stage",
    ["llm_get", "semantic_find", "llm_set", "semantic_store"],
)
async def test_ask_use_case_propagates_cancelled_error_from_cache_calls(
    failing_stage: str,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    if failing_stage == "llm_get":
        mock_llm_cache.get.side_effect = asyncio.CancelledError()
    elif failing_stage == "semantic_find":
        mock_semantic_cache.find_similar.side_effect = asyncio.CancelledError()
    elif failing_stage == "llm_set":
        mock_llm_cache.set_with_ttl.side_effect = asyncio.CancelledError()
    elif failing_stage == "semantic_store":
        mock_semantic_cache.store.side_effect = asyncio.CancelledError()

    cfg = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    with pytest.raises(asyncio.CancelledError):
        _ = [item async for item in use_case.execute(AskCommand(question="취소 전파 테스트"))]


@pytest.mark.asyncio
async def test_ask_use_case_skips_critique_when_cancelled_during_cache_write(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    cancelled = False

    async def cancel_during_set(_key: str, _value: str, _ttl: int) -> None:
        nonlocal cancelled
        cancelled = True

    mock_llm_cache.set_with_ttl.side_effect = cancel_during_set

    mock_critique_generator = AsyncMock(spec=CritiqueGeneratorService)
    cfg = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique_generator,
    )

    cmd = AskCommand(question="캐시 저장 중 취소", is_cancelled=lambda: cancelled)
    results = [item async for item in use_case.execute(cmd)]

    answer = "".join(r for r in results if not r.startswith("__"))
    assert answer == "테스트 답변입니다."
    assert not any(r.startswith("__CONFIDENCE:") for r in results)
    mock_critique_generator.generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async_cb", [False, True])
async def test_ask_use_case_delivers_metadata_via_out_of_band_callbacks(
    is_async_cb: bool,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [
        SimilaritySearchResult(
            text="환불 규정",
            score=0.9,
            metadata=VectorDocumentMetadata(
                document_id="doc-1",
                file_name="policy.pdf",
                chunk_index=0,
            ),
        )
    ]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.return_value = "환불 규정 상세 조건"

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=True, missing=["예외 사항"], next_query="", confidence=0.72
    )

    received_rewritten: list[str] = []
    received_sources: list[list[dict]] = []
    received_confidence: list[dict] = []

    if is_async_cb:

        async def on_rewritten(q: str) -> None:
            received_rewritten.append(q)

        async def on_sources(s: list[dict]) -> None:
            received_sources.append(s)

        async def on_confidence(m: dict) -> None:
            received_confidence.append(m)

    else:

        def on_rewritten(q: str) -> None:
            received_rewritten.append(q)

        def on_sources(s: list[dict]) -> None:
            received_sources.append(s)

        def on_confidence(m: dict) -> None:
            received_confidence.append(m)

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique,
    )

    assert use_case.supports_structured_metadata_callbacks is True

    cmd = AskCommand(
        question="그럼 조건은?",
        conversation_history=[{"role": "user", "content": "환불 규정 알려줘"}],
        on_rewritten_query=on_rewritten,
        on_sources=on_sources,
        on_confidence=on_confidence,
    )
    stream_items = [item async for item in use_case.execute(cmd)]

    assert not any(
        item.startswith(("__SOURCES:", "__CONFIDENCE:", "__REWRITTEN_QUERY:"))
        for item in stream_items
    )
    assert "".join(stream_items) == "테스트 답변입니다."
    assert received_rewritten == ["환불 규정 상세 조건"]
    assert len(received_sources) == 1
    assert received_sources[0][0]["fileName"] == "policy.pdf"
    assert received_confidence == [{"confidence": 0.72, "missing": ["예외 사항"]}]


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["empty_chunks", "llm_cache_hit", "semantic_cache_hit"])
async def test_ask_use_case_out_of_band_callbacks_for_empty_and_cache_paths(
    scenario: str,
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = (
        []
        if scenario == "empty_chunks"
        else [_make_chunk(document_id="doc-1", chunk_index=0, text="본문")]
    )
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )

    if scenario == "llm_cache_hit":
        mock_llm_cache.get.return_value = "캐시된 답변"
    elif scenario == "semantic_cache_hit":
        mock_semantic_cache.find_similar.return_value = SemanticCacheHit(
            answer="시맨틱 캐시 답변", score=0.95
        )

    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.88
    )

    received_sources: list[list[dict]] = []
    received_confidence: list[dict] = []

    cfg = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=(scenario == "semantic_cache_hit"),
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique,
    )

    cmd = AskCommand(
        question="캐시 및 빈 청크 경로 테스트",
        on_sources=lambda s: received_sources.append(s),
        on_confidence=lambda m: received_confidence.append(m),
    )
    stream_items = [item async for item in use_case.execute(cmd)]

    assert not any(
        item.startswith(("__SOURCES:", "__CONFIDENCE:", "__REWRITTEN_QUERY:"))
        for item in stream_items
    )
    if scenario == "empty_chunks":
        assert received_sources == []
        assert received_confidence == [{"confidence": 0.0, "missing": []}]
        assert "".join(stream_items) == "테스트 답변입니다."
    elif scenario == "llm_cache_hit":
        assert len(received_sources) == 1
        assert received_confidence == [{"confidence": 0.88, "missing": []}]
        assert stream_items == ["캐시된 답변"]
    else:
        assert len(received_sources) == 1
        assert received_confidence == [{"confidence": 0.88, "missing": []}]
        assert stream_items == ["시맨틱 캐시 답변"]


@pytest.mark.asyncio
@pytest.mark.parametrize("exc_factory", [RuntimeError, asyncio.CancelledError])
async def test_ask_use_case_propagates_metadata_callback_exceptions(
    exc_factory: type[BaseException],
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=[_make_chunk(document_id="doc-1", chunk_index=0)],
        query_embedding=[0.1, 0.2],
    )

    async def failing_on_sources(_sources: list[dict]) -> None:
        raise exc_factory("redis publish failed")

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
    )

    with pytest.raises(exc_factory):
        _ = [
            item
            async for item in use_case.execute(
                AskCommand(question="예외 전파", on_sources=failing_on_sources)
            )
        ]


@pytest.mark.asyncio
async def test_ask_use_case_propagates_is_cancelled_to_rewrite_search_and_critique(
    mock_llm_gateway: MagicMock,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )
    mock_query_rewriter.is_follow_up.return_value = True
    mock_query_rewriter.rewrite.return_value = "환불 규정 상세 조건"
    mock_critique = AsyncMock(spec=CritiqueGeneratorService)
    mock_critique.generate.return_value = Critique.of(
        answered=True, missing=[], next_query="", confidence=0.9
    )

    use_case = AskUseCase(
        llm_gateway=mock_llm_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=mock_critique,
    )

    def check_cb() -> bool:
        return False

    history = [{"role": "user", "content": "환불 규정 알려줘"}]
    _ = [
        item
        async for item in use_case.execute(
            AskCommand(
                question="그건 얼마야?",
                conversation_history=history,
                is_cancelled=check_cb,
            )
        )
    ]

    mock_query_rewriter.rewrite.assert_awaited_once_with(
        "그건 얼마야?", history, is_cancelled=check_cb
    )
    search_cmd = mock_hybrid_search.execute.await_args.args[0]
    assert search_cmd.is_cancelled is check_cb
    mock_critique.generate.assert_awaited_once_with(
        "환불 규정 상세 조건",
        "테스트 답변입니다.",
        chunks,
        "default",
        is_cancelled=check_cb,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["normal", "llm_cache_hit", "semantic_cache_hit"])
@pytest.mark.parametrize("use_callback", [True, False])
async def test_ask_use_case_cancels_mid_critique_stream_suppresses_confidence_and_closes_stream(
    scenario: str,
    use_callback: bool,
    mock_hybrid_search: AsyncMock,
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
    mock_session_repo: AsyncMock,
    mock_query_rewriter: AsyncMock,
) -> None:
    chunks = [_make_chunk(document_id="doc-1", chunk_index=0, text="문서 본문")]
    mock_hybrid_search.execute.return_value = HybridSearchResult(
        chunks=chunks, query_embedding=[0.1, 0.2]
    )
    if scenario == "llm_cache_hit":
        mock_llm_cache.get.return_value = "캐시된 답변"
    elif scenario == "semantic_cache_hit":
        mock_semantic_cache.find_similar.return_value = SemanticCacheHit(
            answer="시맨틱 캐시 답변", score=0.95
        )

    cancelled = False
    critique_stream_closed = False
    critique_pulled: list[str] = []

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
            nonlocal critique_stream_closed
            critique_stream_closed = True

    answer_gateway = MagicMock(spec=LlmGatewayService)

    async def answer_stream(_cmd) -> AsyncIterator[str]:
        yield "정상 답변입니다."

    answer_gateway.stream.side_effect = answer_stream

    critique_gateway = MagicMock(spec=LlmGatewayService)
    critique_gateway.stream.side_effect = lambda _cmd: TrackingCritiqueStream(
        ['{"answered": ', 'true, "confidence": ', "0.95}"]
    )
    real_critique_service = CritiqueGeneratorService(llm_gateway=critique_gateway)

    cfg = Settings(
        llm_cache_ttl_seconds=3600,
        semantic_cache_enabled=(scenario == "semantic_cache_hit"),
        semantic_cache_threshold=0.85,
        semantic_cache_ttl_seconds=3600,
    )
    use_case = AskUseCase(
        llm_gateway=answer_gateway,
        hybrid_search=mock_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=cfg,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=mock_session_repo,
        query_rewriter=mock_query_rewriter,
        critique_generator=real_critique_service,
    )

    received_confidence: list[dict] = []
    cmd = AskCommand(
        question="비평 도중 취소 테스트",
        is_cancelled=lambda: cancelled,
        on_confidence=(lambda meta: received_confidence.append(meta)) if use_callback else None,
    )
    items = [item async for item in use_case.execute(cmd)]

    assert critique_stream_closed is True
    assert critique_pulled == ['{"answered": ']
    assert received_confidence == []
    assert not any(item.startswith("__CONFIDENCE:") for item in items)


@pytest.mark.asyncio
async def test_ask_consumer_e2e_cancels_mid_critique_emits_done_is_cancelled_without_confidence(
    mock_get_active_prompt: AsyncMock,
    mock_llm_cache: AsyncMock,
    mock_semantic_cache: AsyncMock,
    settings: Settings,
    rag_validator: RagContentValidator,
    secret_pii_scanner: SecretPiiScanner,
) -> None:
    from redis.asyncio import Redis

    from ai_service.rag.application.agentic_ask_use_case import AgenticAskUseCase
    from ai_service.rag.application.get_session_use_case import GetSessionUseCase
    from ai_service.rag.application.get_sessions_use_case import GetSessionsUseCase
    from ai_service.rag.application.hyde_service import HydeService
    from ai_service.rag.application.query_complexity_router import QueryComplexityRouter
    from ai_service.rag.application.query_decomposer_service import QueryDecomposer
    from ai_service.rag.application.rrf_fusion_service import RrfFusionService
    from ai_service.rag.infrastructure.messaging.ask_requested_consumer import (
        AskRequestedConsumer,
        AskRequestedMessage,
    )
    from ai_service.rag.rag_composition import RagComposition
    from ai_service.rag.schemas import GuardrailVerdict, IterationBudget

    cancel_in_redis = False
    critique_closed = False
    critique_pulled: list[str] = []

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=lambda _key: b"1" if cancel_in_redis else None)

    class CritiqueTrackingStream:
        def __init__(self, tokens: list[str]) -> None:
            self._tokens = tokens
            self._idx = 0

        def __aiter__(self) -> "CritiqueTrackingStream":
            return self

        async def __anext__(self) -> str:
            nonlocal cancel_in_redis
            if self._idx >= len(self._tokens):
                raise StopAsyncIteration
            tok = self._tokens[self._idx]
            self._idx += 1
            critique_pulled.append(tok)
            if self._idx == 1:
                cancel_in_redis = True
            return tok

        async def aclose(self) -> None:
            nonlocal critique_closed
            critique_closed = True

    llm_gateway = MagicMock(spec=LlmGatewayService)

    def stream_dispatch(cmd):
        if cmd.feature == "rag-critique":
            return CritiqueTrackingStream(['{"answered": ', 'true, "confidence": ', "0.9}"])

        async def answer_gen() -> AsyncIterator[str]:
            yield "최종 답변 토큰입니다."

        return answer_gen()

    llm_gateway.stream.side_effect = stream_dispatch

    embedding_provider = AsyncMock()
    embedding_provider.embed.return_value = [[0.1, 0.2, 0.3]]
    vector_store = AsyncMock()
    vector_store.find_similar.return_value = [
        _make_chunk(document_id="doc-1", chunk_index=0, text="근거 문서 본문")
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
    real_rewriter = ConversationalQueryRewriter(llm_gateway)
    real_critique = CritiqueGeneratorService(llm_gateway)

    session = ConversationSession.create("user-1", "비평 중 취소 종단 테스트")
    session_repo = MagicMock(spec=ConversationSessionRepository)
    session_repo.find_by_id = AsyncMock(return_value=session)
    session_repo.persist = AsyncMock(return_value=session)
    session_repo.update = AsyncMock(return_value=session)

    ask_use_case = AskUseCase(
        llm_gateway=llm_gateway,
        hybrid_search=real_hybrid_search,
        get_active_prompt=mock_get_active_prompt,
        llm_cache=mock_llm_cache,
        semantic_cache=mock_semantic_cache,
        settings=settings,
        rag_validator=rag_validator,
        secret_pii_scanner=secret_pii_scanner,
        session_repo=session_repo,
        query_rewriter=real_rewriter,
        critique_generator=real_critique,
    )

    router_mock = MagicMock(spec=QueryComplexityRouter)
    router_mock.route.return_value = "simple"
    validator_mock = MagicMock(spec=RagContentValidator)
    validator_mock.inspect_input.return_value = GuardrailVerdict.allow()

    composition = RagComposition(
        ask_use_case=ask_use_case,
        agentic_ask_use_case=MagicMock(spec=AgenticAskUseCase),
        query_complexity_router=router_mock,
        rag_validator=validator_mock,
        secret_pii_scanner=secret_pii_scanner,
        get_session_use_case=MagicMock(spec=GetSessionUseCase),
        get_sessions_use_case=MagicMock(spec=GetSessionsUseCase),
        delete_session_use_case=MagicMock(),
        session_repo=session_repo,
        budget=IterationBudget.of(3, 1000, 5000),
        confidence_threshold=0.8,
        hyde_max_query_words=5,
        guardrail_enabled=False,
    )
    consumer = AskRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        AskRequestedMessage(
            job_id="job-cancel-critique-e2e",
            user_id="user-1",
            question="비평 중 취소 종단 테스트",
            session_id=session.get_session_id(),
        )
    )

    assert critique_closed is True
    assert critique_pulled == ['{"answered": ']
    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    done_data = json.loads(done_calls[0].args[1]["data"])
    assert done_data == {"isCancelled": True}

    session_repo.update.assert_awaited_once()
    updated_session = session_repo.update.await_args.args[0]
    assert updated_session.turns[-1].is_cancelled is True
    assert updated_session.turns[-1].confidence is None
