"""SPEC-146 QA 수용 기준 검증 테스트.

지식베이스 문서 인제스트 Contextual Prefix의 LLM 게이트웨이 단일화,
청크 단위 예외 격리·안전 폴백, 그리고 다중 부모 청크 세부 진행률 갱신의
수용 기준과 경계·실패·연동 경로를 검증한다.
"""

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from contextlib import ExitStack
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorDatabase
from redis.asyncio import Redis

from ai_service.core.config import Settings
from ai_service.knowledge.application.ingest_document_use_case import (
    CHUNK_PROGRESS_END,
    CHUNK_PROGRESS_START,
    CONTEXTUAL_PREFIX_FEATURE,
    DEFAULT_TENANT,
    EMBED_PROGRESS_END,
    EMBED_PROGRESS_START,
    IngestCancelledError,
    IngestDocumentUseCase,
)
from ai_service.knowledge.infrastructure.messaging.ingest_requested_consumer import (
    IngestRequestedConsumer,
    IngestRequestedMessage,
)
from ai_service.knowledge.knowledge_composition import (
    KnowledgeComposition,
    build_knowledge_composition,
)
from ai_service.knowledge.router import retry_document_ingest
from ai_service.knowledge.schemas import Document, IngestDocumentCommand
from ai_service.llm_gateway.application.cost_tracking_service import (
    CostTrackingService,
    TrackParams,
)
from ai_service.llm_gateway.application.fallback_service import (
    AllFallbacksFailedError,
    FallbackService,
    StreamChunk,
)
from ai_service.llm_gateway.application.langsmith_tracing_service import (
    LangSmithTracingService,
    LlmRunParams,
)
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.application.llm_routing_service import LlmRoutingService
from ai_service.llm_gateway.schemas import GatewayCallCommand
from ai_service.main import lifespan
from ai_service.rag.rag_composition import build_rag_composition
from ai_service.rag.schemas import GuardrailVerdict


def _multi_parent_content(parent_count: int) -> bytes:
    """각 단락이 PARENT_CHUNK_SIZE(1536)에 근접해 parent_count개의 부모 청크로 분할되는 본문."""
    return "\n\n".join(
        [f"부모 청크 {idx}의 본문 내용입니다. " * 60 for idx in range(1, parent_count + 1)]
    ).encode("utf-8")


def _make_use_case_deps() -> dict[str, MagicMock]:
    doc_repo = MagicMock()
    doc_repo.find_by_id = AsyncMock(return_value=None)
    doc_repo.persist = AsyncMock(
        side_effect=lambda doc: Document(
            id="doc-qa-146",
            file_name=doc.file_name,
            mime_type=doc.mime_type,
            chunk_count=doc.chunk_count,
            status=doc.status,
            created_at=doc.created_at,
        )
    )
    doc_repo.update = AsyncMock(side_effect=lambda doc: doc)
    doc_repo.save_original_file = AsyncMock()
    doc_repo.get_original_file = AsyncMock()

    vector_store = MagicMock()
    vector_store.find_point_ids_by_document_id = AsyncMock(return_value=[])
    vector_store.delete_points_by_ids = AsyncMock()
    vector_store.delete_by_document_id = AsyncMock()
    vector_store.upsert = AsyncMock()

    embedding_provider = MagicMock()
    embedding_provider.embed = AsyncMock(
        side_effect=lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    )

    llm_provider = MagicMock()
    rag_validator = MagicMock()
    rag_validator.inspect_input = MagicMock(return_value=GuardrailVerdict.allow())

    return {
        "doc_repo": doc_repo,
        "vector_store": vector_store,
        "embedding_provider": embedding_provider,
        "llm_provider": llm_provider,
        "rag_validator": rag_validator,
    }


# ---------------------------------------------------------------------------
# AC-1: build_rag_composition -> main.lifespan -> build_knowledge_composition
#       raw build_llm_provider 중복 생성 방지 및 공용 llm_gateway_service 주입
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac1_lifespan_wires_rag_gateway_without_duplicate_provider() -> None:
    """AC-1: lifespan이 rag_composition의 LlmGatewayService를 전달하고
    raw LLM 프로바이더를 중복 생성하지 않는다.
    """
    settings = Settings(
        node_env="test",
        qdrant_url="http://localhost:6333",
        qdrant_api_key="key",
        embedding_dimension=1536,
        contextual_embeddings_enabled=True,
    )
    mock_mongo_client = MagicMock()
    mock_mongo_db = MagicMock(spec=AsyncIOMotorDatabase)
    mock_mongo_db.__getitem__.return_value = MagicMock()
    mock_mongo_client.__getitem__.return_value = mock_mongo_db

    mock_redis = AsyncMock(spec=Redis)
    mock_redis_cb = AsyncMock(spec=Redis)

    rag_patches = [
        "build_llm_provider",
        "build_embedding_provider",
        "CircuitBreakerAdapter",
        "LlmCostLogRepository",
        "CostTrackingService",
        "LlmRoutingService",
        "LangSmithTracingService",
        "PromptTemplateRepository",
        "PromptService",
        "AsyncQdrantClient",
        "QdrantVectorAdapter",
        "QdrantTextSearchAdapter",
        "HttpRerankerAdapter",
        "HydeService",
        "RrfFusionService",
        "QueryDecomposer",
        "HybridSearchUseCase",
        "RedisLlmCacheAdapter",
        "RedisSemanticCacheAdapter",
        "ConversationSessionRepository",
        "BookmarkRepository",
        "ConversationalQueryRewriter",
        "CritiqueGeneratorService",
        "QueryRefinerService",
        "AskUseCase",
        "AgenticAskUseCase",
        "RagasEvaluationRepository",
        "RagasEvalService",
    ]
    knowledge_patches = [
        "build_llm_provider",
        "build_embedding_provider",
        "AsyncQdrantClient",
        "QdrantVectorAdapter",
        "DocumentRepository",
    ]

    captured_ingest_consumer_args: list[object] = []

    def capture_ingest_consumer(brokers: str, redis_client: Redis, comp: KnowledgeComposition):
        captured_ingest_consumer_args.append(comp)
        consumer = AsyncMock()
        return consumer

    with ExitStack() as stack:
        rag_mocks = {
            name: stack.enter_context(patch(f"ai_service.rag.rag_composition.{name}"))
            for name in rag_patches
        }
        rag_mocks["QdrantVectorAdapter"].return_value = AsyncMock()
        rag_mocks["RedisSemanticCacheAdapter"].return_value = AsyncMock()
        rag_mocks["ConversationSessionRepository"].return_value = AsyncMock()
        rag_mocks["BookmarkRepository"].return_value = AsyncMock()
        mock_reranker = MagicMock()
        mock_reranker.aclose = AsyncMock()
        rag_mocks["HttpRerankerAdapter"].return_value = mock_reranker

        knowledge_mocks = {
            name: stack.enter_context(patch(f"ai_service.knowledge.knowledge_composition.{name}"))
            for name in knowledge_patches
        }
        knowledge_mocks["QdrantVectorAdapter"].return_value = AsyncMock()

        stack.enter_context(patch("ai_service.main.get_settings", return_value=settings))
        stack.enter_context(
            patch("ai_service.main.AsyncIOMotorClient", return_value=mock_mongo_client)
        )
        stack.enter_context(
            patch("ai_service.main.Redis", side_effect=[mock_redis, mock_redis_cb])
        )
        stack.enter_context(
            patch("ai_service.main.AskRequestedConsumer", return_value=AsyncMock())
        )
        stack.enter_context(
            patch(
                "ai_service.main.IngestRequestedConsumer",
                side_effect=capture_ingest_consumer,
            )
        )

        # build_rag_composition을 실제 실행하되 반환된 composition을 추적
        captured_rag_comp = []
        original_build_rag = build_rag_composition

        async def spy_build_rag(*args, **kwargs):
            comp = await original_build_rag(*args, **kwargs)
            captured_rag_comp.append(comp)
            return comp

        stack.enter_context(
            patch("ai_service.main.build_rag_composition", side_effect=spy_build_rag)
        )

        test_app = FastAPI()
        async with lifespan(test_app):
            assert len(captured_rag_comp) == 1
            rag_comp = captured_rag_comp[0]
            assert isinstance(rag_comp.llm_gateway_service, LlmGatewayService)

            # knowledge_composition에서는 raw build_llm_provider를 중복 호출하지 않음
            knowledge_mocks["build_llm_provider"].assert_not_called()
            rag_mocks["build_llm_provider"].assert_called_once_with(settings)

            # app.state.ingest_use_case(동기 retry)와 컨슈머 모두 동일 게이트웨이 주입 확인
            ingest_use_case = test_app.state.ingest_use_case
            assert isinstance(ingest_use_case, IngestDocumentUseCase)
            assert ingest_use_case._llm_gateway is rag_comp.llm_gateway_service
            assert ingest_use_case._llm_provider is None
            assert len(captured_ingest_consumer_args) == 1
            consumer_comp = captured_ingest_consumer_args[0]
            assert isinstance(consumer_comp, KnowledgeComposition)
            assert consumer_comp.ingest_use_case is ingest_use_case


@pytest.mark.asyncio
async def test_ac1_build_knowledge_composition_legacy_fallback_without_gateway() -> None:
    """AC-1 하위 호환: llm_gateway 미전달 시 기존 build_llm_provider(settings)를 사용한다."""
    settings = Settings(
        node_env="test",
        qdrant_url="http://localhost:6333",
        qdrant_api_key="key",
        embedding_dimension=1536,
    )
    mongo_db = MagicMock(spec=AsyncIOMotorDatabase)
    sentinel_provider = MagicMock(name="legacy_llm_provider")

    with (
        patch(
            "ai_service.knowledge.knowledge_composition.build_llm_provider",
            return_value=sentinel_provider,
        ) as mock_build_llm,
        patch("ai_service.knowledge.knowledge_composition.build_embedding_provider"),
        patch("ai_service.knowledge.knowledge_composition.AsyncQdrantClient"),
        patch(
            "ai_service.knowledge.knowledge_composition.QdrantVectorAdapter",
            return_value=AsyncMock(),
        ),
        patch("ai_service.knowledge.knowledge_composition.DocumentRepository"),
    ):
        comp = await build_knowledge_composition(settings, mongo_db)

    mock_build_llm.assert_called_once_with(settings)
    assert comp.ingest_use_case._llm_provider is sentinel_provider
    assert comp.ingest_use_case._llm_gateway is None


# ---------------------------------------------------------------------------
# AC-2: 실제 LlmGatewayService 경로(폴백·비용 추적·LangSmith 트레이싱) 통합 검증
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac2_contextual_prefix_executes_real_llm_gateway_fallback_cost_and_tracing() -> None:
    """AC-2: 실제 LlmGatewayService로 폴백·비용 추적·LangSmith 트레이싱을 타고
    임베딩 접두사를 적용한다.
    """
    deps = _make_use_case_deps()
    deps["llm_provider"].stream = MagicMock(
        side_effect=AssertionError("raw llm_provider.stream은 호출되면 안 된다")
    )

    fallback = MagicMock(spec=FallbackService)
    captured_fallback_calls: list[tuple[list[object], list[str]]] = []

    async def fake_stream_with_fallback(messages, chain) -> AsyncIterator[StreamChunk]:
        captured_fallback_calls.append((list(messages), list(chain)))
        yield StreamChunk(
            token="서킷 오픈 폴백으로 ",
            model="fallback-model",
            attempted=("primary-model", "fallback-model"),
        )
        yield StreamChunk(
            token="생성된 문맥 요약입니다.",
            model="fallback-model",
            attempted=("primary-model", "fallback-model"),
        )

    fallback.stream_with_fallback.side_effect = fake_stream_with_fallback

    cost_tracking = MagicMock(spec=CostTrackingService)
    cost_tracking.track = AsyncMock()

    routing = MagicMock(spec=LlmRoutingService)
    routing.resolve_chain.return_value = ["primary-model", "fallback-model"]

    langsmith = MagicMock(spec=LangSmithTracingService)
    langsmith.log_llm_run = AsyncMock()

    gateway = LlmGatewayService(
        fallback=fallback,
        cost_tracking=cost_tracking,
        routing=routing,
        langsmith_tracing=langsmith,
    )

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=deps["llm_provider"],
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=gateway,
    )

    command = IngestDocumentCommand(
        file_name="security-policy.txt",
        mime_type="text/plain",
        content=b"This document describes enterprise access control policies.",
    )

    result = await use_case.execute(command)
    # fire-and-forget LangSmith 트레이싱 태스크 완료를 위해 이벤트 루프 1틱 양보
    await asyncio.sleep(0)

    assert result.status == "processed"
    deps["llm_provider"].stream.assert_not_called()
    routing.resolve_chain.assert_called_once_with(None)

    assert len(captured_fallback_calls) == 1
    sent_messages, sent_chain = captured_fallback_calls[0]
    assert sent_chain == ["primary-model", "fallback-model"]
    assert len(sent_messages) == 1
    assert sent_messages[0].role == "user"
    assert "security-policy.txt" in sent_messages[0].content
    assert "enterprise access control policies" in sent_messages[0].content

    # 비용 추적 검증
    cost_tracking.track.assert_awaited_once()
    track_params: TrackParams = cost_tracking.track.await_args.args[0]
    assert track_params.feature == CONTEXTUAL_PREFIX_FEATURE == "knowledge-contextual-prefix"
    assert track_params.tenant == DEFAULT_TENANT == "default"
    assert track_params.model == "fallback-model"
    assert track_params.fallback_used is True
    assert track_params.attempted_models == ["primary-model", "fallback-model"]

    # LangSmith 트레이싱 검증
    langsmith.log_llm_run.assert_awaited_once()
    run_params: LlmRunParams = langsmith.log_llm_run.await_args.args[0]
    assert run_params.feature == "knowledge-contextual-prefix"
    assert run_params.tenant == "default"
    assert run_params.model == "fallback-model"
    assert run_params.answer == "서킷 오픈 폴백으로 생성된 문맥 요약입니다."

    # 응답 텍스트가 임베딩 입력 접두사로 적용되었는지 검증
    embedded_inputs = deps["embedding_provider"].embed.await_args.args[0]
    assert embedded_inputs[0].startswith("서킷 오픈 폴백으로 생성된 문맥 요약입니다.\n\n")


@pytest.mark.asyncio
async def test_ac2_ingest_use_case_positional_init_remains_backward_compatible() -> None:
    """AC-2 하위 호환: 기존 위치 인자 순서로 IngestDocumentUseCase를 생성해도 정상 동작한다."""
    deps = _make_use_case_deps()

    async def legacy_stream(_messages) -> AsyncIterator[str]:
        yield "위치 인자 호환 접두사"

    deps["llm_provider"].stream = legacy_stream

    use_case = IngestDocumentUseCase(
        deps["doc_repo"],
        deps["vector_store"],
        deps["embedding_provider"],
        deps["llm_provider"],
        deps["rag_validator"],
        True,
    )

    result = await use_case.execute(
        IngestDocumentCommand(
            file_name="positional.txt",
            mime_type="text/plain",
            content=b"Positional constructor backward compatibility check.",
        )
    )

    assert result.status == "processed"
    embedded_inputs = deps["embedding_provider"].embed.await_args.args[0]
    assert embedded_inputs[0].startswith("위치 인자 호환 접두사\n\n")


# ---------------------------------------------------------------------------
# AC-3: 청크 단위 예외 격리·안전 폴백 (스트리밍 중 예외, 전 청크 실패, 레거시, retry 라우터)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mid_stream_error",
    [
        RuntimeError("connection reset mid-stream"),
        AllFallbacksFailedError(["gpt-4o", "claude-3-5-sonnet"]),
    ],
)
async def test_ac3_mid_stream_error_falls_back_to_anchor_and_advances_progress(
    caplog: pytest.LogCaptureFixture,
    mid_stream_error: Exception,
) -> None:
    """AC-3: 부분 토큰 출력 후 예외가 발생해도 parent_anchor로 폴백하고
    진행률과 전체 인제스트를 완주한다.
    """
    deps = _make_use_case_deps()
    call_index = 0

    class MidStreamFailingGateway:
        async def stream(self, _command: GatewayCallCommand) -> AsyncIterator[str]:
            nonlocal call_index
            call_index += 1
            if call_index == 2:
                yield "잘못된 부분 토큰-"
                raise mid_stream_error
            yield f"정상 문맥 {call_index}"

    recorded_batches: list[list[str]] = []

    async def record_embed(texts: list[str]) -> list[list[float]]:
        recorded_batches.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]

    deps["embedding_provider"].embed = AsyncMock(side_effect=record_embed)

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=MidStreamFailingGateway(),
    )

    progress_events: list[tuple[str, int]] = []

    async def on_progress(step: str, progress: int) -> None:
        progress_events.append((step, progress))

    with caplog.at_level("WARNING"):
        result = await use_case.execute(
            IngestDocumentCommand(
                file_name="mid_stream_fail.txt",
                mime_type="text/plain",
                content=_multi_parent_content(3),
            ),
            on_progress=on_progress,
        )

    assert result.status == "processed"
    assert call_index == 3
    assert len(recorded_batches) == 3
    assert all(t.startswith("정상 문맥 1\n\n") for t in recorded_batches[0])
    assert all(
        t.startswith("부모 청크 2의 본문 내용입니다.") and not t.startswith("잘못된 부분 토큰-")
        for t in recorded_batches[1]
    )
    assert all(t.startswith("정상 문맥 3\n\n") for t in recorded_batches[2])
    assert progress_events == [
        ("extract", 20),
        ("chunk", 45),
        ("chunk", 51),
        ("chunk", 58),
        ("chunk", 65),
        ("embed", 70),
        ("embed", 75),
        ("embed", 80),
        ("embed", 85),
        ("index", 90),
    ]
    assert any(r.levelname == "WARNING" for r in caplog.records)


@pytest.mark.asyncio
async def test_ac3_all_chunks_failing_contextual_prefix_still_completes_with_parent_anchors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """AC-3 경계: 모든 부모 청크의 Contextual Prefix가 실패해도 parent_anchor로 적재된다."""
    deps = _make_use_case_deps()

    class AlwaysFailingGateway:
        async def stream(self, _command: GatewayCallCommand) -> AsyncIterator[str]:
            raise AllFallbacksFailedError(["gpt-4o", "gpt-4o-mini"])
            yield ""  # pragma: no cover

    recorded_batches: list[list[str]] = []

    async def record_embed(texts: list[str]) -> list[list[float]]:
        recorded_batches.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]

    deps["embedding_provider"].embed = AsyncMock(side_effect=record_embed)

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=AlwaysFailingGateway(),
    )

    with caplog.at_level("WARNING"):
        result = await use_case.execute(
            IngestDocumentCommand(
                file_name="all_fail.txt",
                mime_type="text/plain",
                content=_multi_parent_content(3),
            )
        )

    assert result.status == "processed"
    assert len(recorded_batches) == 3
    for idx, batch in enumerate(recorded_batches, start=1):
        assert all(t.startswith(f"부모 청크 {idx}의 본문 내용입니다.") for t in batch)
    warning_records = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warning_records) == 3


@pytest.mark.asyncio
async def test_ac3_legacy_llm_provider_also_isolates_chunk_failure_and_retry_route_succeeds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """AC-3: 레거시 llm_provider 및 동기 retry_document_ingest에서도
    단일 청크 오류가 격리되어 processed를 반환한다.
    """
    deps = _make_use_case_deps()
    existing_doc = Document(
        id="doc-retry-146",
        file_name="retry.txt",
        mime_type="text/plain",
        chunk_count=0,
        status="failed",
        created_at=datetime.now(UTC),
    )
    deps["doc_repo"].find_by_id = AsyncMock(return_value=existing_doc)
    deps["doc_repo"].get_original_file = AsyncMock(
        return_value=(_multi_parent_content(3), "retry.txt", "text/plain")
    )

    calls = 0

    async def flaky_legacy_stream(_messages) -> AsyncIterator[str]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise TimeoutError("legacy provider timeout")
        yield f"레거시 문맥 {calls}"

    deps["llm_provider"].stream = flaky_legacy_stream

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=deps["llm_provider"],
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=None,
    )

    with caplog.at_level("WARNING"):
        doc_out = await retry_document_ingest("doc-retry-146", deps["doc_repo"], use_case)

    assert doc_out.id == "doc-retry-146"
    assert doc_out.status == "processed"
    assert doc_out.chunk_count > 0
    assert calls == 3
    assert any(r.levelname == "WARNING" for r in caplog.records)


# ---------------------------------------------------------------------------
# AC-4: None/빈 스트림/공백 응답 안전 폴백 및 asyncio.CancelledError 즉시 전파
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac4_empty_token_stream_logs_warning_and_falls_back_to_parent_anchor(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """AC-4 경계: 토큰이 없는 빈 스트림 반환 시 경고 로그 후 parent_anchor로 폴백한다."""
    deps = _make_use_case_deps()

    class EmptyStreamGateway:
        async def stream(self, _command: GatewayCallCommand) -> AsyncIterator[str]:
            if False:  # pragma: no cover
                yield ""

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=EmptyStreamGateway(),
    )

    content = "빈 스트림 폴백 검증 본문입니다."
    with caplog.at_level("WARNING"):
        result = await use_case.execute(
            IngestDocumentCommand(
                file_name="empty_stream.txt",
                mime_type="text/plain",
                content=content.encode("utf-8"),
            )
        )

    assert result.status == "processed"
    assert any(r.levelname == "WARNING" for r in caplog.records)
    embedded_inputs = deps["embedding_provider"].embed.await_args.args[0]
    assert embedded_inputs[0].startswith(f"{content}\n\n")


@pytest.mark.asyncio
async def test_ac4_multi_chunk_with_both_llm_none_completes_with_anchors_and_progress(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """AC-4 경계: 다중 청크에서 llm_gateway·llm_provider 모두 None이어도
    parent_anchor와 진행률로 완료한다.
    """
    deps = _make_use_case_deps()
    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=None,
    )

    progress_events: list[tuple[str, int]] = []

    async def on_progress(step: str, progress: int) -> None:
        progress_events.append((step, progress))

    with caplog.at_level("WARNING"):
        result = await use_case.execute(
            IngestDocumentCommand(
                file_name="no_llm_multi.txt",
                mime_type="text/plain",
                content=_multi_parent_content(3),
            ),
            on_progress=on_progress,
        )

    assert result.status == "processed"
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 3
    assert progress_events[0] == ("extract", 20)
    assert progress_events[-1] == ("index", 90)
    assert [p for s, p in progress_events if s == "chunk"] == [45, 51, 58, 65]


@pytest.mark.asyncio
async def test_ac4_cancelled_error_mid_stream_and_in_legacy_provider_propagates_immediately() -> (
    None
):
    """AC-4: 게이트웨이 스트리밍 도중 및 레거시 경로의 asyncio.CancelledError는
    삼키지 않고 즉시 전파한다.
    """
    # 1) 게이트웨이 스트리밍 중간 CancelledError
    deps_gw = _make_use_case_deps()

    class MidCancelGateway:
        async def stream(self, _command: GatewayCallCommand) -> AsyncIterator[str]:
            yield "부분 응답"
            raise asyncio.CancelledError()

    uc_gw = IngestDocumentUseCase(
        document_repo=deps_gw["doc_repo"],
        vector_store=deps_gw["vector_store"],
        embedding_provider=deps_gw["embedding_provider"],
        llm_provider=None,
        rag_validator=deps_gw["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=MidCancelGateway(),
    )

    with pytest.raises(asyncio.CancelledError):
        await uc_gw.execute(
            IngestDocumentCommand(
                file_name="mid_cancel_gw.txt",
                mime_type="text/plain",
                content=b"Gateway mid-stream cancellation check.",
            )
        )

    deps_gw["embedding_provider"].embed.assert_not_called()
    deps_gw["vector_store"].upsert.assert_not_called()

    # 2) 레거시 llm_provider CancelledError
    deps_legacy = _make_use_case_deps()

    async def cancelling_legacy_stream(_messages) -> AsyncIterator[str]:
        raise asyncio.CancelledError()
        yield ""  # pragma: no cover

    deps_legacy["llm_provider"].stream = cancelling_legacy_stream

    uc_legacy = IngestDocumentUseCase(
        document_repo=deps_legacy["doc_repo"],
        vector_store=deps_legacy["vector_store"],
        embedding_provider=deps_legacy["embedding_provider"],
        llm_provider=deps_legacy["llm_provider"],
        rag_validator=deps_legacy["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=None,
    )

    with pytest.raises(asyncio.CancelledError):
        await uc_legacy.execute(
            IngestDocumentCommand(
                file_name="cancel_legacy.txt",
                mime_type="text/plain",
                content=b"Legacy provider cancellation check.",
            )
        )

    deps_legacy["embedding_provider"].embed.assert_not_called()
    deps_legacy["vector_store"].upsert.assert_not_called()


# ---------------------------------------------------------------------------
# AC-5: 단일 부모 청크(및 빈 문서 경계) 4단계 진행률 계약 보존
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "contextual_enabled"),
    [
        (b"Single chunk document.", False),
        (b"Single chunk document.", True),
        (b"", False),
        (b"", True),
    ],
)
async def test_ac5_single_or_empty_parent_keeps_exact_four_progress_events(
    content: bytes,
    contextual_enabled: bool,
) -> None:
    """AC-5: 부모 청크가 1개 이하(단일·빈 문서)일 때 기존 4개 진행률 계약을 유지한다."""
    deps = _make_use_case_deps()

    class SimpleGateway:
        async def stream(self, _command: GatewayCallCommand) -> AsyncIterator[str]:
            yield "단일 청크 문맥"

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=contextual_enabled,
        llm_gateway=SimpleGateway(),
    )

    progress_events: list[tuple[str, int]] = []

    async def on_progress(step: str, progress: int) -> None:
        progress_events.append((step, progress))

    result = await use_case.execute(
        IngestDocumentCommand(
            file_name="single_or_empty.txt",
            mime_type="text/plain",
            content=content,
        ),
        on_progress=on_progress,
    )

    assert result.status == "processed"
    assert progress_events == [
        ("extract", 20),
        ("chunk", CHUNK_PROGRESS_START),
        ("embed", EMBED_PROGRESS_START),
        ("index", 90),
    ]


# ---------------------------------------------------------------------------
# AC-6: 다중 청크(2, 3, 40, 100청크) 단조 증가·중복 미발행·on_progress=None·취소·컨슈머 연동
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_count", [2, 100])
@pytest.mark.parametrize("contextual_enabled", [True, False])
async def test_ac6_boundary_parent_counts_emit_strictly_monotonic_unique_progress(
    parent_count: int,
    contextual_enabled: bool,
) -> None:
    """AC-6 경계: 최소 다중(2개)·초대량(100개) 청크에서 중복 없이 상한(65/85)까지 증가한다."""
    deps = _make_use_case_deps()

    class SimpleGateway:
        async def stream(self, _command: GatewayCallCommand) -> AsyncIterator[str]:
            yield "청크 요약"

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=contextual_enabled,
        llm_gateway=SimpleGateway(),
    )

    progress_events: list[tuple[str, int]] = []

    async def on_progress(step: str, progress: int) -> None:
        progress_events.append((step, progress))

    result = await use_case.execute(
        IngestDocumentCommand(
            file_name=f"doc_{parent_count}.txt",
            mime_type="text/plain",
            content=_multi_parent_content(parent_count),
        ),
        on_progress=on_progress,
    )

    assert result.status == "processed"
    assert progress_events[0] == ("extract", 20)
    assert progress_events[-1] == ("index", 90)

    values = [p for _, p in progress_events]
    assert values == sorted(values)
    assert len(values) == len(set(values))
    assert all(0 <= v <= 90 for v in values)

    chunk_values = [p for step, p in progress_events if step == "chunk"]
    embed_values = [p for step, p in progress_events if step == "embed"]

    if contextual_enabled:
        assert chunk_values[0] == CHUNK_PROGRESS_START
        assert chunk_values[-1] == CHUNK_PROGRESS_END
        assert len(chunk_values) <= (CHUNK_PROGRESS_END - CHUNK_PROGRESS_START + 1)
    else:
        assert chunk_values == [CHUNK_PROGRESS_START]

    assert embed_values[0] == EMBED_PROGRESS_START
    assert embed_values[-1] == EMBED_PROGRESS_END
    assert len(embed_values) <= (EMBED_PROGRESS_END - EMBED_PROGRESS_START + 1)

    if parent_count == 2 and contextual_enabled:
        assert progress_events == [
            ("extract", 20),
            ("chunk", 45),
            ("chunk", 55),
            ("chunk", 65),
            ("embed", 70),
            ("embed", 77),
            ("embed", 85),
            ("index", 90),
        ]


@pytest.mark.asyncio
async def test_ac6_multi_chunk_with_none_on_progress_completes_without_error() -> None:
    """AC-6 경계: 다중 청크 + contextual_embeddings_enabled=True에서 on_progress=None을 허용한다."""
    deps = _make_use_case_deps()

    class SimpleGateway:
        async def stream(self, _command: GatewayCallCommand) -> AsyncIterator[str]:
            yield "문맥 접두사"

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=SimpleGateway(),
    )

    result = await use_case.execute(
        IngestDocumentCommand(
            file_name="multi_no_progress.txt",
            mime_type="text/plain",
            content=_multi_parent_content(5),
        ),
        on_progress=None,
    )

    assert result.status == "processed"
    assert deps["embedding_provider"].embed.await_count == 5
    deps["vector_store"].upsert.assert_awaited_once()


@pytest.mark.asyncio
async def test_ac6_large_chunk_cancel_on_non_advancing_percentage_stops_immediately() -> None:
    """AC-6 경계: 대량 청크(40개)에서 진행률 미변동 첫 청크 직후 취소되면
    잔여 작업을 즉시 중단한다.
    """
    deps = _make_use_case_deps()
    cancelled = False
    stream_calls = 0

    class CancelOnFirstGateway:
        async def stream(self, _command: GatewayCallCommand) -> AsyncIterator[str]:
            nonlocal cancelled, stream_calls
            stream_calls += 1
            cancelled = True
            yield "첫 청크 요약"

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=CancelOnFirstGateway(),
    )

    progress_events: list[tuple[str, int]] = []

    async def on_progress(step: str, progress: int) -> None:
        progress_events.append((step, progress))

    with pytest.raises(IngestCancelledError):
        await use_case.execute(
            IngestDocumentCommand(
                file_name="large_cancel.txt",
                mime_type="text/plain",
                content=_multi_parent_content(40),
            ),
            on_progress=on_progress,
            is_cancelled=lambda: cancelled,
        )

    assert stream_calls == 1
    assert progress_events == [("extract", 20), ("chunk", 45)]
    deps["embedding_provider"].embed.assert_not_called()
    deps["vector_store"].upsert.assert_not_called()


@pytest.mark.asyncio
async def test_ac6_ingest_requested_consumer_relays_monotonic_multi_chunk_progress_to_redis() -> (
    None
):
    """AC-6 연동: IngestRequestedConsumer가 다중 청크 세부 진행률을
    Redis 스트림으로 단조 증가 발행한다.
    """
    deps = _make_use_case_deps()

    class SimpleGateway:
        async def stream(self, _command: GatewayCallCommand) -> AsyncIterator[str]:
            yield "컨슈머 연동 문맥"

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=SimpleGateway(),
    )

    encoded_file = base64.b64encode(_multi_parent_content(3)).decode("utf-8")
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.delete = AsyncMock()

    async def fake_redis_get(key: str):
        if key == "ai:job:job-qa-146:file":
            return encoded_file
        return None

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)

    composition = KnowledgeComposition(
        ingest_use_case=use_case,
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
    )
    consumer = IngestRequestedConsumer("localhost:9092", redis_mock, composition)

    await consumer._process(
        IngestRequestedMessage(
            job_id="job-qa-146",
            file_name="multi_consumer.txt",
            mime_type="text/plain",
        )
    )

    progress_payloads = [
        json.loads(call.args[1]["data"])
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "progress"
    ]
    assert progress_payloads == [
        {"step": "extract", "progress": 20},
        {"step": "chunk", "progress": 45},
        {"step": "chunk", "progress": 51},
        {"step": "chunk", "progress": 58},
        {"step": "chunk", "progress": 65},
        {"step": "embed", "progress": 70},
        {"step": "embed", "progress": 75},
        {"step": "embed", "progress": 80},
        {"step": "embed", "progress": 85},
        {"step": "index", "progress": 90},
    ]

    done_payloads = [
        json.loads(call.args[1]["data"])
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_payloads) == 1
    assert done_payloads[0]["documentId"] == "doc-qa-146"
    assert done_payloads[0]["chunkCount"] > 0
