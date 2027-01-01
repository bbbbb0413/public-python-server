"""SPEC-150 QA 수용 기준 검증 테스트.

지식베이스 문서 재시도 클라이언트 단절 취소 연동, Contextual Prefix 스트림 취소 및
임베딩 직후 취소 감지, 그리고 LlmGatewayService -> FallbackService -> LangChainLlmProvider
3계층 스트림 aclose() 정리 체인의 수용 기준과 경계·실패·종단 연동 경로를 검증한다.
"""

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, Request
from httpx import ASGITransport, AsyncClient

import ai_service.knowledge.application.ingest_document_use_case as ingest_module
from ai_service.core.config import Settings
from ai_service.knowledge.application.ingest_document_use_case import (
    IngestCancelledError,
    IngestDocumentUseCase,
)
from ai_service.knowledge.dependencies import (
    get_document_repository,
    get_ingest_use_case,
)
from ai_service.knowledge.infrastructure.messaging.ingest_requested_consumer import (
    IngestRequestedConsumer,
)
from ai_service.knowledge.knowledge_composition import KnowledgeComposition
from ai_service.knowledge.repository import DocumentRepository, QdrantVectorAdapter
from ai_service.knowledge.router import retry_document_ingest
from ai_service.knowledge.schemas import Document, IngestDocumentCommand
from ai_service.llm_gateway.application.cost_tracking_service import CostTrackingService
from ai_service.llm_gateway.application.fallback_service import (
    AllFallbacksFailedError,
    FallbackService,
    PartialStreamFailedError,
    StreamChunk,
)
from ai_service.llm_gateway.application.langsmith_tracing_service import LlmRunParams
from ai_service.llm_gateway.application.llm_gateway_service import LlmGatewayService
from ai_service.llm_gateway.application.llm_routing_service import LlmRoutingService
from ai_service.llm_gateway.infrastructure.providers.langchain_provider import (
    LangChainLlmProvider,
)
from ai_service.llm_gateway.schemas import GatewayCallCommand, LlmMessage, LlmOptions
from ai_service.main import app
from ai_service.rag.application.cancellation import collect_stream_with_cancel
from ai_service.rag.schemas import GuardrailVerdict
from tests.unit.llm_gateway.fakes import FakeCircuitBreaker, FakeLlmCostLogRepository


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


def _make_use_case_deps(
    existing_doc: Document | None = None,
) -> dict[str, MagicMock]:
    doc_repo = MagicMock(spec=DocumentRepository)
    doc_repo.find_by_id = AsyncMock(return_value=existing_doc)
    doc_repo.persist = AsyncMock(
        side_effect=lambda doc: Document(
            id="doc-qa-150",
            file_name=doc.file_name,
            mime_type=doc.mime_type,
            chunk_count=doc.chunk_count,
            status=doc.status,
            created_at=doc.created_at,
        )
    )
    doc_repo.save_original_file = AsyncMock()
    doc_repo.update = AsyncMock(side_effect=lambda doc: doc)

    vector_store = MagicMock(spec=QdrantVectorAdapter)
    vector_store.find_point_ids_by_document_id = AsyncMock(return_value=["pt-old-1"])
    vector_store.upsert = AsyncMock()
    vector_store.delete_points_by_ids = AsyncMock()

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


def _build_gateway_stack(
    model_factory: object,
    *,
    primary_model: str = "model-a",
    fallback_chain: str = "",
    langsmith_tracing: object | None = None,
) -> tuple[LlmGatewayService, FakeCircuitBreaker, FakeLlmCostLogRepository]:
    provider = LangChainLlmProvider(model_factory)  # type: ignore[arg-type]
    breaker = FakeCircuitBreaker()
    fallback = FallbackService(provider, breaker)
    cost_repo = FakeLlmCostLogRepository()
    cost_tracking = CostTrackingService(cost_repo, {})
    routing = LlmRoutingService(
        Settings(
            llm_provider="ollama",
            ollama_model=primary_model,
            llm_fallback_chain=fallback_chain,
        )
    )
    gateway = LlmGatewayService(
        fallback,
        cost_tracking,
        routing,
        langsmith_tracing=langsmith_tracing,  # type: ignore[arg-type]
    )
    return gateway, breaker, cost_repo


# ---------------------------------------------------------------------------
# AC 1: POST /knowledge/documents/{document_id}/retry 정상 연결 및 콜백 전달
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qa_ac1_retry_route_passes_working_cancel_callback_and_clean_openapi() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    existing_doc = Document(
        id="doc-ac1-1",
        file_name="guide.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    processed_doc = existing_doc.mark_processed(2)
    repo_mock.find_by_id = AsyncMock(return_value=existing_doc)
    repo_mock.get_original_file = AsyncMock(
        return_value=(b"normal retry body", "guide.txt", "text/plain")
    )

    observed_cancel_result: list[bool] = []

    async def fake_execute(command: IngestDocumentCommand, *, is_cancelled=None) -> Document:
        assert callable(is_cancelled)
        observed_cancel_result.append(await is_cancelled())
        return processed_doc

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock(side_effect=fake_execute)

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-ac1-1/retry")
        openapi_response = await client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["status"] == "processed"
    assert response.json()["chunkCount"] == 2
    assert observed_cancel_result == [False]

    # FastAPI가 Request 매개변수를 query/body 스키마에 노출하지 않았는지 검증
    assert openapi_response.status_code == 200
    retry_op = openapi_response.json()["paths"]["/knowledge/documents/{document_id}/retry"]["post"]
    param_names = [param["name"] for param in retry_op.get("parameters", [])]
    assert "document_id" in param_names
    assert "request" not in param_names
    assert "requestBody" not in retry_op


@pytest.mark.asyncio
async def test_qa_ac1_transient_is_disconnected_error_does_not_latch_or_abort_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing_doc = Document(
        id="doc-ac1-err",
        file_name="resilient.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    deps = _make_use_case_deps(existing_doc=existing_doc)
    deps["doc_repo"].get_original_file = AsyncMock(
        return_value=(b"resilient body content", "resilient.txt", "text/plain")
    )
    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
    )

    calls = 0

    async def flaky_is_disconnected(self: Request) -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient ASGI receive error")
        return False

    monkeypatch.setattr(Request, "is_disconnected", flaky_is_disconnected)
    app.dependency_overrides[get_document_repository] = lambda: deps["doc_repo"]
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-ac1-err/retry")

    assert response.status_code == 200
    assert response.json()["status"] == "processed"
    assert calls >= 2


# ---------------------------------------------------------------------------
# AC 2: 클라이언트 단절 시 HTTP 499, 상태 보존 및 3계층 LLM 스트림 종단 정리
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_message", "expected_detail"),
    [
        ("사용자 요청으로 중단됨", "사용자 요청으로 중단됨"),
        ("", "문서 인제스트가 취소되었습니다."),
    ],
)
async def test_qa_ac2_retry_maps_ingest_cancelled_error_detail_to_http_499(
    raw_message: str,
    expected_detail: str,
) -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    existing_doc = Document(
        id="doc-ac2-msg",
        file_name="msg.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    repo_mock.find_by_id = AsyncMock(return_value=existing_doc)
    repo_mock.get_original_file = AsyncMock(
        return_value=(b"body", "msg.txt", "text/plain")
    )
    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock(side_effect=IngestCancelledError(raw_message))

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-ac2-msg/retry")

    assert response.status_code == 499
    assert response.json()["detail"] == expected_detail


@pytest.mark.asyncio
async def test_qa_ac2_retry_disconnect_on_failed_doc_marks_failed_and_returns_499(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing_doc = Document(
        id="doc-ac2-failed",
        file_name="failed.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    deps = _make_use_case_deps(existing_doc=existing_doc)
    deps["doc_repo"].get_original_file = AsyncMock(
        return_value=(b"failed doc body", "failed.txt", "text/plain")
    )
    llm_cache = AsyncMock()
    semantic_cache = AsyncMock()
    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
    )

    checks = 0

    async def disconnect_after_save(self: Request) -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    monkeypatch.setattr(Request, "is_disconnected", disconnect_after_save)
    app.dependency_overrides[get_document_repository] = lambda: deps["doc_repo"]
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-ac2-failed/retry")

    assert response.status_code == 499
    deps["doc_repo"].update.assert_awaited_once()
    updated = deps["doc_repo"].update.await_args.args[0]
    assert updated.status == "failed"
    assert updated.error_message == "문서 인제스트가 취소되었습니다."
    deps["vector_store"].upsert.assert_not_called()
    llm_cache.invalidate_all.assert_not_called()
    semantic_cache.invalidate_all.assert_not_called()


@pytest.mark.asyncio
async def test_qa_ac2_end_to_end_retry_disconnect_during_contextual_prefix_closes_raw_astream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP retry -> IngestDocumentUseCase -> LlmGatewayService -> FallbackService ->
    LangChainLlmProvider -> model.astream 종단 연결에서 클라이언트 단절 시
    최하위 스트림 정리, 서킷 브레이커·비용 미오염, 기존 processed 문서 보존, HTTP 499를 검증한다.
    """
    existing_doc = Document(
        id="doc-ac2-e2e",
        file_name="policy.txt",
        mime_type="text/plain",
        status="processed",
        chunk_count=7,
        created_at=datetime.now(UTC),
    )
    deps = _make_use_case_deps(existing_doc=existing_doc)
    deps["doc_repo"].get_original_file = AsyncMock(
        return_value=(b"End-to-end policy document text.", "policy.txt", "text/plain")
    )

    disconnected = False
    raw_yielded: list[str] = []
    raw_aclose_calls = 0

    class _TrackedRawStream:
        def __init__(self) -> None:
            self._tokens = ["토큰1 ", "토큰2 ", "토큰3"]
            self._idx = 0

        def __aiter__(self) -> "_TrackedRawStream":
            return self

        async def __anext__(self) -> SimpleNamespace:
            nonlocal disconnected
            if self._idx >= len(self._tokens):
                raise StopAsyncIteration
            tok = self._tokens[self._idx]
            self._idx += 1
            raw_yielded.append(tok)
            if self._idx == 1:
                disconnected = True
            return SimpleNamespace(content=tok)

        async def aclose(self) -> None:
            nonlocal raw_aclose_calls
            await asyncio.sleep(0)
            raw_aclose_calls += 1

    recorded_traces: list[LlmRunParams] = []

    class _FakeTracing:
        async def log_llm_run(self, params: LlmRunParams) -> None:
            recorded_traces.append(params)

    gateway, breaker, cost_repo = _build_gateway_stack(
        lambda _opts: SimpleNamespace(astream=lambda _m: _TrackedRawStream()),
        primary_model="primary-model",
        langsmith_tracing=_FakeTracing(),
    )

    llm_cache = AsyncMock()
    semantic_cache = AsyncMock()
    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_cache=llm_cache,
        semantic_cache=semantic_cache,
        llm_gateway=gateway,
    )

    async def fake_is_disconnected(self: Request) -> bool:
        return disconnected

    monkeypatch.setattr(Request, "is_disconnected", fake_is_disconnected)
    app.dependency_overrides[get_document_repository] = lambda: deps["doc_repo"]
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-ac2-e2e/retry")

    await gateway.wait_background_tasks()

    assert response.status_code == 499
    assert response.json()["detail"] == "문서 인제스트가 취소되었습니다."
    assert raw_yielded == ["토큰1 "]
    assert raw_aclose_calls == 1
    assert breaker.failures == []
    assert breaker.successes == []
    assert cost_repo.logs == []
    assert recorded_traces == []
    deps["embedding_provider"].embed.assert_not_called()
    deps["vector_store"].upsert.assert_not_called()
    deps["vector_store"].delete_points_by_ids.assert_not_called()
    deps["doc_repo"].update.assert_not_called()
    llm_cache.invalidate_all.assert_not_called()
    semantic_cache.invalidate_all.assert_not_called()
    assert existing_doc.status == "processed"
    assert existing_doc.chunk_count == 7


# ---------------------------------------------------------------------------
# AC 3: retry_document_ingest 3인자 직접 호출 하위 호환
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qa_ac3_direct_three_arg_and_none_calls_preserve_compat_and_499() -> None:
    existing_doc = Document(
        id="doc-ac3",
        file_name="compat.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    processed_doc = existing_doc.mark_processed(1)
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.find_by_id = AsyncMock(return_value=existing_doc)
    repo_mock.get_original_file = AsyncMock(
        return_value=(b"compat body", "compat.txt", "text/plain")
    )

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock(return_value=processed_doc)

    # 3인자 직접 호출
    out_3arg = await retry_document_ingest("doc-ac3", repo_mock, use_case_mock)
    assert out_3arg.status == "processed"
    assert use_case_mock.execute.await_args.kwargs == {"is_cancelled": None}

    # 4번째 인자 명시 None 호출 + IngestCancelledError -> HTTP 499 변환
    use_case_mock.execute = AsyncMock(side_effect=IngestCancelledError("직접 호출 취소"))
    with pytest.raises(HTTPException) as exc_info:
        await retry_document_ingest("doc-ac3", repo_mock, use_case_mock, None)  # type: ignore[arg-type]

    assert exc_info.value.status_code == 499
    assert exc_info.value.detail == "직접 호출 취소"


# ---------------------------------------------------------------------------
# AC 4: Contextual Prefix 스트림 도중 취소, 비폴백 전파 및 컨슈머 종단 연동
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qa_ac4_generate_contextual_prefix_four_arg_compat_and_async_cancel_callback() -> (
    None
):
    deps = _make_use_case_deps()

    class _SimpleGateway:
        async def stream(self, command: GatewayCallCommand) -> AsyncIterator[str]:
            yield "문맥 "
            yield "요약"

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=_SimpleGateway(),
    )

    # 기존 4인자 직접 호출 하위 호환
    prefix = await use_case._generate_contextual_prefix("doc.txt", "전체 본문", "청크", 0)
    assert prefix == "문맥 요약"

    # 비동기(async def) is_cancelled 콜백이 True를 반환하면 LLM 호출 없이 즉시 중단
    gateway_spy = MagicMock()
    gateway_spy.stream = MagicMock(side_effect=AssertionError("must not call stream"))
    use_case_cancel = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=gateway_spy,
    )

    async def async_cancelled() -> bool:
        await asyncio.sleep(0)
        return True

    with pytest.raises(IngestCancelledError):
        await use_case_cancel._generate_contextual_prefix(
            "doc.txt", "전체 본문", "청크", 0, is_cancelled=async_cancelled
        )
    gateway_spy.stream.assert_not_called()


@pytest.mark.asyncio
async def test_qa_ac4_consumer_cancel_during_contextual_prefix_closes_raw_astream() -> None:
    """비동기 Kafka 컨슈머 경로에서 Contextual Prefix 스트림 도중 Redis 취소 키가 설정되면
    최하위 model.astream.aclose()가 호출되고 publish_done({'isCancelled': True})만 발행된다.
    """
    deps = _make_use_case_deps()
    redis_cancelled = False
    raw_yielded: list[str] = []
    raw_aclose_calls = 0

    class _TrackedRawStream:
        def __init__(self) -> None:
            self._tokens = ["첫토큰 ", "둘째토큰 ", "셋째토큰"]
            self._idx = 0

        def __aiter__(self) -> "_TrackedRawStream":
            return self

        async def __anext__(self) -> SimpleNamespace:
            nonlocal redis_cancelled
            if self._idx >= len(self._tokens):
                raise StopAsyncIteration
            tok = self._tokens[self._idx]
            self._idx += 1
            raw_yielded.append(tok)
            if self._idx == 1:
                redis_cancelled = True
            return SimpleNamespace(content=tok)

        async def aclose(self) -> None:
            nonlocal raw_aclose_calls
            await asyncio.sleep(0)
            raw_aclose_calls += 1

    gateway, breaker, cost_repo = _build_gateway_stack(
        lambda _opts: SimpleNamespace(astream=lambda _m: _TrackedRawStream()),
        primary_model="primary-model",
    )
    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=gateway,
    )

    redis_mock = MagicMock()
    encoded_file = base64.b64encode(b"Consumer async contextual prefix test.").decode("ascii")

    async def fake_redis_get(key: str) -> str | None:
        if key == "job:job-ac4:cancelled":
            return "1" if redis_cancelled else None
        if key == "ai:job:job-ac4:file":
            return encoded_file
        return None

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)
    redis_mock.delete = AsyncMock()
    redis_mock.xadd = AsyncMock()

    composition = MagicMock(spec=KnowledgeComposition)
    composition.ingest_use_case = use_case
    consumer = IngestRequestedConsumer("localhost:9092", redis_mock, composition)

    payload = json.dumps(
        {
            "jobId": "job-ac4",
            "fileName": "consumer.txt",
            "mimeType": "text/plain",
        }
    ).encode("utf-8")
    await consumer._handle_record(payload)

    assert raw_yielded == ["첫토큰 "]
    assert raw_aclose_calls == 1
    assert breaker.failures == []
    assert breaker.successes == []
    assert cost_repo.logs == []
    deps["embedding_provider"].embed.assert_not_called()
    deps["vector_store"].upsert.assert_not_called()

    events = [call.args[1] for call in redis_mock.xadd.await_args_list]
    done_events = [e for e in events if e.get("type") == "done"]
    error_events = [e for e in events if e.get("type") == "error"]
    assert error_events == []
    assert len(done_events) == 1
    assert json.loads(done_events[0]["data"]) == {"isCancelled": True}
    redis_mock.delete.assert_awaited_once_with("ai:job:job-ac4:file")


@pytest.mark.asyncio
async def test_qa_ac4_asyncio_cancelled_error_mid_contextual_prefix_closes_stream_without_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    deps = _make_use_case_deps()
    stream_closed = False

    class _MidCancelStream:
        def __init__(self) -> None:
            self._step = 0

        def __aiter__(self) -> "_MidCancelStream":
            return self

        async def __anext__(self) -> str:
            if self._step == 0:
                self._step = 1
                return "첫토큰"
            raise asyncio.CancelledError()

        async def aclose(self) -> None:
            nonlocal stream_closed
            stream_closed = True

    gateway = MagicMock()
    gateway.stream = MagicMock(return_value=_MidCancelStream())
    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=True,
        llm_gateway=gateway,
    )

    with caplog.at_level(logging.WARNING), pytest.raises(asyncio.CancelledError):
        await use_case.execute(
            IngestDocumentCommand(
                file_name="cancelled.txt",
                mime_type="text/plain",
                content=b"Single chunk content.",
            )
        )

    assert stream_closed is True
    assert not any("parent_anchor" in rec.getMessage() for rec in caplog.records)
    deps["embedding_provider"].embed.assert_not_called()
    deps["vector_store"].upsert.assert_not_called()


# ---------------------------------------------------------------------------
# AC 5: embedding_provider.embed 반환 직후 취소 감지 (단일 청크 및 재색인 경계)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("was_processed", [False, True])
async def test_qa_ac5_single_chunk_cancels_immediately_after_embed_without_upsert_or_index_progress(
    monkeypatch: pytest.MonkeyPatch,
    was_processed: bool,
) -> None:
    existing_doc = (
        Document(
            id="doc-ac5-single",
            file_name="single.txt",
            mime_type="text/plain",
            status="processed",
            chunk_count=3,
            created_at=datetime.now(UTC),
        )
        if was_processed
        else None
    )
    deps = _make_use_case_deps(existing_doc=existing_doc)

    cancelled = False

    async def embed_then_cancel(texts: list[str]) -> list[list[float]]:
        nonlocal cancelled
        cancelled = True
        return [[0.5, 0.6, 0.7] for _ in texts]

    deps["embedding_provider"].embed = AsyncMock(side_effect=embed_then_cancel)
    chunk_of_spy = MagicMock(side_effect=AssertionError("Chunk.of must not run after cancel"))
    monkeypatch.setattr(ingest_module.Chunk, "of", chunk_of_spy)

    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=None,
        rag_validator=deps["rag_validator"],
    )

    progress_events: list[tuple[str, int]] = []

    async def on_progress(step: str, progress: int) -> None:
        progress_events.append((step, progress))

    with pytest.raises(IngestCancelledError):
        await use_case.execute(
            IngestDocumentCommand(
                document_id="doc-ac5-single" if was_processed else None,
                file_name="single.txt",
                mime_type="text/plain",
                content=b"Single short paragraph.",
            ),
            on_progress=on_progress,
            is_cancelled=lambda: cancelled,
        )

    assert deps["embedding_provider"].embed.await_count == 1
    chunk_of_spy.assert_not_called()
    assert progress_events == [("extract", 20), ("chunk", 45), ("embed", 70)]
    deps["vector_store"].find_point_ids_by_document_id.assert_not_called()
    deps["vector_store"].upsert.assert_not_called()
    if was_processed:
        deps["doc_repo"].update.assert_not_called()
    else:
        deps["doc_repo"].update.assert_awaited_once()
        assert deps["doc_repo"].update.await_args.args[0].status == "failed"


# ---------------------------------------------------------------------------
# AC 6: 3계층 LLM 스트림 조기 종료 / 폴백 후 조기 종료 / CancelledError / RAG 연동
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qa_ac6_three_layer_early_aclose_after_fallback_closes_both_streams_cleanly() -> (
    None
):
    """1번 모델 초기 실패 후 2번 모델 스트리밍 중 조기 aclose() 시,
    두 모델의 원시 astream.aclose()가 모두 1회씩 호출되고 2번 모델에 대해
    record_failure/record_success 및 비용·트레이싱이 기록되지 않음을 검증한다.
    """
    aclose_by_model: dict[str, int] = {"model-a": 0, "model-b": 0}
    yielded_b: list[str] = []

    class _FailingFirstRawStream:
        def __aiter__(self) -> "_FailingFirstRawStream":
            return self

        async def __anext__(self) -> SimpleNamespace:
            raise ConnectionError("model-a down")

        async def aclose(self) -> None:
            await asyncio.sleep(0)
            aclose_by_model["model-a"] += 1

    class _SlowSecondRawStream:
        def __init__(self) -> None:
            self._tokens = ["b1", "b2", "b3"]
            self._idx = 0

        def __aiter__(self) -> "_SlowSecondRawStream":
            return self

        async def __anext__(self) -> SimpleNamespace:
            if self._idx >= len(self._tokens):
                raise StopAsyncIteration
            tok = self._tokens[self._idx]
            self._idx += 1
            yielded_b.append(tok)
            return SimpleNamespace(content=tok)

        async def aclose(self) -> None:
            await asyncio.sleep(0)
            aclose_by_model["model-b"] += 1

    def model_factory(options: LlmOptions | None) -> SimpleNamespace:
        model_name = options.model if options else "model-a"
        if model_name == "model-a":
            return SimpleNamespace(astream=lambda _m: _FailingFirstRawStream())
        return SimpleNamespace(astream=lambda _m: _SlowSecondRawStream())

    recorded_traces: list[LlmRunParams] = []

    class _FakeTracing:
        async def log_llm_run(self, params: LlmRunParams) -> None:
            recorded_traces.append(params)

    gateway, breaker, cost_repo = _build_gateway_stack(
        model_factory,
        primary_model="model-a",
        fallback_chain="model-b",
        langsmith_tracing=_FakeTracing(),
    )

    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="질문")],
        feature="qa",
        tenant="default",
    )
    stream = gateway.stream(command)
    first_token = await anext(stream)
    await stream.aclose()  # type: ignore[attr-defined]
    await gateway.wait_background_tasks()

    assert first_token == "b1"
    assert yielded_b == ["b1"]
    assert aclose_by_model == {"model-a": 1, "model-b": 1}
    assert breaker.failures == ["model-a"]
    assert breaker.successes == []
    assert cost_repo.logs == []
    assert recorded_traces == []


@pytest.mark.asyncio
async def test_qa_ac6_three_layer_cancelled_error_closes_raw_astream_cleanly() -> None:
    raw_aclose_calls = 0

    class _CancellingRawStream:
        def __init__(self) -> None:
            self._step = 0

        def __aiter__(self) -> "_CancellingRawStream":
            return self

        async def __anext__(self) -> SimpleNamespace:
            if self._step == 0:
                self._step = 1
                return SimpleNamespace(content="토큰")
            raise asyncio.CancelledError()

        async def aclose(self) -> None:
            nonlocal raw_aclose_calls
            await asyncio.sleep(0)
            raw_aclose_calls += 1

    gateway, breaker, cost_repo = _build_gateway_stack(
        lambda _opts: SimpleNamespace(astream=lambda _m: _CancellingRawStream()),
        primary_model="model-a",
    )
    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="질문")],
        feature="qa",
        tenant="default",
    )

    received: list[str] = []
    with pytest.raises(asyncio.CancelledError):
        async for token in gateway.stream(command):
            received.append(token)

    assert received == ["토큰"]
    assert raw_aclose_calls == 1
    assert breaker.failures == []
    assert breaker.successes == []
    assert cost_repo.logs == []


@pytest.mark.asyncio
async def test_qa_ac6_rag_collect_stream_with_cancel_closes_raw_astream_through_three_layers() -> (
    None
):
    cancelled = False
    raw_yielded: list[str] = []
    raw_aclose_calls = 0

    class _TrackedRawStream:
        def __init__(self) -> None:
            self._tokens = ["r1", "r2", "r3"]
            self._idx = 0

        def __aiter__(self) -> "_TrackedRawStream":
            return self

        async def __anext__(self) -> SimpleNamespace:
            nonlocal cancelled
            if self._idx >= len(self._tokens):
                raise StopAsyncIteration
            tok = self._tokens[self._idx]
            self._idx += 1
            raw_yielded.append(tok)
            if self._idx == 1:
                cancelled = True
            return SimpleNamespace(content=tok)

        async def aclose(self) -> None:
            nonlocal raw_aclose_calls
            await asyncio.sleep(0)
            raw_aclose_calls += 1

    gateway, breaker, cost_repo = _build_gateway_stack(
        lambda _opts: SimpleNamespace(astream=lambda _m: _TrackedRawStream()),
        primary_model="model-a",
    )
    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="질문")],
        feature="rag-hyde",
        tenant="default",
    )

    text, was_cancelled = await collect_stream_with_cancel(
        gateway.stream(command),
        is_cancelled=lambda: cancelled,
        context="QaAcceptance",
    )

    assert text == ""
    assert was_cancelled is True
    assert raw_yielded == ["r1"]
    assert raw_aclose_calls == 1
    assert breaker.failures == []
    assert breaker.successes == []
    assert cost_repo.logs == []


# ---------------------------------------------------------------------------
# AC 7: aclose 부재·비호출 가능·동기 aclose 및 예외 격리 / CancelledError 전파
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qa_ac7_fallback_isolates_aclose_error_during_model_failover_and_all_fail(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _FailAndBadAcloseStream:
        def __init__(self, error: Exception) -> None:
            self._error = error

        def __aiter__(self) -> "_FailAndBadAcloseStream":
            return self

        async def __anext__(self) -> str:
            raise self._error

        async def aclose(self) -> None:
            raise RuntimeError("socket already closed")

    class _OkSyncAcloseStream:
        def __init__(self) -> None:
            self._done = False
            self.closed = False

        def __aiter__(self) -> "_OkSyncAcloseStream":
            return self

        async def __anext__(self) -> str:
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return "recovered"

        def aclose(self) -> None:
            self.closed = True

    sync_stream = _OkSyncAcloseStream()

    class _MixedProvider:
        def stream(
            self, messages: list[LlmMessage], options: LlmOptions | None = None
        ) -> object:
            if options and options.model == "model-a":
                return _FailAndBadAcloseStream(ConnectionError("model-a failed"))
            return sync_stream

    breaker = FakeCircuitBreaker()
    fallback = FallbackService(_MixedProvider(), breaker)
    messages = [LlmMessage(role="user", content="hi")]

    with caplog.at_level(logging.WARNING):
        chunks = [
            (c.model, c.token)
            async for c in fallback.stream_with_fallback(messages, ["model-a", "model-b"])
        ]

    assert chunks == [("model-b", "recovered")]
    assert sync_stream.closed is True
    assert breaker.failures == ["model-a"]
    assert breaker.successes == ["model-b"]
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # 모든 모델 실패 + 각 스트림 aclose() 실패 시에도 AllFallbacksFailedError 보존
    class _AllFailProvider:
        def stream(
            self, messages: list[LlmMessage], options: LlmOptions | None = None
        ) -> _FailAndBadAcloseStream:
            return _FailAndBadAcloseStream(ConnectionError("upstream down"))

    caplog.clear()
    fallback_all_fail = FallbackService(_AllFailProvider(), FakeCircuitBreaker())
    with caplog.at_level(logging.WARNING), pytest.raises(AllFallbacksFailedError) as exc_info:
        _ = [
            c
            async for c in fallback_all_fail.stream_with_fallback(
                messages, ["model-a", "model-b"]
            )
        ]

    assert exc_info.value.attempted == ["model-a", "model-b"]
    assert len([rec for rec in caplog.records if rec.levelno == logging.WARNING]) >= 2


@pytest.mark.asyncio
async def test_qa_ac7_langchain_provider_preserves_stream_error_and_skips_non_callable_aclose(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream_error = ConnectionError("provider connection reset")

    class _StreamErrorAndAcloseError:
        def __aiter__(self) -> "_StreamErrorAndAcloseError":
            return self

        async def __anext__(self) -> SimpleNamespace:
            raise stream_error

        async def aclose(self) -> None:
            raise RuntimeError("socket already closed")

    provider = LangChainLlmProvider(
        lambda _opts: SimpleNamespace(astream=lambda _m: _StreamErrorAndAcloseError())  # type: ignore[arg-type,return-value]
    )
    messages = [LlmMessage(role="user", content="hi")]

    with caplog.at_level(logging.WARNING), pytest.raises(ConnectionError) as exc_info:
        _ = [t async for t in provider.stream(messages)]

    assert exc_info.value is stream_error
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # aclose 속성이 None/문자열처럼 callable이 아닌 경우도 안전하게 건너뜀
    class _NonCallableAcloseStream:
        aclose = "not-callable"

        def __init__(self) -> None:
            self._done = False

        def __aiter__(self) -> "_NonCallableAcloseStream":
            return self

        async def __anext__(self) -> SimpleNamespace:
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return SimpleNamespace(content="safe")

    provider_non_callable = LangChainLlmProvider(
        lambda _opts: SimpleNamespace(astream=lambda _m: _NonCallableAcloseStream())  # type: ignore[arg-type,return-value]
    )
    assert [t async for t in provider_non_callable.stream(messages)] == ["safe"]


@pytest.mark.asyncio
async def test_qa_ac7_llm_gateway_propagates_aclose_cancelled_and_skips_none_aclose() -> None:
    class _CancelledAcloseIterator:
        def __init__(self) -> None:
            self._done = False

        def __aiter__(self) -> "_CancelledAcloseIterator":
            return self

        async def __anext__(self) -> StreamChunk:
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return StreamChunk(model="primary", token="ok", attempted=("primary",))

        async def aclose(self) -> None:
            raise asyncio.CancelledError()

    class _CancelledAcloseFallback:
        def stream_with_fallback(
            self,
            messages: list[LlmMessage],
            chain: Sequence[str],
            options: LlmOptions | None = None,
        ) -> _CancelledAcloseIterator:
            return _CancelledAcloseIterator()

    routing = LlmRoutingService(Settings(llm_provider="ollama", ollama_model="primary"))
    cost_repo = FakeLlmCostLogRepository()
    gateway_cancel = LlmGatewayService(
        _CancelledAcloseFallback(),  # type: ignore[arg-type]
        CostTrackingService(cost_repo, {}),
        routing,
    )
    command = GatewayCallCommand(
        messages=[LlmMessage(role="user", content="hi")],
        feature="qa",
        tenant="default",
    )

    with pytest.raises(asyncio.CancelledError):
        _ = [t async for t in gateway_cancel.stream(command)]
    assert cost_repo.logs == []

    # aclose 속성이 None인 폴백 이터레이터 + PartialStreamFailedError 보존 검증
    cause = RuntimeError("mid-stream broken")

    class _NoneAclosePartialErrorIterator:
        aclose = None

        def __init__(self) -> None:
            self._step = 0

        def __aiter__(self) -> "_NoneAclosePartialErrorIterator":
            return self

        async def __anext__(self) -> StreamChunk:
            if self._step == 0:
                self._step = 1
                return StreamChunk(model="primary", token="part", attempted=("primary",))
            raise PartialStreamFailedError("primary", ["primary"], cause=cause)

    class _NoneAcloseFallback:
        def stream_with_fallback(
            self,
            messages: list[LlmMessage],
            chain: Sequence[str],
            options: LlmOptions | None = None,
        ) -> _NoneAclosePartialErrorIterator:
            return _NoneAclosePartialErrorIterator()

    gateway_partial = LlmGatewayService(
        _NoneAcloseFallback(),  # type: ignore[arg-type]
        CostTrackingService(FakeLlmCostLogRepository(), {}),
        routing,
    )
    with pytest.raises(PartialStreamFailedError) as exc_info:
        _ = [t async for t in gateway_partial.stream(command)]
    assert exc_info.value.cause is cause
