from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from bson import ObjectId
from fastapi import Request
from httpx import ASGITransport, AsyncClient

from ai_service.core.config import Settings, get_settings
from ai_service.knowledge.application.ingest_document_use_case import (
    IngestCancelledError,
    IngestDocumentUseCase,
)
from ai_service.knowledge.dependencies import (
    get_document_repository,
    get_ingest_use_case,
    get_llm_cache,
    get_semantic_cache,
    get_vector_store,
)
from ai_service.knowledge.repository import DocumentRepository, QdrantVectorAdapter
from ai_service.knowledge.router import build_content_disposition, retry_document_ingest
from ai_service.knowledge.schemas import Document, IngestDocumentCommand
from ai_service.main import app
from ai_service.rag.schemas import GuardrailVerdict


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_retry_document_ingest_success() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    existing_doc = Document(
        id="doc-failed-1",
        file_name="sample.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    repo_mock.find_by_id = AsyncMock(return_value=existing_doc)
    repo_mock.get_original_file = AsyncMock(
        return_value=(b"sample content", "sample.txt", "text/plain")
    )

    processed_doc = Document(
        id="doc-failed-1",
        file_name="sample.txt",
        mime_type="text/plain",
        status="processed",
        chunk_count=3,
        created_at=existing_doc.created_at,
    )
    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock(return_value=processed_doc)

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-failed-1/retry")

    assert response.status_code == 200
    data = response.json()
    assert data["id"] == "doc-failed-1"
    assert data["fileName"] == "sample.txt"
    assert data["mimeType"] == "text/plain"
    assert data["status"] == "processed"
    assert data["chunkCount"] == 3

    repo_mock.find_by_id.assert_awaited_once_with("doc-failed-1")
    repo_mock.get_original_file.assert_awaited_once_with("doc-failed-1")
    use_case_mock.execute.assert_awaited_once()
    execute_call = use_case_mock.execute.await_args
    assert execute_call is not None
    assert execute_call.args == (
        IngestDocumentCommand(
            document_id="doc-failed-1",
            file_name="sample.txt",
            mime_type="text/plain",
            content=b"sample content",
        ),
    )
    assert callable(execute_call.kwargs.get("is_cancelled"))


@pytest.mark.asyncio
async def test_retry_document_ingest_returns_499_when_cancelled() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    existing_doc = Document(
        id="doc-cancel-1",
        file_name="sample.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    repo_mock.find_by_id = AsyncMock(return_value=existing_doc)
    repo_mock.get_original_file = AsyncMock(
        return_value=(b"sample content", "sample.txt", "text/plain")
    )

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock(side_effect=IngestCancelledError(""))

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-cancel-1/retry")

    assert response.status_code == 499
    assert response.json()["detail"] == "문서 인제스트가 취소되었습니다."


@pytest.mark.asyncio
async def test_retry_document_ingest_disconnect_stops_real_use_case_and_preserves_processed_doc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing_doc = Document(
        id="doc-processed-1",
        file_name="manual.txt",
        mime_type="text/plain",
        status="processed",
        chunk_count=5,
        created_at=datetime.now(UTC),
    )
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.find_by_id = AsyncMock(return_value=existing_doc)
    repo_mock.get_original_file = AsyncMock(
        return_value=(b"processed document body", "manual.txt", "text/plain")
    )
    repo_mock.save_original_file = AsyncMock()
    repo_mock.update = AsyncMock()

    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.find_point_ids_by_document_id = AsyncMock(return_value=["pt-1"])
    vector_store_mock.upsert = AsyncMock()
    vector_store_mock.delete_points_by_ids = AsyncMock()

    embedding_provider = MagicMock()
    embedding_provider.embed = AsyncMock()

    rag_validator = MagicMock()
    rag_validator.inspect_input = MagicMock(return_value=GuardrailVerdict.allow())

    use_case = IngestDocumentUseCase(
        document_repo=repo_mock,
        vector_store=vector_store_mock,
        embedding_provider=embedding_provider,
        llm_provider=None,
        rag_validator=rag_validator,
    )

    disconnect_checks = 0

    async def fake_is_disconnected(self: Request) -> bool:
        nonlocal disconnect_checks
        disconnect_checks += 1
        return disconnect_checks >= 2

    monkeypatch.setattr(Request, "is_disconnected", fake_is_disconnected)

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-processed-1/retry")

    assert response.status_code == 499
    assert response.json()["detail"] == "문서 인제스트가 취소되었습니다."
    assert disconnect_checks == 2
    embedding_provider.embed.assert_not_called()
    vector_store_mock.upsert.assert_not_called()
    vector_store_mock.delete_points_by_ids.assert_not_called()
    repo_mock.update.assert_not_called()
    assert existing_doc.status == "processed"
    assert existing_doc.chunk_count == 5


@pytest.mark.asyncio
async def test_retry_document_ingest_latches_disconnect_callback() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    existing_doc = Document(
        id="doc-latch-1",
        file_name="latch.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    repo_mock.find_by_id = AsyncMock(return_value=existing_doc)
    repo_mock.get_original_file = AsyncMock(
        return_value=(b"latch content", "latch.txt", "text/plain")
    )

    disconnect_calls = 0

    class _FakeRequest:
        async def is_disconnected(self) -> bool:
            nonlocal disconnect_calls
            disconnect_calls += 1
            return disconnect_calls >= 2

    processed_doc = existing_doc.mark_processed(1)
    observed: list[bool] = []

    async def fake_execute(
        command: IngestDocumentCommand, *, is_cancelled=None
    ) -> Document:
        assert callable(is_cancelled)
        observed.append(await is_cancelled())
        observed.append(await is_cancelled())
        observed.append(await is_cancelled())
        return processed_doc

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock(side_effect=fake_execute)

    result = await retry_document_ingest(
        "doc-latch-1", repo_mock, use_case_mock, _FakeRequest()  # type: ignore[arg-type]
    )

    assert result.id == "doc-latch-1"
    assert observed == [False, True, True]
    assert disconnect_calls == 2


@pytest.mark.asyncio
async def test_retry_document_ingest_direct_three_arg_call_passes_none_is_cancelled() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    existing_doc = Document(
        id="doc-direct-1",
        file_name="direct.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    processed_doc = existing_doc.mark_processed(2)
    repo_mock.find_by_id = AsyncMock(return_value=existing_doc)
    repo_mock.get_original_file = AsyncMock(
        return_value=(b"direct call body", "direct.txt", "text/plain")
    )

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock(return_value=processed_doc)

    result = await retry_document_ingest("doc-direct-1", repo_mock, use_case_mock)

    assert result.id == "doc-direct-1"
    assert result.status == "processed"
    use_case_mock.execute.assert_awaited_once_with(
        IngestDocumentCommand(
            document_id="doc-direct-1",
            file_name="direct.txt",
            mime_type="text/plain",
            content=b"direct call body",
        ),
        is_cancelled=None,
    )


@pytest.mark.asyncio
async def test_retry_document_ingest_not_found_when_doc_missing() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.find_by_id = AsyncMock(return_value=None)
    use_case_mock = MagicMock(spec=IngestDocumentUseCase)

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-not-found/retry")

    assert response.status_code == 404
    repo_mock.find_by_id.assert_awaited_once_with("doc-not-found")
    use_case_mock.execute.assert_not_called()


@pytest.mark.asyncio
async def test_retry_document_ingest_not_found_with_real_repo_when_id_invalid() -> None:
    repo = DocumentRepository.__new__(DocumentRepository)
    repo._collection = MagicMock()
    repo._collection.find_one = AsyncMock(return_value=None)
    mock_gridfs = MagicMock()
    repo._gridfs = mock_gridfs

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)

    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-not-found/retry")

    assert response.status_code == 404
    assert response.json()["detail"] == "문서를 찾을 수 없습니다: doc-not-found"
    use_case_mock.execute.assert_not_called()


@pytest.mark.asyncio
async def test_retry_document_ingest_not_found_when_original_file_missing() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    existing_doc = Document(
        id="doc-no-file",
        file_name="sample.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    repo_mock.find_by_id = AsyncMock(return_value=existing_doc)
    repo_mock.get_original_file = AsyncMock(return_value=None)
    use_case_mock = MagicMock(spec=IngestDocumentUseCase)

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-no-file/retry")

    assert response.status_code == 404
    repo_mock.find_by_id.assert_awaited_once_with("doc-no-file")
    repo_mock.get_original_file.assert_awaited_once_with("doc-no-file")
    use_case_mock.execute.assert_not_called()


@pytest.mark.asyncio
async def test_retry_document_ingest_server_error_when_use_case_fails() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    existing_doc = Document(
        id="doc-failed-1",
        file_name="sample.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    repo_mock.find_by_id = AsyncMock(return_value=existing_doc)
    repo_mock.get_original_file = AsyncMock(
        return_value=(b"sample content", "sample.txt", "text/plain")
    )

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock(side_effect=RuntimeError("Embedding model timeout"))

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case_mock

    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/knowledge/documents/doc-failed-1/retry")

    assert response.status_code == 500


@pytest.mark.asyncio
async def test_retry_document_ingest_auth_with_admin_key() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    existing_doc = Document(
        id="doc-failed-1",
        file_name="sample.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
    )
    repo_mock.find_by_id = AsyncMock(return_value=existing_doc)
    repo_mock.get_original_file = AsyncMock(
        return_value=(b"sample content", "sample.txt", "text/plain")
    )

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock(return_value=existing_doc)

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case_mock
    app.dependency_overrides[get_settings] = lambda: Settings(admin_api_key="secret-key")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res_no_key = await client.post("/knowledge/documents/doc-failed-1/retry")
        assert res_no_key.status_code == 401

        res_invalid_key = await client.post(
            "/knowledge/documents/doc-failed-1/retry",
            headers={"x-admin-key": "wrong-key"},
        )
        assert res_invalid_key.status_code == 401

        res_valid_key = await client.post(
            "/knowledge/documents/doc-failed-1/retry",
            headers={"x-admin-key": "secret-key"},
        )
        assert res_valid_key.status_code == 200


@pytest.mark.asyncio
async def test_list_and_get_documents_includes_error_message() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    failed_doc = Document(
        id="doc-failed-1",
        file_name="bad.pdf",
        mime_type="application/pdf",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
        error_message="인제스트 차단: 시스템 프롬프트 유출 시도",
    )
    repo_mock.find_all = AsyncMock(return_value=[failed_doc])
    repo_mock.find_by_id = AsyncMock(return_value=failed_doc)

    app.dependency_overrides[get_document_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # GET /knowledge/documents
        list_res = await client.get("/knowledge/documents")
        assert list_res.status_code == 200
        items = list_res.json()
        assert len(items) == 1
        assert items[0]["id"] == "doc-failed-1"
        assert items[0]["errorMessage"] == "인제스트 차단: 시스템 프롬프트 유출 시도"

        # GET /knowledge/documents/{id}
        get_res = await client.get("/knowledge/documents/doc-failed-1")
        assert get_res.status_code == 200
        data = get_res.json()
        assert data["id"] == "doc-failed-1"
        assert data["errorMessage"] == "인제스트 차단: 시스템 프롬프트 유출 시도"


@pytest.mark.asyncio
async def test_retry_document_ingest_success_clears_error_message_and_updates_status() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    failed_doc = Document(
        id="doc-retry-success",
        file_name="sample.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
        error_message="임베딩 생성 타임아웃",
    )
    processed_doc = failed_doc.mark_processed(3)

    repo_mock.find_by_id = AsyncMock(return_value=failed_doc)
    repo_mock.get_original_file = AsyncMock(
        return_value=(b"sample content", "sample.txt", "text/plain")
    )
    repo_mock.find_all = AsyncMock(return_value=[processed_doc])

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock(return_value=processed_doc)

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_ingest_use_case] = lambda: use_case_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # POST /knowledge/documents/{id}/retry
        retry_res = await client.post("/knowledge/documents/doc-retry-success/retry")
        assert retry_res.status_code == 200
        retry_data = retry_res.json()
        assert retry_data["id"] == "doc-retry-success"
        assert retry_data["status"] == "processed"
        assert retry_data["chunkCount"] == 3
        assert retry_data["errorMessage"] is None

        # GET /knowledge/documents
        list_res = await client.get("/knowledge/documents")
        assert list_res.status_code == 200
        items = list_res.json()
        assert len(items) == 1
        assert items[0]["id"] == "doc-retry-success"
        assert items[0]["status"] == "processed"
        assert items[0]["errorMessage"] is None


@pytest.mark.asyncio
async def test_list_and_get_legacy_failed_documents_without_error_message() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    legacy_failed_doc = Document(
        id="doc-legacy-1",
        file_name="legacy.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
        error_message=None,
    )
    repo_mock.find_all = AsyncMock(return_value=[legacy_failed_doc])
    repo_mock.find_by_id = AsyncMock(return_value=legacy_failed_doc)

    app.dependency_overrides[get_document_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # GET /knowledge/documents
        list_res = await client.get("/knowledge/documents")
        assert list_res.status_code == 200
        items = list_res.json()
        assert len(items) == 1
        assert items[0]["id"] == "doc-legacy-1"
        assert items[0]["status"] == "failed"
        assert items[0]["errorMessage"] is None

        # GET /knowledge/documents/{id}
        get_res = await client.get("/knowledge/documents/doc-legacy-1")
        assert get_res.status_code == 200
        data = get_res.json()
        assert data["id"] == "doc-legacy-1"
        assert data["status"] == "failed"
        assert data["errorMessage"] is None


@pytest.mark.asyncio
async def test_delete_document_invalidates_llm_cache() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.remove = AsyncMock()
    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()
    llm_cache_mock = AsyncMock()
    llm_cache_mock.invalidate_all.return_value = 4

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock
    app.dependency_overrides[get_llm_cache] = lambda: llm_cache_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/knowledge/documents/doc-del-1")

    assert response.status_code == 204
    vector_store_mock.delete_by_document_id.assert_awaited_once_with("doc-del-1")
    repo_mock.remove.assert_awaited_once_with("doc-del-1")
    llm_cache_mock.invalidate_all.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_document_isolates_llm_cache_invalidation_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.remove = AsyncMock()
    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()
    llm_cache_mock = AsyncMock()
    llm_cache_mock.invalidate_all.side_effect = ConnectionError("Redis timeout")

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock
    app.dependency_overrides[get_llm_cache] = lambda: llm_cache_mock

    transport = ASGITransport(app=app)
    with caplog.at_level("WARNING"):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.delete("/knowledge/documents/doc-del-err")

    assert response.status_code == 204
    vector_store_mock.delete_by_document_id.assert_awaited_once_with("doc-del-err")
    repo_mock.remove.assert_awaited_once_with("doc-del-err")
    llm_cache_mock.invalidate_all.assert_awaited_once()
    assert any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
async def test_delete_document_succeeds_when_llm_cache_is_none() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.remove = AsyncMock()
    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock
    app.dependency_overrides[get_llm_cache] = lambda: None

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/knowledge/documents/doc-del-none")

    assert response.status_code == 204
    vector_store_mock.delete_by_document_id.assert_awaited_once_with("doc-del-none")
    repo_mock.remove.assert_awaited_once_with("doc-del-none")


@pytest.mark.asyncio
async def test_delete_document_invalidates_both_llm_and_semantic_cache() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.remove = AsyncMock()
    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()
    llm_cache_mock = AsyncMock()
    llm_cache_mock.invalidate_all.return_value = 3
    semantic_cache_mock = AsyncMock()
    semantic_cache_mock.invalidate_all.return_value = 5

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock
    app.dependency_overrides[get_llm_cache] = lambda: llm_cache_mock
    app.dependency_overrides[get_semantic_cache] = lambda: semantic_cache_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/knowledge/documents/doc-del-both")

    assert response.status_code == 204
    vector_store_mock.delete_by_document_id.assert_awaited_once_with("doc-del-both")
    repo_mock.remove.assert_awaited_once_with("doc-del-both")
    llm_cache_mock.invalidate_all.assert_awaited_once()
    semantic_cache_mock.invalidate_all.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_document_isolates_llm_cache_error_and_still_invalidates_semantic_cache(
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.remove = AsyncMock()
    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()
    llm_cache_mock = AsyncMock()
    llm_cache_mock.invalidate_all.side_effect = ConnectionError("LLM Redis down")
    semantic_cache_mock = AsyncMock()
    semantic_cache_mock.invalidate_all.return_value = 2

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock
    app.dependency_overrides[get_llm_cache] = lambda: llm_cache_mock
    app.dependency_overrides[get_semantic_cache] = lambda: semantic_cache_mock

    transport = ASGITransport(app=app)
    with caplog.at_level("WARNING"):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.delete("/knowledge/documents/doc-del-llm-err")

    assert response.status_code == 204
    llm_cache_mock.invalidate_all.assert_awaited_once()
    semantic_cache_mock.invalidate_all.assert_awaited_once()
    assert any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
async def test_delete_document_isolates_semantic_cache_error_and_returns_204(
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.remove = AsyncMock()
    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()
    llm_cache_mock = AsyncMock()
    llm_cache_mock.invalidate_all.return_value = 4
    semantic_cache_mock = AsyncMock()
    semantic_cache_mock.invalidate_all.side_effect = ConnectionError("Semantic Redis down")

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock
    app.dependency_overrides[get_llm_cache] = lambda: llm_cache_mock
    app.dependency_overrides[get_semantic_cache] = lambda: semantic_cache_mock

    transport = ASGITransport(app=app)
    with caplog.at_level("WARNING"):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.delete("/knowledge/documents/doc-del-sem-err")

    assert response.status_code == 204
    llm_cache_mock.invalidate_all.assert_awaited_once()
    semantic_cache_mock.invalidate_all.assert_awaited_once()
    assert any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
async def test_delete_document_succeeds_when_semantic_cache_is_none() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.remove = AsyncMock()
    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()
    llm_cache_mock = AsyncMock()
    llm_cache_mock.invalidate_all.return_value = 1

    app.dependency_overrides[get_document_repository] = lambda: repo_mock
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock
    app.dependency_overrides[get_llm_cache] = lambda: llm_cache_mock
    app.dependency_overrides[get_semantic_cache] = lambda: None

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/knowledge/documents/doc-del-sem-none")

    assert response.status_code == 204
    vector_store_mock.delete_by_document_id.assert_awaited_once_with("doc-del-sem-none")
    repo_mock.remove.assert_awaited_once_with("doc-del-sem-none")
    llm_cache_mock.invalidate_all.assert_awaited_once()


def _assert_gateway_safe_content_disposition(header: str) -> None:
    """public-server 게이트웨이 resolveContentDisposition 안전 규칙과 latin-1 호환성을 검증한다."""
    header.encode("latin-1")
    assert "\r" not in header
    assert "\n" not in header
    assert ".." not in header
    assert "/" not in header
    assert "\\" not in header
    assert not any(ord(ch) <= 31 or ord(ch) == 127 for ch in header)
    assert header.startswith('inline; filename="')
    assert "; filename*=UTF-8''" in header


def _empty_async_cursor():
    async def _gen():
        return
        yield  # pragma: no cover

    return _gen()


@pytest.mark.parametrize(
    ("file_name", "expected_ascii", "expected_encoded_suffix"),
    [
        ("인사규정.pdf", "document.pdf", "%EC%9D%B8%EC%82%AC%EA%B7%9C%EC%A0%95.pdf"),
        ("2026 인사 규정.md", "2026.md", "2026%20%EC%9D%B8%EC%82%AC%20%EA%B7%9C%EC%A0%95.md"),
        ("sample.txt", "sample.txt", "sample.txt"),
        ("guide-v1.txt", "guide-v1.txt", "guide-v1.txt"),
        ("한글파일", "document", "%ED%95%9C%EA%B8%80%ED%8C%8C%EC%9D%BC"),
        ('../secret/"evil"\r\n.txt', "evil.txt", "evil.txt"),
        ('../secret/"report"\r\n.txt', "report.txt", "report.txt"),
        ("  \r\n ", "document", "document"),
        ("../..", "document", "document"),
        ("a.한글.b.txt", "a.b.txt", "a.%ED%95%9C%EA%B8%80.b.txt"),
    ],
)
def test_build_content_disposition_formats_and_sanitizes(
    file_name: str, expected_ascii: str, expected_encoded_suffix: str
) -> None:
    header = build_content_disposition(file_name)

    _assert_gateway_safe_content_disposition(header)
    expected = (
        f'inline; filename="{expected_ascii}"; '
        f"filename*=UTF-8''{expected_encoded_suffix}"
    )
    assert header == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("file_name", "mime_type", "payload", "expected_ascii", "expected_encoded"),
    [
        (
            "인사규정.pdf",
            "application/pdf",
            b"%PDF-1.4 sample",
            "document.pdf",
            "%EC%9D%B8%EC%82%AC%EA%B7%9C%EC%A0%95.pdf",
        ),
        (
            "2026 사내 규정 (최종).md",
            "text/markdown",
            b"# 2026 policy",
            "2026.md",
            "2026%20%EC%82%AC%EB%82%B4%20%EA%B7%9C%EC%A0%95%20%28%EC%B5%9C%EC%A2%85%29.md",
        ),
        (
            "sample.txt",
            "text/plain",
            b"plain text",
            "sample.txt",
            "sample.txt",
        ),
        (
            "guide-v1.txt",
            "text/plain",
            b"guide body",
            "guide-v1.txt",
            "guide-v1.txt",
        ),
        (
            '../secret/"bad"\r\n.txt',
            "text/plain",
            b"sanitized content",
            "bad.txt",
            "bad.txt",
        ),
        (
            "  \r\n ",
            "application/octet-stream",
            b"\x00\x01\x02",
            "document",
            "document",
        ),
    ],
)
async def test_get_document_file_returns_rfc5987_safe_header_and_binary(
    file_name: str,
    mime_type: str,
    payload: bytes,
    expected_ascii: str,
    expected_encoded: str,
) -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.get_original_file = AsyncMock(return_value=(payload, file_name, mime_type))

    app.dependency_overrides[get_document_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/knowledge/documents/doc-file-1/file")

    assert response.status_code == 200
    assert response.content == payload
    assert response.headers["content-type"].startswith(mime_type)
    content_disposition = response.headers["content-disposition"]
    _assert_gateway_safe_content_disposition(content_disposition)
    assert f'filename="{expected_ascii}"' in content_disposition
    assert f"filename*=UTF-8''{expected_encoded}" in content_disposition
    repo_mock.get_original_file.assert_awaited_once_with("doc-file-1")


@pytest.mark.asyncio
async def test_get_document_file_returns_404_when_original_file_missing() -> None:
    repo_mock = MagicMock(spec=DocumentRepository)
    repo_mock.get_original_file = AsyncMock(return_value=None)

    app.dependency_overrides[get_document_repository] = lambda: repo_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/knowledge/documents/doc-missing/file")

    assert response.status_code == 404
    assert response.json()["detail"] == "원본 파일을 찾을 수 없습니다: doc-missing"


@pytest.mark.asyncio
async def test_delete_document_with_real_repo_invalid_object_id_skips_cache_invalidation() -> None:
    repo = DocumentRepository.__new__(DocumentRepository)
    repo._collection = MagicMock()
    repo._collection.delete_one = AsyncMock()
    repo._gridfs = MagicMock()
    repo._gridfs.find = MagicMock()
    repo._gridfs.delete = AsyncMock()

    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()
    llm_cache_mock = AsyncMock()
    semantic_cache_mock = AsyncMock()

    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock
    app.dependency_overrides[get_llm_cache] = lambda: llm_cache_mock
    app.dependency_overrides[get_semantic_cache] = lambda: semantic_cache_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/knowledge/documents/invalid-doc-id")

    assert response.status_code == 204
    vector_store_mock.delete_by_document_id.assert_awaited_once_with("invalid-doc-id")
    repo._gridfs.find.assert_not_called()
    repo._collection.delete_one.assert_not_called()
    llm_cache_mock.invalidate_all.assert_not_called()
    semantic_cache_mock.invalidate_all.assert_not_called()


@pytest.mark.asyncio
async def test_delete_document_with_real_repo_missing_object_id_skips_cache_invalidation() -> None:
    missing_oid = str(ObjectId())
    repo = DocumentRepository.__new__(DocumentRepository)
    repo._collection = MagicMock()
    repo._collection.delete_one = AsyncMock(return_value=MagicMock(deleted_count=0))
    repo._gridfs = MagicMock()
    repo._gridfs.find = MagicMock(return_value=_empty_async_cursor())
    repo._gridfs.delete = AsyncMock()

    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()
    llm_cache_mock = AsyncMock()
    semantic_cache_mock = AsyncMock()

    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock
    app.dependency_overrides[get_llm_cache] = lambda: llm_cache_mock
    app.dependency_overrides[get_semantic_cache] = lambda: semantic_cache_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete(f"/knowledge/documents/{missing_oid}")

    assert response.status_code == 204
    vector_store_mock.delete_by_document_id.assert_awaited_once_with(missing_oid)
    repo._collection.delete_one.assert_awaited_once_with({"_id": ObjectId(missing_oid)})
    llm_cache_mock.invalidate_all.assert_not_called()
    semantic_cache_mock.invalidate_all.assert_not_called()


@pytest.mark.asyncio
async def test_delete_document_with_real_repo_existing_object_id_invalidates_both_caches() -> None:
    existing_oid = str(ObjectId())
    repo = DocumentRepository.__new__(DocumentRepository)
    repo._collection = MagicMock()
    repo._collection.delete_one = AsyncMock(return_value=MagicMock(deleted_count=1))
    repo._gridfs = MagicMock()
    repo._gridfs.find = MagicMock(return_value=_empty_async_cursor())
    repo._gridfs.delete = AsyncMock()

    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()
    llm_cache_mock = AsyncMock()
    semantic_cache_mock = AsyncMock()

    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock
    app.dependency_overrides[get_llm_cache] = lambda: llm_cache_mock
    app.dependency_overrides[get_semantic_cache] = lambda: semantic_cache_mock

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete(f"/knowledge/documents/{existing_oid}")

    assert response.status_code == 204
    vector_store_mock.delete_by_document_id.assert_awaited_once_with(existing_oid)
    repo._collection.delete_one.assert_awaited_once_with({"_id": ObjectId(existing_oid)})
    llm_cache_mock.invalidate_all.assert_awaited_once()
    semantic_cache_mock.invalidate_all.assert_awaited_once()
