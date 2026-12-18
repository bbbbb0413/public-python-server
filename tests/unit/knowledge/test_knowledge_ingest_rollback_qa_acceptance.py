import hashlib
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from bson import ObjectId

from ai_service.knowledge.application.ingest_document_use_case import IngestDocumentUseCase
from ai_service.knowledge.repository import DocumentRepository, _to_point_id
from ai_service.knowledge.router import retry_document_ingest
from ai_service.knowledge.schemas import (
    Document,
    IngestDocumentCommand,
    VectorDocument,
    VectorDocumentMetadata,
)
from ai_service.rag.schemas import GuardrailVerdict


def _make_repo() -> tuple[DocumentRepository, MagicMock]:
    repo = DocumentRepository.__new__(DocumentRepository)
    repo._collection = MagicMock()
    mock_gridfs = MagicMock()
    repo._gridfs = mock_gridfs
    return repo, mock_gridfs


def _make_cursor(file_ids: list[object]):
    async def _gen():
        for file_id in file_ids:
            item = MagicMock()
            item._id = file_id
            yield item

    return _gen()


def _child_point_id(document_id: str, index: int) -> str:
    return _to_point_id(hashlib.sha256(f"{document_id}:child:{index}".encode()).hexdigest())


def _raw_child_id(document_id: str, index: int) -> str:
    return hashlib.sha256(f"{document_id}:child:{index}".encode()).hexdigest()


def _multi_chunk_content(chunk_count: int) -> bytes:
    return "\n\n".join(
        [f"단락 {idx}의 본문 내용입니다. " * 25 for idx in range(1, chunk_count + 1)]
    ).encode()


def _make_vector_doc(document_id: str, index: int) -> VectorDocument:
    return VectorDocument(
        id=_raw_child_id(document_id, index),
        text=f"chunk-{index}",
        embedding=[0.1, 0.2, 0.3],
        metadata=VectorDocumentMetadata(
            document_id=document_id,
            file_name="dup.txt",
            chunk_index=index,
            char_count=7,
        ),
    )


@pytest.fixture
def qa_deps():
    doc_repo = MagicMock()
    doc_repo.find_by_id = AsyncMock(return_value=None)
    doc_repo.persist = AsyncMock(
        side_effect=lambda doc: Document(
            id="doc-qa-1",
            file_name=doc.file_name,
            mime_type=doc.mime_type,
            chunk_count=doc.chunk_count,
            status=doc.status,
            created_at=doc.created_at,
        )
    )
    doc_repo.update = AsyncMock(side_effect=lambda doc: doc)
    doc_repo.save_original_file = AsyncMock()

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
    llm_cache = MagicMock()
    llm_cache.invalidate_all = AsyncMock(return_value=1)

    return {
        "doc_repo": doc_repo,
        "vector_store": vector_store,
        "embedding_provider": embedding_provider,
        "llm_provider": llm_provider,
        "rag_validator": rag_validator,
        "llm_cache": llm_cache,
    }


def _make_use_case(deps: dict[str, MagicMock]) -> IngestDocumentUseCase:
    return IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=deps["llm_provider"],
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=False,
        llm_cache=deps["llm_cache"],
    )


class _InMemoryGridFSBucket:
    def __init__(
        self,
        *,
        fail_upload: Exception | None = None,
        fail_delete: Exception | None = None,
    ) -> None:
        self.files: list[dict[str, object]] = []
        self.fail_upload = fail_upload
        self.fail_delete = fail_delete

    async def upload_from_stream(
        self, filename: str, content: bytes, metadata: dict[str, str] | None = None
    ) -> ObjectId:
        if self.fail_upload is not None:
            raise self.fail_upload
        file_id = ObjectId()
        self.files.append(
            {
                "_id": file_id,
                "filename": filename,
                "content": content,
                "metadata": metadata or {},
            }
        )
        return file_id

    def find(self, query: dict[str, str]):
        matches = [f for f in list(self.files) if f["filename"] == query["filename"]]

        async def _gen():
            for entry in matches:
                item = MagicMock()
                item._id = entry["_id"]
                yield item

        return _gen()

    async def delete(self, file_id: object) -> None:
        if self.fail_delete is not None:
            raise self.fail_delete
        self.files = [f for f in self.files if f["_id"] != file_id]

    async def open_download_stream_by_name(self, filename: str):
        matches = [f for f in self.files if f["filename"] == filename]
        latest = matches[-1]
        stream = MagicMock()
        stream.read = AsyncMock(return_value=latest["content"])
        stream.metadata = latest["metadata"]
        return stream


@pytest.mark.asyncio
async def test_save_original_file_deletes_multiple_old_object_ids_regardless_of_order():
    repo, mock_gridfs = _make_repo()
    old_1 = ObjectId()
    old_2 = ObjectId()
    new_id = ObjectId()
    events: list[tuple[object, ...]] = []

    async def upload_side_effect(*args, **kwargs):
        events.append(("upload",))
        return new_id

    def find_side_effect(query):
        events.append(("find", query))
        return _make_cursor([new_id, old_1, old_2])

    async def delete_side_effect(file_id):
        events.append(("delete", file_id))

    mock_gridfs.upload_from_stream = AsyncMock(side_effect=upload_side_effect)
    mock_gridfs.find = MagicMock(side_effect=find_side_effect)
    mock_gridfs.delete = AsyncMock(side_effect=delete_side_effect)

    await repo.save_original_file("doc-1", b"latest", "a.txt", "text/plain")

    assert events == [
        ("upload",),
        ("find", {"filename": "doc-1"}),
        ("delete", old_1),
        ("delete", old_2),
    ]
    deleted_ids = [call.args[0] for call in mock_gridfs.delete.await_args_list]
    assert new_id not in deleted_ids


@pytest.mark.asyncio
async def test_delete_original_file_respects_falsy_exclude_id():
    repo, mock_gridfs = _make_repo()
    mock_gridfs.find = MagicMock(return_value=_make_cursor([0, 1]))
    mock_gridfs.delete = AsyncMock()

    await repo._delete_original_file("doc-1", exclude_id=0)

    mock_gridfs.delete.assert_awaited_once_with(1)


@pytest.mark.asyncio
async def test_save_original_file_cleanup_delete_failure_logs_exc_info_and_skips_new_id(
    caplog: pytest.LogCaptureFixture,
):
    repo, mock_gridfs = _make_repo()
    mock_gridfs.upload_from_stream = AsyncMock(return_value="new-2")
    mock_gridfs.find = MagicMock(return_value=_make_cursor(["new-2", "old-1"]))
    mock_gridfs.delete = AsyncMock(side_effect=RuntimeError("delete timeout"))

    with caplog.at_level("WARNING"):
        result = await repo.save_original_file("doc-1", b"new", "a.txt", "text/plain")

    assert result is None
    mock_gridfs.delete.assert_awaited_once_with("old-1")
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "doc-1" in warnings[0].getMessage()
    assert "new-2" in warnings[0].getMessage()
    assert warnings[0].exc_info is not None
    assert warnings[0].exc_info[0] is RuntimeError


@pytest.mark.asyncio
async def test_save_original_file_cleanup_find_failure_logs_warning_and_returns(
    caplog: pytest.LogCaptureFixture,
):
    repo, mock_gridfs = _make_repo()
    mock_gridfs.upload_from_stream = AsyncMock(return_value="new-2")
    mock_gridfs.find = MagicMock(side_effect=ConnectionError("cursor timeout"))
    mock_gridfs.delete = AsyncMock()

    with caplog.at_level("WARNING"):
        await repo.save_original_file("doc-1", b"new", "a.txt", "text/plain")

    mock_gridfs.delete.assert_not_called()
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert warnings[0].exc_info is not None
    assert warnings[0].exc_info[0] is ConnectionError


@pytest.mark.asyncio
async def test_save_original_file_failure_marks_existing_pending_document_failed(qa_deps):
    pending_doc = Document(
        id="doc-pending-1",
        file_name="pending.txt",
        mime_type="text/plain",
        chunk_count=0,
        status="pending",
        created_at=datetime.now(UTC),
    )
    original_exc = RuntimeError("disk full")
    qa_deps["doc_repo"].find_by_id = AsyncMock(return_value=pending_doc)
    qa_deps["doc_repo"].save_original_file = AsyncMock(side_effect=original_exc)
    on_progress = AsyncMock()

    use_case = _make_use_case(qa_deps)
    command = IngestDocumentCommand(
        document_id="doc-pending-1",
        file_name="pending.txt",
        mime_type="text/plain",
        content=b"hello",
    )

    with pytest.raises(RuntimeError) as exc_info:
        await use_case.execute(command, on_progress=on_progress)

    assert exc_info.value is original_exc
    qa_deps["doc_repo"].persist.assert_not_called()
    on_progress.assert_not_called()
    qa_deps["vector_store"].upsert.assert_not_called()
    qa_deps["vector_store"].delete_points_by_ids.assert_not_called()
    qa_deps["llm_cache"].invalidate_all.assert_not_called()
    qa_deps["doc_repo"].update.assert_awaited_once()
    updated = qa_deps["doc_repo"].update.await_args.args[0]
    assert updated.id == "doc-pending-1"
    assert updated.status == "failed"
    assert updated.chunk_count == 0
    assert updated.error_message == "disk full"


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_stage", ["embed", "find_point_ids", "upsert"])
async def test_pre_or_during_upsert_failure_never_calls_rollback_delete(
    qa_deps, failing_stage: str
):
    if failing_stage == "embed":
        qa_deps["embedding_provider"].embed = AsyncMock(side_effect=RuntimeError("embed fail"))
    elif failing_stage == "find_point_ids":
        qa_deps["vector_store"].find_point_ids_by_document_id = AsyncMock(
            side_effect=RuntimeError("scroll fail")
        )
    else:
        qa_deps["vector_store"].upsert = AsyncMock(side_effect=RuntimeError("upsert fail"))

    use_case = _make_use_case(qa_deps)
    command = IngestDocumentCommand(
        file_name="new.txt",
        mime_type="text/plain",
        content=b"short content",
    )

    with pytest.raises(RuntimeError):
        await use_case.execute(command)

    qa_deps["vector_store"].delete_points_by_ids.assert_not_called()
    qa_deps["llm_cache"].invalidate_all.assert_not_called()


@pytest.mark.asyncio
async def test_rollback_deduplicates_added_point_ids_in_deterministic_order(qa_deps):
    doc_id = "doc-dup"
    p0, p1, p2 = (_child_point_id(doc_id, i) for i in range(3))
    existing_doc = Document(
        id=doc_id,
        file_name="dup.txt",
        mime_type="text/plain",
        chunk_count=1,
        status="processed",
        created_at=datetime.now(UTC),
    )
    qa_deps["doc_repo"].find_by_id = AsyncMock(return_value=existing_doc)
    qa_deps["vector_store"].find_point_ids_by_document_id = AsyncMock(return_value=[p0])
    qa_deps["doc_repo"].update = AsyncMock(
        side_effect=[RuntimeError("mongo down"), existing_doc.mark_reindex_failed("mongo down")]
    )

    use_case = _make_use_case(qa_deps)
    use_case._build_vector_docs = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            _make_vector_doc(doc_id, 2),
            _make_vector_doc(doc_id, 0),
            _make_vector_doc(doc_id, 1),
            _make_vector_doc(doc_id, 2),
            _make_vector_doc(doc_id, 1),
        ]
    )

    command = IngestDocumentCommand(
        document_id=doc_id,
        file_name="dup.txt",
        mime_type="text/plain",
        content=b"ignored by patched _build_vector_docs",
    )

    with pytest.raises(RuntimeError, match="mongo down"):
        await use_case.execute(command)

    qa_deps["vector_store"].delete_points_by_ids.assert_awaited_once_with([p2, p1])


@pytest.mark.asyncio
async def test_reindex_chunk_decrease_update_failure_after_stale_delete_skips_rollback(qa_deps):
    doc_id = "doc-shrink-update-fail"
    p0, p1, p2 = (_child_point_id(doc_id, i) for i in range(3))
    existing_doc = Document(
        id=doc_id,
        file_name="shrink.txt",
        mime_type="text/plain",
        chunk_count=3,
        status="processed",
        created_at=datetime.now(UTC),
    )
    qa_deps["doc_repo"].find_by_id = AsyncMock(return_value=existing_doc)
    qa_deps["vector_store"].find_point_ids_by_document_id = AsyncMock(return_value=[p0, p1, p2])
    qa_deps["doc_repo"].update = AsyncMock(
        side_effect=[RuntimeError("mongo down"), existing_doc.mark_reindex_failed("mongo down")]
    )

    use_case = _make_use_case(qa_deps)
    command = IngestDocumentCommand(
        document_id=doc_id,
        file_name="shrink.txt",
        mime_type="text/plain",
        content=b"Single short chunk.",
    )

    with pytest.raises(RuntimeError, match="mongo down"):
        await use_case.execute(command)

    qa_deps["vector_store"].delete_points_by_ids.assert_awaited_once_with([p1, p2])
    last_doc = qa_deps["doc_repo"].update.await_args_list[-1].args[0]
    assert last_doc.status == "processed"
    assert last_doc.chunk_count == 3
    assert last_doc.error_message == "mongo down"


@pytest.mark.asyncio
async def test_status_update_secondary_error_alone_logs_exc_info_and_preserves_original(
    qa_deps, caplog: pytest.LogCaptureFixture
):
    original_exc = RuntimeError("mongo write error")
    qa_deps["doc_repo"].update = AsyncMock(
        side_effect=[original_exc, OSError("mongo still down")]
    )
    use_case = _make_use_case(qa_deps)
    command = IngestDocumentCommand(
        file_name="new.txt",
        mime_type="text/plain",
        content=b"Short content.",
    )

    with caplog.at_level("WARNING"), pytest.raises(RuntimeError) as exc_info:
        await use_case.execute(command)

    assert exc_info.value is original_exc
    qa_deps["vector_store"].delete_points_by_ids.assert_awaited_once()
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "doc-qa-1" in warnings[0].getMessage()
    assert warnings[0].exc_info is not None
    assert warnings[0].exc_info[0] is OSError


@pytest.mark.asyncio
async def test_rollback_secondary_error_logs_exc_info_and_preserves_original_identity(
    qa_deps, caplog: pytest.LogCaptureFixture
):
    original_exc = RuntimeError("mongo write error")

    async def update_side_effect(doc: Document) -> Document:
        if doc.status == "processed":
            raise original_exc
        return doc

    qa_deps["doc_repo"].update = AsyncMock(side_effect=update_side_effect)
    qa_deps["vector_store"].delete_points_by_ids = AsyncMock(
        side_effect=ConnectionError("qdrant down")
    )
    use_case = _make_use_case(qa_deps)
    command = IngestDocumentCommand(
        file_name="three.txt",
        mime_type="text/plain",
        content=_multi_chunk_content(3),
    )

    with caplog.at_level("WARNING"), pytest.raises(RuntimeError) as exc_info:
        await use_case.execute(command)

    assert exc_info.value is original_exc
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "doc-qa-1" in warnings[0].getMessage()
    assert "3" in warnings[0].getMessage()
    assert warnings[0].exc_info is not None
    assert warnings[0].exc_info[0] is ConnectionError
    assert qa_deps["doc_repo"].update.await_count == 2


@pytest.mark.asyncio
async def test_retry_document_ingest_preserves_original_on_upload_failure(qa_deps):
    doc_id = str(ObjectId())
    bucket = _InMemoryGridFSBucket()
    initial_id = await bucket.upload_from_stream(
        doc_id, b"original content", metadata={"fileName": "guide.txt", "mimeType": "text/plain"}
    )
    bucket.fail_upload = RuntimeError("GridFS write failed")

    repo = DocumentRepository.__new__(DocumentRepository)
    repo._gridfs = bucket
    repo._collection = MagicMock()
    stored_doc = Document(
        id=doc_id,
        file_name="guide.txt",
        mime_type="text/plain",
        status="processed",
        chunk_count=2,
        created_at=datetime.now(UTC),
    )
    repo.find_by_id = AsyncMock(return_value=stored_doc)  # type: ignore[method-assign]
    repo.update = AsyncMock(side_effect=lambda doc: doc)  # type: ignore[method-assign]

    qa_deps["doc_repo"] = repo
    use_case = _make_use_case(qa_deps)

    with pytest.raises(RuntimeError, match="GridFS write failed"):
        await retry_document_ingest(doc_id, repo, use_case)

    assert [f["_id"] for f in bucket.files] == [initial_id]
    assert await repo.get_original_file(doc_id) == (b"original content", "guide.txt", "text/plain")
    updated = repo.update.await_args.args[0]
    assert updated.status == "processed"
    assert updated.chunk_count == 2
    assert updated.error_message == "GridFS write failed"


@pytest.mark.asyncio
async def test_retry_document_ingest_succeeds_when_old_revision_cleanup_fails(
    qa_deps, caplog: pytest.LogCaptureFixture
):
    doc_id = str(ObjectId())
    bucket = _InMemoryGridFSBucket()
    await bucket.upload_from_stream(
        doc_id, b"original content", metadata={"fileName": "guide.txt", "mimeType": "text/plain"}
    )
    bucket.fail_delete = RuntimeError("delete timeout")

    repo = DocumentRepository.__new__(DocumentRepository)
    repo._gridfs = bucket
    repo._collection = MagicMock()
    stored_doc = Document(
        id=doc_id,
        file_name="guide.txt",
        mime_type="text/plain",
        status="failed",
        chunk_count=0,
        created_at=datetime.now(UTC),
        error_message="previous error",
    )
    repo.find_by_id = AsyncMock(return_value=stored_doc)  # type: ignore[method-assign]
    repo.update = AsyncMock(side_effect=lambda doc: doc)  # type: ignore[method-assign]

    qa_deps["doc_repo"] = repo
    use_case = _make_use_case(qa_deps)

    with caplog.at_level("WARNING"):
        response = await retry_document_ingest(doc_id, repo, use_case)

    assert response.status == "processed"
    assert response.chunk_count == 1
    assert response.error_message is None
    assert len(bucket.files) == 2
    assert await repo.get_original_file(doc_id) == (b"original content", "guide.txt", "text/plain")
    assert any(r.levelname == "WARNING" and doc_id in r.getMessage() for r in caplog.records)
