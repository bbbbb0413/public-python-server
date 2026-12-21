import re
from unittest.mock import AsyncMock, MagicMock

import pytest
from bson import ObjectId
from httpx import ASGITransport, AsyncClient

import ai_service.knowledge.router as knowledge_router
from ai_service.core.config import Settings, get_settings
from ai_service.knowledge.application.ingest_document_use_case import IngestDocumentUseCase
from ai_service.knowledge.dependencies import (
    get_document_repository,
    get_llm_cache,
    get_semantic_cache,
    get_vector_store,
)
from ai_service.knowledge.repository import DocumentRepository, QdrantVectorAdapter
from ai_service.knowledge.router import build_content_disposition
from ai_service.knowledge.schemas import Document, IngestDocumentCommand
from ai_service.main import app
from ai_service.rag.schemas import GuardrailVerdict

# public-server/apps/gateway/src/ai/proxy/knowledge-proxy.controller.ts의
# resolveContentDisposition 검증 규칙과 동일한 정규식
_GATEWAY_FILENAME_RE = re.compile(r'filename\*?=(?:(?:"([^"]*)")|([^;]+))', re.IGNORECASE)


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


def _make_real_repo() -> tuple[DocumentRepository, MagicMock]:
    repo = DocumentRepository.__new__(DocumentRepository)
    repo._collection = MagicMock()
    mock_gridfs = MagicMock()
    repo._gridfs = mock_gridfs
    return repo, mock_gridfs


def _empty_async_cursor():
    async def _gen():
        return
        yield  # pragma: no cover

    return _gen()


def _assert_gateway_resolve_passthrough(header: str) -> str:
    """게이트웨이 resolveContentDisposition이 폴백 없이 헤더를 그대로 통과시키는지 검증한다."""
    header.encode("latin-1")
    assert "\r" not in header
    assert "\n" not in header
    assert ".." not in header
    assert "/" not in header
    assert "\\" not in header
    assert not any(ord(ch) <= 31 or ord(ch) == 127 for ch in header)

    trimmed = header.strip()
    match = _GATEWAY_FILENAME_RE.search(trimmed)
    assert match is not None, f"filename 파라미터 누락: {header!r}"

    raw_filename = (match.group(1) if match.group(1) is not None else match.group(2) or "").strip()
    has_control_char = any((0 <= ord(ch) <= 31) or ord(ch) == 127 for ch in raw_filename)
    is_unsafe = (
        len(raw_filename) == 0
        or ".." in raw_filename
        or "/" in raw_filename
        or "\\" in raw_filename
        or has_control_char
    )
    assert not is_unsafe, f"게이트웨이 안전 검증 실패: raw_filename={raw_filename!r}"
    return raw_filename


def _make_gridfs_stream(content: bytes, file_name: str, mime_type: str) -> MagicMock:
    stream = MagicMock()
    stream.read = AsyncMock(return_value=content)
    stream.metadata = {"fileName": file_name, "mimeType": mime_type}
    return stream


# ---------------------------------------------------------------------------
# AC 1: 한글 파일명 문서 원본 다운로드 (실제 DocumentRepository 경유)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac1_korean_filename_download_through_real_repo_and_router() -> None:
    repo, mock_gridfs = _make_real_repo()
    payload = b"%PDF-1.4 sample"
    mock_gridfs.open_download_stream_by_name = AsyncMock(
        return_value=_make_gridfs_stream(payload, "인사규정.pdf", "application/pdf")
    )
    app.dependency_overrides[get_document_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/knowledge/documents/doc-kr-1/file")

    assert response.status_code == 200
    assert response.content == payload
    assert response.headers["content-type"].startswith("application/pdf")
    header = response.headers["content-disposition"]
    extracted_filename = _assert_gateway_resolve_passthrough(header)
    assert extracted_filename == "document.pdf"
    assert header == (
        'inline; filename="document.pdf"; '
        "filename*=UTF-8''%EC%9D%B8%EC%82%AC%EA%B7%9C%EC%A0%95.pdf"
    )
    mock_gridfs.open_download_stream_by_name.assert_awaited_once_with("doc-kr-1")


# ---------------------------------------------------------------------------
# AC 2: 경로 순회·따옴표·CRLF 제어문자 및 빈 파일명 경계 케이스
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("file_name", "expected_ascii", "expected_encoded"),
    [
        ('../secret/"report"\r\n.txt', "report.txt", "report.txt"),
        ("  \r\n ", "document", "document"),
        ("", "document", "document"),
        (
            "C:\\Users\\admin\\문서\\인사규정.pdf",
            "document.pdf",
            "%EC%9D%B8%EC%82%AC%EA%B7%9C%EC%A0%95.pdf",
        ),
        ("휴가 정책!@#$", "document", "%ED%9C%B4%EA%B0%80%20%EC%A0%95%EC%B1%85%21%40%23%24"),
        ("a;b\x00\x1f\x7f.txt", "ab.txt", "a%3Bb.txt"),
        ("dir/sub/..", "document", "document"),
    ],
)
async def test_ac2_malicious_and_empty_filenames_via_http_route(
    file_name: str, expected_ascii: str, expected_encoded: str
) -> None:
    repo, mock_gridfs = _make_real_repo()
    payload = b"binary-body"
    mock_gridfs.open_download_stream_by_name = AsyncMock(
        return_value=_make_gridfs_stream(payload, file_name, "application/octet-stream")
    )
    app.dependency_overrides[get_document_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/knowledge/documents/doc-edge-1/file")

    assert response.status_code == 200
    assert response.content == payload
    header = response.headers["content-disposition"]
    extracted_filename = _assert_gateway_resolve_passthrough(header)
    assert extracted_filename == expected_ascii
    assert header == f'inline; filename="{expected_ascii}"; filename*=UTF-8\'\'{expected_encoded}'


def test_ac2_build_content_disposition_custom_fallback_name_and_export() -> None:
    assert "build_content_disposition" in knowledge_router.__all__

    # 커스텀 ASCII fallback_name 적용
    header_ascii = build_content_disposition("  \r\n ", fallback_name="custom-report.pdf")
    assert _assert_gateway_resolve_passthrough(header_ascii) == "custom-report.pdf"
    assert header_ascii == (
        'inline; filename="custom-report.pdf"; '
        "filename*=UTF-8''custom-report.pdf"
    )

    # 커스텀 한글 fallback_name 적용
    header_kr = build_content_disposition("", fallback_name="기본문서.pdf")
    assert _assert_gateway_resolve_passthrough(header_kr) == "document.pdf"
    assert header_kr == (
        'inline; filename="document.pdf"; '
        "filename*=UTF-8''%EA%B8%B0%EB%B3%B8%EB%AC%B8%EC%84%9C.pdf"
    )

    # 안전하지 않은 fallback_name은 "document"로 안전 폴백
    header_unsafe_fallback = build_content_disposition("../..", fallback_name="../\r\n")
    assert _assert_gateway_resolve_passthrough(header_unsafe_fallback) == "document"
    assert header_unsafe_fallback == 'inline; filename="document"; filename*=UTF-8\'\'document'


@pytest.mark.asyncio
async def test_ac2_get_document_file_preserves_admin_api_key_auth() -> None:
    repo, mock_gridfs = _make_real_repo()
    mock_gridfs.open_download_stream_by_name = AsyncMock(
        return_value=_make_gridfs_stream(b"ok", "인사규정.pdf", "application/pdf")
    )
    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_settings] = lambda: Settings(admin_api_key="top-secret")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        unauth = await client.get("/knowledge/documents/doc-auth/file")
        assert unauth.status_code == 401

        auth = await client.get(
            "/knowledge/documents/doc-auth/file",
            headers={"x-admin-key": "top-secret"},
        )
        assert auth.status_code == 200


# ---------------------------------------------------------------------------
# AC 3: 순수 ASCII 파일명 문서 원본 다운로드
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac3_pure_ascii_filename_download_through_real_repo() -> None:
    repo, mock_gridfs = _make_real_repo()
    payload = b"plain guide content"
    mock_gridfs.open_download_stream_by_name = AsyncMock(
        return_value=_make_gridfs_stream(payload, "guide-v1.txt", "text/plain")
    )
    app.dependency_overrides[get_document_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/knowledge/documents/doc-ascii-1/file")

    assert response.status_code == 200
    assert response.content == payload
    assert response.headers["content-type"].startswith("text/plain")
    header = response.headers["content-disposition"]
    extracted_filename = _assert_gateway_resolve_passthrough(header)
    assert extracted_filename == "guide-v1.txt"
    assert header == 'inline; filename="guide-v1.txt"; filename*=UTF-8\'\'guide-v1.txt'


# ---------------------------------------------------------------------------
# AC 4: 비유효 ObjectId 삭제 안전성 (스토리지·캐시 미호출, HTTP 204)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_id",
    [
        "not-an-object-id",
        "",
        "   ",
        "a" * 23,
        "a" * 25,
        "z" * 24,
    ],
)
async def test_ac4_invalid_object_id_variants_return_false_without_touching_storage(
    invalid_id: str,
) -> None:
    repo, mock_gridfs = _make_real_repo()
    mock_gridfs.find = MagicMock()
    mock_gridfs.delete = AsyncMock()
    repo._collection.delete_one = AsyncMock()

    deleted = await repo.remove(invalid_id)

    assert deleted is False
    mock_gridfs.find.assert_not_called()
    mock_gridfs.delete.assert_not_called()
    repo._collection.delete_one.assert_not_called()


@pytest.mark.asyncio
async def test_ac4_delete_route_with_not_an_object_id_skips_storage_and_caches() -> None:
    repo, mock_gridfs = _make_real_repo()
    mock_gridfs.find = MagicMock()
    mock_gridfs.delete = AsyncMock()
    repo._collection.delete_one = AsyncMock()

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
        response = await client.delete("/knowledge/documents/not-an-object-id")

    assert response.status_code == 204
    vector_store_mock.delete_by_document_id.assert_awaited_once_with("not-an-object-id")
    mock_gridfs.find.assert_not_called()
    mock_gridfs.delete.assert_not_called()
    repo._collection.delete_one.assert_not_called()
    llm_cache_mock.invalidate_all.assert_not_called()
    semantic_cache_mock.invalidate_all.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mock_deleted_count",
    [None, MagicMock(), True, False],
)
async def test_ac4_remove_backward_compatibility_for_non_int_and_bool_deleted_count(
    mock_deleted_count: object,
) -> None:
    repo, mock_gridfs = _make_real_repo()
    valid_oid = str(ObjectId())
    mock_gridfs.find = MagicMock(return_value=_empty_async_cursor())
    mock_gridfs.delete = AsyncMock()
    result_obj = MagicMock()
    result_obj.deleted_count = mock_deleted_count
    repo._collection.delete_one = AsyncMock(return_value=result_obj)

    deleted = await repo.remove(valid_oid)

    assert deleted is True


# ---------------------------------------------------------------------------
# AC 5: 유효 ObjectId 미존재 vs 존재 삭제 시 캐시 무효화 분기
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ac5_valid_missing_object_id_cleans_orphan_file_and_skips_cache_invalidation() -> (
    None
):
    missing_oid = str(ObjectId())
    repo, mock_gridfs = _make_real_repo()

    async def orphan_cursor():
        orphan = MagicMock()
        orphan._id = "orphan-file-1"
        yield orphan

    mock_gridfs.find = MagicMock(return_value=orphan_cursor())
    mock_gridfs.delete = AsyncMock()
    repo._collection.delete_one = AsyncMock(return_value=MagicMock(deleted_count=0))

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
    mock_gridfs.delete.assert_awaited_once_with("orphan-file-1")
    repo._collection.delete_one.assert_awaited_once_with({"_id": ObjectId(missing_oid)})
    llm_cache_mock.invalidate_all.assert_not_called()
    semantic_cache_mock.invalidate_all.assert_not_called()


@pytest.mark.asyncio
async def test_ac5_valid_existing_object_id_invalidates_both_caches_independently(
    caplog: pytest.LogCaptureFixture,
) -> None:
    existing_oid = str(ObjectId())
    repo, mock_gridfs = _make_real_repo()
    mock_gridfs.find = MagicMock(return_value=_empty_async_cursor())
    mock_gridfs.delete = AsyncMock()
    repo._collection.delete_one = AsyncMock(return_value=MagicMock(deleted_count=1))

    vector_store_mock = MagicMock(spec=QdrantVectorAdapter)
    vector_store_mock.delete_by_document_id = AsyncMock()
    llm_cache_mock = AsyncMock()
    llm_cache_mock.invalidate_all.side_effect = ConnectionError("LLM Redis down")
    semantic_cache_mock = AsyncMock()
    semantic_cache_mock.invalidate_all.return_value = 3

    app.dependency_overrides[get_document_repository] = lambda: repo
    app.dependency_overrides[get_vector_store] = lambda: vector_store_mock
    app.dependency_overrides[get_llm_cache] = lambda: llm_cache_mock
    app.dependency_overrides[get_semantic_cache] = lambda: semantic_cache_mock

    transport = ASGITransport(app=app)
    with caplog.at_level("WARNING"):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.delete(f"/knowledge/documents/{existing_oid}")

    assert response.status_code == 204
    repo._collection.delete_one.assert_awaited_once_with({"_id": ObjectId(existing_oid)})
    llm_cache_mock.invalidate_all.assert_awaited_once()
    semantic_cache_mock.invalidate_all.assert_awaited_once()
    assert any(record.levelname == "WARNING" for record in caplog.records)


# ---------------------------------------------------------------------------
# AC 6: IngestDocumentUseCase 미존재 document_id 영속화 폴백
# ---------------------------------------------------------------------------


def _make_ingest_deps() -> dict[str, MagicMock]:
    doc_repo = MagicMock()
    doc_repo.find_by_id = AsyncMock(return_value=None)
    doc_repo.persist = AsyncMock(
        side_effect=lambda doc: Document(
            id="doc-persisted-new",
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
    vector_store.upsert = AsyncMock()

    embedding_provider = MagicMock()
    embedding_provider.embed = AsyncMock(
        side_effect=lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    )

    llm_provider = MagicMock()
    rag_validator = MagicMock()
    rag_validator.inspect_input = MagicMock(return_value=GuardrailVerdict.allow())
    llm_cache = AsyncMock()
    semantic_cache = AsyncMock()

    return {
        "doc_repo": doc_repo,
        "vector_store": vector_store,
        "embedding_provider": embedding_provider,
        "llm_provider": llm_provider,
        "rag_validator": rag_validator,
        "llm_cache": llm_cache,
        "semantic_cache": semantic_cache,
    }


@pytest.mark.asyncio
async def test_ac6_missing_document_id_persists_embeds_upserts_and_invalidates_caches() -> None:
    deps = _make_ingest_deps()
    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=deps["llm_provider"],
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=False,
        llm_cache=deps["llm_cache"],
        semantic_cache=deps["semantic_cache"],
    )

    command = IngestDocumentCommand(
        document_id=str(ObjectId()),
        file_name="인사규정.txt",
        mime_type="text/plain",
        content="연차 휴가는 근속 연수에 따라 부여됩니다.".encode(),
    )

    result = await use_case.execute(command)

    assert result.id == "doc-persisted-new"
    assert result.status == "processed"
    assert result.chunk_count >= 1
    deps["doc_repo"].find_by_id.assert_awaited_once_with(command.document_id)
    deps["doc_repo"].persist.assert_awaited_once()
    deps["doc_repo"].save_original_file.assert_awaited_once_with(
        "doc-persisted-new", command.content, "인사규정.txt", "text/plain"
    )
    deps["embedding_provider"].embed.assert_awaited_once()
    deps["vector_store"].upsert.assert_awaited_once()
    upserted_docs = deps["vector_store"].upsert.await_args[0][0]
    assert len(upserted_docs) == result.chunk_count
    assert all(vdoc.metadata.document_id == "doc-persisted-new" for vdoc in upserted_docs)
    deps["llm_cache"].invalidate_all.assert_awaited_once()
    deps["semantic_cache"].invalidate_all.assert_awaited_once()


@pytest.mark.asyncio
async def test_ac6_invalid_object_id_in_command_falls_back_via_real_document_repo() -> None:
    repo, mock_gridfs = _make_real_repo()
    inserted_oid = ObjectId()
    repo._collection.find_one = AsyncMock()
    repo._collection.insert_one = AsyncMock(return_value=MagicMock(inserted_id=inserted_oid))
    repo._collection.update_one = AsyncMock()
    mock_gridfs.upload_from_stream = AsyncMock(return_value="gridfs-file-1")
    mock_gridfs.find = MagicMock(return_value=_empty_async_cursor())
    mock_gridfs.delete = AsyncMock()

    deps = _make_ingest_deps()
    use_case = IngestDocumentUseCase(
        document_repo=repo,
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=deps["llm_provider"],
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=False,
    )

    command = IngestDocumentCommand(
        document_id="not-a-valid-oid",
        file_name="fallback.txt",
        mime_type="text/plain",
        content=b"valid fallback text",
    )

    result = await use_case.execute(command)

    assert result.id == str(inserted_oid)
    assert result.status == "processed"
    repo._collection.find_one.assert_not_called()
    repo._collection.insert_one.assert_awaited_once()
    repo._collection.update_one.assert_awaited_once()


@pytest.mark.asyncio
async def test_ac6_missing_document_id_fallback_marks_new_document_failed_on_error() -> None:
    deps = _make_ingest_deps()
    deps["embedding_provider"].embed = AsyncMock(side_effect=RuntimeError("embedding timeout"))
    use_case = IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=deps["llm_provider"],
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=False,
        llm_cache=deps["llm_cache"],
        semantic_cache=deps["semantic_cache"],
    )

    command = IngestDocumentCommand(
        document_id="ghost-doc-id",
        file_name="fallback-fail.txt",
        mime_type="text/plain",
        content=b"some content",
    )

    with pytest.raises(RuntimeError, match="embedding timeout"):
        await use_case.execute(command)

    deps["doc_repo"].persist.assert_awaited_once()
    deps["doc_repo"].update.assert_awaited_once()
    failed_doc = deps["doc_repo"].update.await_args[0][0]
    assert failed_doc.id == "doc-persisted-new"
    assert failed_doc.status == "failed"
    assert failed_doc.error_message == "embedding timeout"
    deps["llm_cache"].invalidate_all.assert_not_called()
    deps["semantic_cache"].invalidate_all.assert_not_called()
