"""SPEC-142 QA 수용 기준 검증 테스트.

지식베이스 문서 인제스트 비블로킹 PDF 텍스트 추출, 잡 취소 감지(컨슈머·유스케이스 연동),
그리고 Qdrant scroll 페이지네이션 및 무한 루프 방지를 수용 기준 단위로 검증한다.
"""

import asyncio
import base64
import hashlib
import json
import threading
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from pypdf.errors import PdfStreamError
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue, PointIdsList
from redis.asyncio import Redis

import ai_service.knowledge.application.ingest_document_use_case as ingest_module
from ai_service.knowledge.application.ingest_document_use_case import (
    CancelCheckCallback,
    IngestCancelledError,
    IngestDocumentUseCase,
)
from ai_service.knowledge.infrastructure.messaging.ingest_requested_consumer import (
    IngestRequestedConsumer,
    IngestRequestedMessage,
)
from ai_service.knowledge.knowledge_composition import KnowledgeComposition
from ai_service.knowledge.repository import (
    DOCUMENT_LOOKUP_SCORE,
    PARENT_LOOKUP_SCORE,
    QdrantVectorAdapter,
    _to_point_id,
)
from ai_service.knowledge.router import list_chunks, retry_document_ingest
from ai_service.knowledge.schemas import Document, IngestDocumentCommand
from ai_service.rag.schemas import GuardrailVerdict


def _multi_parent_content(parent_count: int) -> bytes:
    """각 단락이 PARENT_CHUNK_SIZE(1536)에 근접해 parent_count개의 부모 청크로 분할되는 본문."""
    return "\n\n".join(
        [f"부모 청크 {idx}의 본문 내용입니다. " * 60 for idx in range(1, parent_count + 1)]
    ).encode("utf-8")


def _child_point_id(document_id: str, index: int) -> str:
    return _to_point_id(hashlib.sha256(f"{document_id}:child:{index}".encode()).hexdigest())


def _make_chunk_record(
    point_id: str,
    *,
    document_id: str,
    chunk_index: int,
    parent_chunk_id: str = "parent-1",
) -> MagicMock:
    record = MagicMock()
    record.id = point_id
    record.payload = {
        "text": f"chunk-text-{chunk_index}",
        "documentId": document_id,
        "fileName": "large-manual.pdf",
        "chunkIndex": chunk_index,
        "charCount": len(f"chunk-text-{chunk_index}"),
        "parentText": f"parent-text-{parent_chunk_id}",
        "parentChunkId": parent_chunk_id,
    }
    return record


def _make_use_case_deps() -> dict[str, MagicMock]:
    doc_repo = MagicMock()
    doc_repo.find_by_id = AsyncMock(return_value=None)
    doc_repo.persist = AsyncMock(
        side_effect=lambda doc: Document(
            id="doc-qa-142",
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

    llm_cache = MagicMock()
    llm_cache.invalidate_all = AsyncMock(return_value=1)

    semantic_cache = MagicMock()
    semantic_cache.invalidate_all = AsyncMock(return_value=1)

    return {
        "doc_repo": doc_repo,
        "vector_store": vector_store,
        "embedding_provider": embedding_provider,
        "llm_provider": llm_provider,
        "rag_validator": rag_validator,
        "llm_cache": llm_cache,
        "semantic_cache": semantic_cache,
    }


def _build_use_case(
    deps: dict[str, MagicMock],
    *,
    contextual_embeddings_enabled: bool = False,
) -> IngestDocumentUseCase:
    return IngestDocumentUseCase(
        document_repo=deps["doc_repo"],
        vector_store=deps["vector_store"],
        embedding_provider=deps["embedding_provider"],
        llm_provider=deps["llm_provider"],
        rag_validator=deps["rag_validator"],
        contextual_embeddings_enabled=contextual_embeddings_enabled,
        llm_cache=deps["llm_cache"],
        semantic_cache=deps["semantic_cache"],
    )


def _extract_stream_events(redis_mock: MagicMock, event_type: str) -> list[dict[str, object]]:
    return [
        json.loads(call_args.args[1]["data"])
        for call_args in redis_mock.xadd.await_args_list
        if call_args.args[1].get("type") == event_type
    ]


# ---------------------------------------------------------------------------
# 모듈 공개 심볼 및 하위 호환 계약
# ---------------------------------------------------------------------------


def test_qa_public_symbols_and_callback_alias_are_exported():
    assert "CancelCheckCallback" in ingest_module.__all__
    assert "IngestCancelledError" in ingest_module.__all__
    assert "IngestDocumentUseCase" in ingest_module.__all__
    assert CancelCheckCallback is ingest_module.CancelCheckCallback
    assert issubclass(IngestCancelledError, Exception)


@pytest.mark.asyncio
async def test_qa_retry_router_entrypoint_remains_backward_compatible():
    deps = _make_use_case_deps()
    existing = Document(
        id="doc-retry-compat",
        file_name="compat.txt",
        mime_type="text/plain",
        chunk_count=0,
        status="failed",
        created_at=datetime.now(UTC),
    )
    deps["doc_repo"].find_by_id = AsyncMock(return_value=existing)
    deps["doc_repo"].get_original_file = AsyncMock(
        return_value=(b"Retry content for compatibility check.", "compat.txt", "text/plain")
    )
    use_case = _build_use_case(deps)

    out = await retry_document_ingest("doc-retry-compat", deps["doc_repo"], use_case)

    assert out.id == "doc-retry-compat"
    assert out.status == "processed"
    assert out.chunk_count >= 1


# ---------------------------------------------------------------------------
# AC 1: PDF 텍스트 추출 asyncio.to_thread 오프로딩 및 동시 코루틴 비블로킹
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qa_ac1_pdf_reader_runs_in_worker_thread_without_blocking_event_loop():
    """실제 _extract_text -> PdfReader 경로가 워커 스레드에서 실행되어
    동시 코루틴을 블로킹하지 않는다.
    """
    deps = _make_use_case_deps()
    use_case = _build_use_case(deps)

    main_thread_id = threading.get_ident()
    pdf_thread_ids: list[int] = []
    extract_started = threading.Event()
    allow_extract_finish = threading.Event()
    sibling_finished_before_extract = False
    unblocked_cleanly = False

    class BlockingFakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class BlockingFakePdfReader:
        def __init__(self, stream: object) -> None:
            nonlocal unblocked_cleanly
            pdf_thread_ids.append(threading.get_ident())
            extract_started.set()
            unblocked_cleanly = allow_extract_finish.wait(timeout=2.0)
            self.pages = [
                BlockingFakePage("첫 번째 페이지 본문-\n연결 단어입니다."),
                BlockingFakePage("두 번째 페이지 본문입니다."),
            ]

    async def lightweight_sibling() -> str:
        nonlocal sibling_finished_before_extract
        while not extract_started.is_set():
            await asyncio.sleep(0.005)
        sibling_finished_before_extract = True
        allow_extract_finish.set()
        return "sibling-ok"

    command = IngestDocumentCommand(
        file_name="manual.pdf",
        mime_type="application/pdf",
        content=b"%PDF-1.7-simulated-payload",
    )

    with patch.object(ingest_module, "PdfReader", BlockingFakePdfReader):
        document, sibling_result = await asyncio.gather(
            use_case.execute(command),
            lightweight_sibling(),
        )

    assert sibling_result == "sibling-ok"
    assert sibling_finished_before_extract is True
    assert unblocked_cleanly is True
    assert len(pdf_thread_ids) == 1
    assert pdf_thread_ids[0] != main_thread_id
    assert document.status == "processed"
    assert document.chunk_count >= 1
    upserted = deps["vector_store"].upsert.await_args.args[0]
    joined_text = "\n".join(doc.text for doc in upserted)
    assert "첫 번째 페이지" in joined_text
    assert "두 번째 페이지" in joined_text


@pytest.mark.asyncio
async def test_qa_ac1_corrupted_pdf_error_propagates_cleanly_from_worker_thread():
    deps = _make_use_case_deps()
    use_case = _build_use_case(deps)
    command = IngestDocumentCommand(
        file_name="broken.pdf",
        mime_type="application/pdf",
        content=b"%PDF-broken-without-trailer",
    )

    with pytest.raises(PdfStreamError):
        await use_case.execute(command)

    deps["vector_store"].upsert.assert_not_called()
    deps["llm_cache"].invalidate_all.assert_not_called()
    deps["semantic_cache"].invalidate_all.assert_not_called()
    updated = deps["doc_repo"].update.await_args.args[0]
    assert updated.status == "failed"


# ---------------------------------------------------------------------------
# AC 2: 시작 전 Redis 취소 플래그 감지 시 파일 조회·실행 생략 및 done 발행·파일 정리
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_flag_value", ["1", b"1"])
async def test_qa_ac2_pre_cancelled_job_skips_file_and_execute_and_cleans_staging(
    cancel_flag_value: str | bytes,
):
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.delete = AsyncMock()

    async def fake_redis_get(key: str):
        if key == "job:job-pre-142:cancelled":
            return cancel_flag_value
        raise AssertionError(f"사전 취소된 잡이 불필요한 Redis 키를 조회함: {key}")

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock()

    consumer = IngestRequestedConsumer(
        "localhost:9092",
        redis_mock,
        KnowledgeComposition(
            ingest_use_case=use_case_mock,
            document_repo=MagicMock(),
            vector_store=MagicMock(),
        ),
    )

    raw_payload = json.dumps(
        {"jobId": "job-pre-142", "fileName": "policy.pdf", "mimeType": "application/pdf"}
    ).encode("utf-8")

    await consumer._handle_record(raw_payload)

    redis_mock.get.assert_awaited_once_with("job:job-pre-142:cancelled")
    use_case_mock.execute.assert_not_called()

    assert _extract_stream_events(redis_mock, "done") == [{"isCancelled": True}]
    assert _extract_stream_events(redis_mock, "progress") == []
    assert [
        c for c in redis_mock.xadd.await_args_list if c.args[1].get("type") == "error"
    ] == []
    assert redis_mock.xadd.await_args_list[0].args[0] == "ai:job:job-pre-142:events"
    redis_mock.delete.assert_awaited_once_with("ai:job:job-pre-142:file")


# ---------------------------------------------------------------------------
# AC 3: 다중 부모 청크 임베딩 중 2번째 청크 직전 취소 (Consumer + 실제 UseCase 연동)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qa_ac3_mid_embedding_cancel_wired_consumer_and_use_case():
    """IngestRequestedConsumer._handle_record와 실제 IngestDocumentUseCase.execute를 연동해
    2번째 부모 청크 임베딩 직전 취소 시 잔여 임베딩·업서트·캐시 무효화 중단,
    신규 문서 failed 갱신, done({"isCancelled": True}) 발행 및 스테이징 정리를 검증한다.
    """
    deps = _make_use_case_deps()
    cancel_flag = False
    cancel_lookup_count = 0

    async def embed_then_trigger_cancel(texts: list[str]) -> list[list[float]]:
        nonlocal cancel_flag
        cancel_flag = True
        return [[0.1, 0.2, 0.3] for _ in texts]

    deps["embedding_provider"].embed = AsyncMock(side_effect=embed_then_trigger_cancel)
    use_case = _build_use_case(deps)

    encoded_file = base64.b64encode(_multi_parent_content(3)).decode("utf-8")
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.delete = AsyncMock()

    async def fake_redis_get(key: str):
        nonlocal cancel_lookup_count
        if key == "job:job-mid-142:cancelled":
            cancel_lookup_count += 1
            return "1" if cancel_flag else None
        if key == "ai:job:job-mid-142:file":
            return encoded_file
        return None

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)

    consumer = IngestRequestedConsumer(
        "localhost:9092",
        redis_mock,
        KnowledgeComposition(
            ingest_use_case=use_case,
            document_repo=deps["doc_repo"],
            vector_store=deps["vector_store"],
        ),
    )

    raw_payload = json.dumps(
        {"jobId": "job-mid-142", "fileName": "large.txt", "mimeType": "text/plain"}
    ).encode("utf-8")

    await consumer._handle_record(raw_payload)

    # 1번째 부모 청크만 임베딩하고 2번째 직전 취소 감지로 중단
    assert deps["embedding_provider"].embed.await_count == 1
    deps["vector_store"].upsert.assert_not_called()
    deps["vector_store"].delete_points_by_ids.assert_not_called()
    deps["llm_cache"].invalidate_all.assert_not_called()
    deps["semantic_cache"].invalidate_all.assert_not_called()

    # 신규 문서는 pending 고착 없이 failed + 취소 메시지로 갱신
    deps["doc_repo"].update.assert_awaited_once()
    updated_doc = deps["doc_repo"].update.await_args.args[0]
    assert updated_doc.status == "failed"
    assert updated_doc.error_message == "문서 인제스트가 취소되었습니다."

    # progress는 index(90)에 도달하지 않아야 하며 error 없이 done(isCancelled=True) 발행
    progress_events = _extract_stream_events(redis_mock, "progress")
    assert {"step": "index", "progress": 90} not in progress_events
    assert _extract_stream_events(redis_mock, "done") == [{"isCancelled": True}]
    assert [
        c for c in redis_mock.xadd.await_args_list if c.args[1].get("type") == "error"
    ] == []
    redis_mock.delete.assert_awaited_once_with("ai:job:job-mid-142:file")
    # 최소 1회 이상 취소 키를 확인하고 래치 이후 불필요 재조회가 폭증하지 않았음
    assert cancel_lookup_count >= 2


@pytest.mark.asyncio
async def test_qa_ac3_boundary_cancel_before_extract_skips_progress_and_extraction():
    """save_original_file 직후 extract 직전 취소 시 extract 진행률 및 텍스트 추출을 건너뛴다."""
    deps = _make_use_case_deps()
    cancelled = False

    async def save_then_cancel(*args, **kwargs) -> None:
        nonlocal cancelled
        cancelled = True

    deps["doc_repo"].save_original_file = AsyncMock(side_effect=save_then_cancel)
    use_case = _build_use_case(deps)

    extract_called = False

    def spy_extract(content: bytes, mime_type: str) -> str:
        nonlocal extract_called
        extract_called = True
        return content.decode("utf-8")

    use_case._extract_text = spy_extract  # type: ignore[method-assign]
    progress_events: list[tuple[str, int]] = []

    async def on_progress(step: str, progress: int) -> None:
        progress_events.append((step, progress))

    command = IngestDocumentCommand(
        file_name="before_extract.txt",
        mime_type="text/plain",
        content=b"Should not extract.",
    )

    with pytest.raises(IngestCancelledError):
        await use_case.execute(command, on_progress=on_progress, is_cancelled=lambda: cancelled)

    assert extract_called is False
    assert progress_events == []
    deps["embedding_provider"].embed.assert_not_called()
    deps["vector_store"].upsert.assert_not_called()
    updated = deps["doc_repo"].update.await_args.args[0]
    assert updated.status == "failed"
    assert updated.error_message == "문서 인제스트가 취소되었습니다."


@pytest.mark.asyncio
async def test_qa_ac3_boundary_cancel_during_index_progress_skips_upsert():
    """on_progress('index', 90) 직후 취소 시 Qdrant upsert가 실행되지 않아야 한다."""
    deps = _make_use_case_deps()
    use_case = _build_use_case(deps)
    cancelled = False

    async def on_progress(step: str, progress: int) -> None:
        nonlocal cancelled
        if step == "index" and progress == 90:
            cancelled = True

    command = IngestDocumentCommand(
        file_name="index_cancel.txt",
        mime_type="text/plain",
        content=b"Single chunk.",
    )

    with pytest.raises(IngestCancelledError):
        await use_case.execute(command, on_progress=on_progress, is_cancelled=lambda: cancelled)

    deps["vector_store"].upsert.assert_not_called()
    deps["llm_cache"].invalidate_all.assert_not_called()
    deps["semantic_cache"].invalidate_all.assert_not_called()
    updated = deps["doc_repo"].update.await_args.args[0]
    assert updated.status == "failed"
    assert updated.error_message == "문서 인제스트가 취소되었습니다."


@pytest.mark.asyncio
async def test_qa_ac3_boundary_retry_failed_document_cancelled_updates_failed_message():
    """기존 failed 문서(was_processed=False) 재시도 중 취소 시
    취소 메시지로 failed 상태를 갱신한다.
    """
    deps = _make_use_case_deps()
    failed_doc = Document(
        id="doc-prev-failed",
        file_name="retry_fail.txt",
        mime_type="text/plain",
        chunk_count=0,
        status="failed",
        created_at=datetime.now(UTC),
        error_message="이전 오류",
    )
    deps["doc_repo"].find_by_id = AsyncMock(return_value=failed_doc)
    cancelled = False

    async def embed_and_cancel(texts: list[str]) -> list[list[float]]:
        nonlocal cancelled
        cancelled = True
        return [[0.1, 0.2, 0.3] for _ in texts]

    deps["embedding_provider"].embed = AsyncMock(side_effect=embed_and_cancel)
    use_case = _build_use_case(deps)

    command = IngestDocumentCommand(
        document_id="doc-prev-failed",
        file_name="retry_fail.txt",
        mime_type="text/plain",
        content=_multi_parent_content(2),
    )

    with pytest.raises(IngestCancelledError):
        await use_case.execute(command, is_cancelled=lambda: cancelled)

    deps["doc_repo"].persist.assert_not_called()
    deps["vector_store"].upsert.assert_not_called()
    deps["doc_repo"].update.assert_awaited_once()
    updated = deps["doc_repo"].update.await_args.args[0]
    assert updated.status == "failed"
    assert updated.error_message == "문서 인제스트가 취소되었습니다."


@pytest.mark.asyncio
async def test_qa_ac3_boundary_sync_callback_exception_falls_back_and_cancelled_error_propagates(
    caplog: pytest.LogCaptureFixture,
):
    deps = _make_use_case_deps()
    use_case = _build_use_case(deps)

    def sync_broken() -> bool:
        raise RuntimeError("sync check boom")

    command = IngestDocumentCommand(
        file_name="sync_fallback.txt",
        mime_type="text/plain",
        content=b"Valid text.",
    )

    with caplog.at_level("WARNING"):
        result = await use_case.execute(command, is_cancelled=sync_broken)

    assert result.status == "processed"
    assert any(r.levelname == "WARNING" for r in caplog.records)

    def sync_cancelled_error() -> bool:
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await use_case.execute(command, is_cancelled=sync_cancelled_error)


# ---------------------------------------------------------------------------
# AC 4: 기존 processed 문서 재색인 중 취소 시 문서 상태·벡터 무변경 보존
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_stage", ["after_extract", "mid_embed", "before_upsert"])
async def test_qa_ac4_reindex_processed_document_cancelled_preserves_status_and_vectors(
    cancel_stage: str,
):
    deps = _make_use_case_deps()
    existing = Document(
        id="doc-processed-142",
        file_name="manual.txt",
        mime_type="text/plain",
        chunk_count=5,
        status="processed",
        created_at=datetime.now(UTC),
        error_message="이전 경고 유지",
    )
    deps["doc_repo"].find_by_id = AsyncMock(return_value=existing)
    deps["vector_store"].find_point_ids_by_document_id = AsyncMock(
        return_value=[f"old-pt-{i}" for i in range(5)]
    )
    use_case = _build_use_case(deps)
    cancelled = False

    if cancel_stage == "after_extract":
        original_extract = use_case._extract_text

        def extract_and_cancel(content: bytes, mime_type: str) -> str:
            nonlocal cancelled
            cancelled = True
            return original_extract(content, mime_type)

        use_case._extract_text = extract_and_cancel  # type: ignore[method-assign]
    elif cancel_stage == "mid_embed":

        async def embed_and_cancel(texts: list[str]) -> list[list[float]]:
            nonlocal cancelled
            cancelled = True
            return [[0.1, 0.2, 0.3] for _ in texts]

        deps["embedding_provider"].embed = AsyncMock(side_effect=embed_and_cancel)
    elif cancel_stage == "before_upsert":

        async def find_points_and_cancel(doc_id: str) -> list[str]:
            nonlocal cancelled
            cancelled = True
            return [f"old-pt-{i}" for i in range(5)]

        deps["vector_store"].find_point_ids_by_document_id = AsyncMock(
            side_effect=find_points_and_cancel
        )

    command = IngestDocumentCommand(
        document_id="doc-processed-142",
        file_name="manual.txt",
        mime_type="text/plain",
        content=_multi_parent_content(3),
    )

    with pytest.raises(IngestCancelledError):
        await use_case.execute(command, is_cancelled=lambda: cancelled)

    deps["vector_store"].upsert.assert_not_called()
    deps["vector_store"].delete_points_by_ids.assert_not_called()
    deps["vector_store"].delete_by_document_id.assert_not_called()
    deps["doc_repo"].update.assert_not_called()
    deps["llm_cache"].invalidate_all.assert_not_called()
    deps["semantic_cache"].invalidate_all.assert_not_called()
    # 원본 도메인 객체 자체도 변경되지 않음
    assert existing.status == "processed"
    assert existing.chunk_count == 5
    assert existing.error_message == "이전 경고 유지"


# ---------------------------------------------------------------------------
# AC 5: Redis 취소 키 조회 일시 오류 시 Fail-Open 및 정상 완료 / 복구 후 취소 감지
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qa_ac5_redis_connection_error_fails_open_with_real_use_case(
    caplog: pytest.LogCaptureFixture,
):
    deps = _make_use_case_deps()
    use_case = _build_use_case(deps)
    encoded_file = base64.b64encode(b"Fail-open content for full ingest.").decode("utf-8")

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.delete = AsyncMock()

    async def fake_redis_get(key: str):
        if key == "job:job-failopen-142:cancelled":
            raise ConnectionError("Redis transient disconnect")
        if key == "ai:job:job-failopen-142:file":
            return encoded_file
        return None

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)

    consumer = IngestRequestedConsumer(
        "localhost:9092",
        redis_mock,
        KnowledgeComposition(
            ingest_use_case=use_case,
            document_repo=deps["doc_repo"],
            vector_store=deps["vector_store"],
        ),
    )

    raw_payload = json.dumps(
        {"jobId": "job-failopen-142", "fileName": "ok.txt", "mimeType": "text/plain"}
    ).encode("utf-8")

    with caplog.at_level("WARNING"):
        await consumer._handle_record(raw_payload)

    assert any(r.levelname == "WARNING" for r in caplog.records)
    deps["vector_store"].upsert.assert_awaited_once()
    deps["llm_cache"].invalidate_all.assert_awaited_once()
    deps["semantic_cache"].invalidate_all.assert_awaited_once()
    assert _extract_stream_events(redis_mock, "done") == [
        {"documentId": "doc-qa-142", "chunkCount": 1}
    ]
    assert [
        c for c in redis_mock.xadd.await_args_list if c.args[1].get("type") == "error"
    ] == []
    redis_mock.delete.assert_awaited_once_with("ai:job:job-failopen-142:file")


@pytest.mark.asyncio
async def test_qa_ac5_transient_redis_error_does_not_disable_subsequent_cancel_detection(
    caplog: pytest.LogCaptureFixture,
):
    """첫 취소 조회가 ConnectionError로 실패(Fail-Open)해도 이후 Redis 복구 시 취소를 감지한다."""
    deps = _make_use_case_deps()
    use_case = _build_use_case(deps)
    encoded_file = base64.b64encode(_multi_parent_content(3)).decode("utf-8")

    cancel_calls = 0

    async def fake_redis_get(key: str):
        nonlocal cancel_calls
        if key == "job:job-recover-142:cancelled":
            cancel_calls += 1
            if cancel_calls == 1:
                raise ConnectionError("initial blip")
            if cancel_calls >= 3:
                return "1"
            return None
        if key == "ai:job:job-recover-142:file":
            return encoded_file
        return None

    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.delete = AsyncMock()
    redis_mock.get = AsyncMock(side_effect=fake_redis_get)

    consumer = IngestRequestedConsumer(
        "localhost:9092",
        redis_mock,
        KnowledgeComposition(
            ingest_use_case=use_case,
            document_repo=deps["doc_repo"],
            vector_store=deps["vector_store"],
        ),
    )

    with caplog.at_level("WARNING"):
        await consumer._process(
            IngestRequestedMessage(
                job_id="job-recover-142",
                file_name="recover.txt",
                mime_type="text/plain",
            )
        )

    assert any(r.levelname == "WARNING" for r in caplog.records)
    deps["vector_store"].upsert.assert_not_called()
    assert _extract_stream_events(redis_mock, "done") == [{"isCancelled": True}]


# ---------------------------------------------------------------------------
# AC 6: QdrantVectorAdapter 다중 페이지 scroll 순회 및 정렬·라우터·재색인 연동
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qa_ac6_all_three_scroll_methods_paginate_and_preserve_order():
    mock_client = MagicMock()
    adapter = QdrantVectorAdapter(client=mock_client, vector_size=1536)

    # 1) find_point_ids_by_document_id
    mock_client.scroll = AsyncMock(
        side_effect=[
            ([MagicMock(id="pt-1"), MagicMock(id="pt-2")], "page-2"),
            ([MagicMock(id="pt-3")], None),
        ]
    )
    point_ids = await adapter.find_point_ids_by_document_id("doc-scroll")
    assert point_ids == ["pt-1", "pt-2", "pt-3"]
    doc_filter = Filter(
        must=[FieldCondition(key="documentId", match=MatchValue(value="doc-scroll"))]
    )
    assert mock_client.scroll.await_args_list == [
        call(
            collection_name=adapter._collection_name,
            scroll_filter=doc_filter,
            limit=10_000,
            with_payload=False,
            with_vectors=False,
        ),
        call(
            collection_name=adapter._collection_name,
            scroll_filter=doc_filter,
            limit=10_000,
            with_payload=False,
            with_vectors=False,
            offset="page-2",
        ),
    ]

    # 2) find_chunks_by_document_id
    mock_client.scroll = AsyncMock(
        side_effect=[
            ([_make_chunk_record("p3", document_id="doc-scroll", chunk_index=3)], "page-2"),
            (
                [
                    _make_chunk_record("p1", document_id="doc-scroll", chunk_index=1),
                    _make_chunk_record("p0", document_id="doc-scroll", chunk_index=0),
                    _make_chunk_record("p2", document_id="doc-scroll", chunk_index=2),
                ],
                None,
            ),
        ]
    )
    chunks = await adapter.find_chunks_by_document_id("doc-scroll")
    assert [c.metadata.chunk_index for c in chunks] == [0, 1, 2, 3]
    assert all(c.score == DOCUMENT_LOOKUP_SCORE for c in chunks)
    assert "offset" not in mock_client.scroll.await_args_list[0].kwargs
    assert mock_client.scroll.await_args_list[1].kwargs["offset"] == "page-2"

    # 3) find_by_parent_chunk_ids
    mock_client.scroll = AsyncMock(
        side_effect=[
            (
                [
                    _make_chunk_record(
                        "p4", document_id="doc-scroll", chunk_index=4, parent_chunk_id="par-b"
                    )
                ],
                "page-2",
            ),
            (
                [
                    _make_chunk_record(
                        "p2", document_id="doc-scroll", chunk_index=2, parent_chunk_id="par-a"
                    )
                ],
                None,
            ),
        ]
    )
    parent_chunks = await adapter.find_by_parent_chunk_ids(["par-a", "par-b"])
    assert [c.metadata.chunk_index for c in parent_chunks] == [2, 4]
    assert all(c.score == PARENT_LOOKUP_SCORE for c in parent_chunks)
    parent_filter = Filter(
        must=[FieldCondition(key="parentChunkId", match=MatchAny(any=["par-a", "par-b"]))]
    )
    assert mock_client.scroll.await_args_list == [
        call(
            collection_name=adapter._collection_name,
            scroll_filter=parent_filter,
            limit=10_000,
            with_payload=True,
        ),
        call(
            collection_name=adapter._collection_name,
            scroll_filter=parent_filter,
            limit=10_000,
            with_payload=True,
            offset="page-2",
        ),
    ]


@pytest.mark.asyncio
async def test_qa_ac6_numeric_zero_next_offset_does_not_terminate_pagination_early():
    """정수 0 커서(falsy이지만 None이 아님)도 유효한 next_page_offset으로 계속 순회한다."""
    mock_client = MagicMock()
    adapter = QdrantVectorAdapter(client=mock_client, vector_size=1536)
    mock_client.scroll = AsyncMock(
        side_effect=[
            ([MagicMock(id="pt-a")], 0),
            ([MagicMock(id="pt-b")], None),
        ]
    )

    point_ids = await adapter.find_point_ids_by_document_id("doc-zero-offset")

    assert point_ids == ["pt-a", "pt-b"]
    assert mock_client.scroll.await_count == 2
    assert "offset" not in mock_client.scroll.await_args_list[0].kwargs
    assert mock_client.scroll.await_args_list[1].kwargs["offset"] == 0


@pytest.mark.asyncio
async def test_qa_ac6_empty_scroll_results_return_empty_lists():
    mock_client = MagicMock()
    adapter = QdrantVectorAdapter(client=mock_client, vector_size=1536)
    mock_client.scroll = AsyncMock(return_value=([], None))

    assert await adapter.find_point_ids_by_document_id("doc-empty") == []
    assert await adapter.find_chunks_by_document_id("doc-empty") == []
    assert await adapter.find_by_parent_chunk_ids(["missing-parent"]) == []
    assert mock_client.scroll.await_count == 3


@pytest.mark.asyncio
async def test_qa_ac6_list_chunks_router_returns_all_sorted_chunks_across_scroll_pages():
    mock_client = MagicMock()
    adapter = QdrantVectorAdapter(client=mock_client, vector_size=1536)
    mock_client.scroll = AsyncMock(
        side_effect=[
            ([_make_chunk_record("p2", document_id="doc-ui", chunk_index=2)], "page-2"),
            (
                [
                    _make_chunk_record("p0", document_id="doc-ui", chunk_index=0),
                    _make_chunk_record("p1", document_id="doc-ui", chunk_index=1),
                ],
                None,
            ),
        ]
    )

    response = await list_chunks("doc-ui", adapter)

    assert [(c.chunk_index, c.text) for c in response] == [
        (0, "chunk-text-0"),
        (1, "chunk-text-1"),
        (2, "chunk-text-2"),
    ]


@pytest.mark.asyncio
async def test_qa_ac6_reindex_prunes_stale_points_from_second_scroll_page():
    """재색인 시 2번째 scroll 페이지에 존재하는 구버전 포인트 ID까지 누락 없이 정리한다."""
    doc_id = "doc-reindex-scroll"
    p0 = _child_point_id(doc_id, 0)
    stale_page1 = _child_point_id(doc_id, 1)
    stale_page2 = _child_point_id(doc_id, 2)

    mock_client = MagicMock()
    mock_client.scroll = AsyncMock(
        side_effect=[
            ([MagicMock(id=p0), MagicMock(id=stale_page1)], "page-2"),
            ([MagicMock(id=stale_page2)], None),
        ]
    )
    mock_client.upsert = AsyncMock()
    mock_client.delete = AsyncMock()
    adapter = QdrantVectorAdapter(client=mock_client, vector_size=3)

    deps = _make_use_case_deps()
    deps["vector_store"] = adapter
    deps["doc_repo"].find_by_id = AsyncMock(
        return_value=Document(
            id=doc_id,
            file_name="shrunk.txt",
            mime_type="text/plain",
            chunk_count=3,
            status="processed",
            created_at=datetime.now(UTC),
        )
    )
    use_case = _build_use_case(deps)

    result = await use_case.execute(
        IngestDocumentCommand(
            document_id=doc_id,
            file_name="shrunk.txt",
            mime_type="text/plain",
            content=b"Short single chunk after reindex.",
        )
    )

    assert result.status == "processed"
    assert result.chunk_count == 1
    mock_client.delete.assert_awaited_once_with(
        collection_name=adapter._collection_name,
        points_selector=PointIdsList(points=[stale_page1, stale_page2]),
    )


# ---------------------------------------------------------------------------
# AC 7: 동일/순환 next_offset 반복 반환 시 무한 루프 차단 및 WARNING 로그
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qa_ac7_repeated_stuck_cursor_breaks_loop_and_logs_warning(
    caplog: pytest.LogCaptureFixture,
):
    mock_client = MagicMock()
    adapter = QdrantVectorAdapter(client=mock_client, vector_size=1536)
    mock_client.scroll = AsyncMock(
        side_effect=[
            ([_make_chunk_record("p1", document_id="doc-stuck", chunk_index=1)], "stuck-cursor"),
            ([_make_chunk_record("p0", document_id="doc-stuck", chunk_index=0)], "stuck-cursor"),
            ([_make_chunk_record("p2", document_id="doc-stuck", chunk_index=2)], None),
        ]
    )

    with caplog.at_level("WARNING"):
        chunks = await adapter.find_chunks_by_document_id("doc-stuck")

    assert [c.metadata.chunk_index for c in chunks] == [0, 1]
    assert mock_client.scroll.await_count == 2
    assert any(r.levelname == "WARNING" for r in caplog.records)


@pytest.mark.asyncio
async def test_qa_ac7_cyclic_cursors_break_loop_and_log_warning(
    caplog: pytest.LogCaptureFixture,
):
    """비연속 순환 커서(cursor-A -> cursor-B -> cursor-A)도
    seen_offsets 가드로 안전하게 중단한다.
    """
    mock_client = MagicMock()
    adapter = QdrantVectorAdapter(client=mock_client, vector_size=1536)
    mock_client.scroll = AsyncMock(
        side_effect=[
            ([MagicMock(id="pt-1")], "cursor-A"),
            ([MagicMock(id="pt-2")], "cursor-B"),
            ([MagicMock(id="pt-3")], "cursor-A"),
            ([MagicMock(id="pt-4")], None),
        ]
    )

    with caplog.at_level("WARNING"):
        point_ids = await adapter.find_point_ids_by_document_id("doc-cycle")

    assert point_ids == ["pt-1", "pt-2", "pt-3"]
    assert mock_client.scroll.await_count == 3
    assert any(r.levelname == "WARNING" for r in caplog.records)
