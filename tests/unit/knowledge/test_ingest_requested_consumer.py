import base64
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.asyncio import Redis

from ai_service.knowledge.application.ingest_document_use_case import (
    IngestCancelledError,
    IngestDocumentUseCase,
)
from ai_service.knowledge.infrastructure.messaging.ingest_requested_consumer import (
    IngestRequestedConsumer,
    IngestRequestedMessage,
)
from ai_service.knowledge.knowledge_composition import KnowledgeComposition
from ai_service.knowledge.schemas import Document


@pytest.mark.asyncio
async def test_ingest_requested_consumer_publishes_progress_and_done():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    encoded_file = base64.b64encode(b"Sample file content").decode("utf-8")

    async def fake_redis_get(key: str):
        if key == "ai:job:test-job-ingest-1:file":
            return encoded_file
        return None

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)
    redis_mock.delete = AsyncMock()

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    received_is_cancelled = []

    async def fake_execute(command, on_progress=None, is_cancelled=None):
        received_is_cancelled.append(is_cancelled)
        if on_progress:
            await on_progress("extract", 20)
            await on_progress("chunk", 45)
            await on_progress("embed", 70)
            await on_progress("index", 90)
        return Document(
            id="doc-999",
            file_name=command.file_name,
            mime_type=command.mime_type,
            chunk_count=3,
            status="processed",
            created_at=datetime.now(UTC),
        )

    use_case_mock.execute.side_effect = fake_execute

    composition = KnowledgeComposition(
        ingest_use_case=use_case_mock,
        document_repo=MagicMock(),
        vector_store=MagicMock(),
    )

    consumer = IngestRequestedConsumer("localhost:9092", redis_mock, composition)

    message = IngestRequestedMessage(
        job_id="test-job-ingest-1",
        file_name="test.txt",
        mime_type="text/plain",
    )

    await consumer._process(message)

    assert len(received_is_cancelled) == 1
    assert callable(received_is_cancelled[0])

    # progress 이벤트 4개가 순차적으로 발행되었는지 확인
    progress_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "progress"
    ]
    assert len(progress_calls) == 4

    assert json.loads(progress_calls[0].args[1]["data"]) == {"step": "extract", "progress": 20}
    assert json.loads(progress_calls[1].args[1]["data"]) == {"step": "chunk", "progress": 45}
    assert json.loads(progress_calls[2].args[1]["data"]) == {"step": "embed", "progress": 70}
    assert json.loads(progress_calls[3].args[1]["data"]) == {"step": "index", "progress": 90}

    # done 이벤트 발행 확인
    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    assert len(done_calls) == 1
    assert json.loads(done_calls[0].args[1]["data"]) == {
        "documentId": "doc-999",
        "chunkCount": 3,
    }


@pytest.mark.asyncio
async def test_ingest_requested_consumer_publishes_error_on_missing_file():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    redis_mock.get = AsyncMock(return_value=None)
    redis_mock.delete = AsyncMock()

    composition = KnowledgeComposition(
        ingest_use_case=MagicMock(spec=IngestDocumentUseCase),
        document_repo=MagicMock(),
        vector_store=MagicMock(),
    )

    consumer = IngestRequestedConsumer("localhost:9092", redis_mock, composition)

    raw_payload = json.dumps(
        {"jobId": "test-job-fail", "fileName": "missing.txt", "mimeType": "text/plain"}
    ).encode("utf-8")

    await consumer._handle_record(raw_payload)

    # error 이벤트 발행 확인
    error_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "error"
    ]
    assert len(error_calls) == 1
    assert "업로드된 파일을 찾을 수 없습니다" in error_calls[0].args[1]["data"]


@pytest.mark.asyncio
async def test_ingest_requested_consumer_skips_file_and_execute_when_pre_cancelled():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()

    async def fake_redis_get(key: str):
        if key == "job:test-job-pre-cancel:cancelled":
            return "1"
        raise AssertionError(f"취소된 잡에서 예상치 못한 Redis 키 조회: {key}")

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)
    redis_mock.delete = AsyncMock()

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)
    use_case_mock.execute = AsyncMock()

    composition = KnowledgeComposition(
        ingest_use_case=use_case_mock,
        document_repo=MagicMock(),
        vector_store=MagicMock(),
    )

    consumer = IngestRequestedConsumer("localhost:9092", redis_mock, composition)

    raw_payload = json.dumps(
        {"jobId": "test-job-pre-cancel", "fileName": "doc.pdf", "mimeType": "application/pdf"}
    ).encode("utf-8")

    await consumer._handle_record(raw_payload)

    redis_mock.get.assert_awaited_once_with("job:test-job-pre-cancel:cancelled")
    use_case_mock.execute.assert_not_called()

    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    error_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "error"
    ]
    assert len(done_calls) == 1
    assert json.loads(done_calls[0].args[1]["data"]) == {"isCancelled": True}
    assert error_calls == []
    redis_mock.delete.assert_awaited_once_with("ai:job:test-job-pre-cancel:file")


@pytest.mark.asyncio
async def test_ingest_requested_consumer_publishes_cancelled_done_on_ingest_cancelled_error():
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    encoded_file = base64.b64encode(b"Sample content").decode("utf-8")
    cancel_flag = False
    cancel_get_count = 0

    async def fake_redis_get(key: str):
        nonlocal cancel_get_count
        if key == "job:test-job-mid-cancel:cancelled":
            cancel_get_count += 1
            return "1" if cancel_flag else None
        if key == "ai:job:test-job-mid-cancel:file":
            return encoded_file
        return None

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)
    redis_mock.delete = AsyncMock()

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)

    async def fake_execute(command, on_progress=None, is_cancelled=None):
        nonlocal cancel_flag
        assert is_cancelled is not None
        assert await is_cancelled() is False
        cancel_flag = True
        assert await is_cancelled() is True
        # 래치(was_cancelled)가 동작해 이후 호출은 Redis를 재조회하지 않아야 함
        assert await is_cancelled() is True
        raise IngestCancelledError("문서 인제스트가 취소되었습니다.")

    use_case_mock.execute.side_effect = fake_execute

    composition = KnowledgeComposition(
        ingest_use_case=use_case_mock,
        document_repo=MagicMock(),
        vector_store=MagicMock(),
    )

    consumer = IngestRequestedConsumer("localhost:9092", redis_mock, composition)

    raw_payload = json.dumps(
        {"jobId": "test-job-mid-cancel", "fileName": "doc.txt", "mimeType": "text/plain"}
    ).encode("utf-8")

    await consumer._handle_record(raw_payload)

    # 시작 전(False) + 실행 중 1회(False) + 취소 감지(True) = 3회, 래치 후 재조회 없음
    assert cancel_get_count == 3

    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    error_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "error"
    ]
    assert len(done_calls) == 1
    assert json.loads(done_calls[0].args[1]["data"]) == {"isCancelled": True}
    assert error_calls == []
    redis_mock.delete.assert_awaited_once_with("ai:job:test-job-mid-cancel:file")


@pytest.mark.asyncio
async def test_ingest_requested_consumer_falls_back_open_on_redis_cancel_check_error(
    caplog: pytest.LogCaptureFixture,
):
    redis_mock = MagicMock(spec=Redis)
    redis_mock.xadd = AsyncMock()
    encoded_file = base64.b64encode(b"Sample content").decode("utf-8")

    async def fake_redis_get(key: str):
        if key == "job:test-job-redis-err:cancelled":
            raise ConnectionError("Redis temporary disconnect")
        if key == "ai:job:test-job-redis-err:file":
            return encoded_file
        return None

    redis_mock.get = AsyncMock(side_effect=fake_redis_get)
    redis_mock.delete = AsyncMock()

    use_case_mock = MagicMock(spec=IngestDocumentUseCase)

    async def fake_execute(command, on_progress=None, is_cancelled=None):
        assert is_cancelled is not None
        assert await is_cancelled() is False
        return Document(
            id="doc-fallback-ok",
            file_name=command.file_name,
            mime_type=command.mime_type,
            chunk_count=2,
            status="processed",
            created_at=datetime.now(UTC),
        )

    use_case_mock.execute.side_effect = fake_execute

    composition = KnowledgeComposition(
        ingest_use_case=use_case_mock,
        document_repo=MagicMock(),
        vector_store=MagicMock(),
    )

    consumer = IngestRequestedConsumer("localhost:9092", redis_mock, composition)

    raw_payload = json.dumps(
        {"jobId": "test-job-redis-err", "fileName": "doc.txt", "mimeType": "text/plain"}
    ).encode("utf-8")

    with caplog.at_level("WARNING"):
        await consumer._handle_record(raw_payload)

    assert any(record.levelname == "WARNING" for record in caplog.records)

    done_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "done"
    ]
    error_calls = [
        call
        for call in redis_mock.xadd.await_args_list
        if call.args[1].get("type") == "error"
    ]
    assert len(done_calls) == 1
    assert json.loads(done_calls[0].args[1]["data"]) == {
        "documentId": "doc-fallback-ok",
        "chunkCount": 2,
    }
    assert error_calls == []
    redis_mock.delete.assert_awaited_once_with("ai:job:test-job-redis-err:file")
