from unittest.mock import AsyncMock, MagicMock, call

import pytest
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue, PointIdsList

from ai_service.knowledge.repository import (
    DOCUMENT_LOOKUP_SCORE,
    PARENT_LOOKUP_SCORE,
    QdrantVectorAdapter,
)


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
        "text": f"chunk-{chunk_index}",
        "documentId": document_id,
        "fileName": "sample.pdf",
        "chunkIndex": chunk_index,
        "charCount": len(f"chunk-{chunk_index}"),
        "parentText": f"parent-text-{parent_chunk_id}",
        "parentChunkId": parent_chunk_id,
    }
    return record


@pytest.fixture
def mock_qdrant_client():
    return MagicMock()


@pytest.mark.asyncio
async def test_find_point_ids_by_document_id(mock_qdrant_client):
    adapter = QdrantVectorAdapter(client=mock_qdrant_client, vector_size=1536)

    record1 = MagicMock()
    record1.id = "uuid-point-1"
    record2 = MagicMock()
    record2.id = "uuid-point-2"

    mock_qdrant_client.scroll = AsyncMock(return_value=([record1, record2], None))

    point_ids = await adapter.find_point_ids_by_document_id("doc-123")

    assert point_ids == ["uuid-point-1", "uuid-point-2"]
    mock_qdrant_client.scroll.assert_awaited_once_with(
        collection_name=adapter._collection_name,
        scroll_filter=Filter(
            must=[FieldCondition(key="documentId", match=MatchValue(value="doc-123"))]
        ),
        limit=10_000,
        with_payload=False,
        with_vectors=False,
    )


@pytest.mark.asyncio
async def test_find_point_ids_by_document_id_paginates_all_pages(mock_qdrant_client):
    adapter = QdrantVectorAdapter(client=mock_qdrant_client, vector_size=1536)

    r1, r2, r3, r4 = (MagicMock(id=f"uuid-{i}") for i in range(1, 5))
    mock_qdrant_client.scroll = AsyncMock(
        side_effect=[
            ([r1, r2], "page-2"),
            ([r3], "page-3"),
            ([r4], None),
        ]
    )

    point_ids = await adapter.find_point_ids_by_document_id("doc-large")

    assert point_ids == ["uuid-1", "uuid-2", "uuid-3", "uuid-4"]
    expected_filter = Filter(
        must=[FieldCondition(key="documentId", match=MatchValue(value="doc-large"))]
    )
    assert mock_qdrant_client.scroll.await_args_list == [
        call(
            collection_name=adapter._collection_name,
            scroll_filter=expected_filter,
            limit=10_000,
            with_payload=False,
            with_vectors=False,
        ),
        call(
            collection_name=adapter._collection_name,
            scroll_filter=expected_filter,
            limit=10_000,
            with_payload=False,
            with_vectors=False,
            offset="page-2",
        ),
        call(
            collection_name=adapter._collection_name,
            scroll_filter=expected_filter,
            limit=10_000,
            with_payload=False,
            with_vectors=False,
            offset="page-3",
        ),
    ]


@pytest.mark.asyncio
async def test_find_chunks_by_document_id_paginates_and_sorts(mock_qdrant_client):
    adapter = QdrantVectorAdapter(client=mock_qdrant_client, vector_size=1536)

    page1 = [
        _make_chunk_record("p2", document_id="doc-multi", chunk_index=2),
        _make_chunk_record("p0", document_id="doc-multi", chunk_index=0),
    ]
    page2 = [
        _make_chunk_record("p3", document_id="doc-multi", chunk_index=3),
        _make_chunk_record("p1", document_id="doc-multi", chunk_index=1),
    ]
    mock_qdrant_client.scroll = AsyncMock(side_effect=[(page1, "page-2"), (page2, None)])

    chunks = await adapter.find_chunks_by_document_id("doc-multi")

    assert [c.metadata.chunk_index for c in chunks] == [0, 1, 2, 3]
    assert [c.text for c in chunks] == ["chunk-0", "chunk-1", "chunk-2", "chunk-3"]
    assert all(c.score == DOCUMENT_LOOKUP_SCORE for c in chunks)

    expected_filter = Filter(
        must=[FieldCondition(key="documentId", match=MatchValue(value="doc-multi"))]
    )
    assert mock_qdrant_client.scroll.await_args_list == [
        call(
            collection_name=adapter._collection_name,
            scroll_filter=expected_filter,
            limit=10_000,
            with_payload=True,
        ),
        call(
            collection_name=adapter._collection_name,
            scroll_filter=expected_filter,
            limit=10_000,
            with_payload=True,
            offset="page-2",
        ),
    ]


@pytest.mark.asyncio
async def test_find_by_parent_chunk_ids_paginates_and_sorts(mock_qdrant_client):
    adapter = QdrantVectorAdapter(client=mock_qdrant_client, vector_size=1536)

    page1 = [_make_chunk_record("p2", document_id="doc-1", chunk_index=2, parent_chunk_id="par-2")]
    page2 = [
        _make_chunk_record("p0", document_id="doc-1", chunk_index=0, parent_chunk_id="par-1"),
        _make_chunk_record("p1", document_id="doc-1", chunk_index=1, parent_chunk_id="par-1"),
    ]
    mock_qdrant_client.scroll = AsyncMock(side_effect=[(page1, "cursor-2"), (page2, None)])

    chunks = await adapter.find_by_parent_chunk_ids(["par-1", "par-2"])

    assert [c.metadata.chunk_index for c in chunks] == [0, 1, 2]
    assert all(c.score == PARENT_LOOKUP_SCORE for c in chunks)

    expected_filter = Filter(
        must=[FieldCondition(key="parentChunkId", match=MatchAny(any=["par-1", "par-2"]))]
    )
    assert mock_qdrant_client.scroll.await_args_list == [
        call(
            collection_name=adapter._collection_name,
            scroll_filter=expected_filter,
            limit=10_000,
            with_payload=True,
        ),
        call(
            collection_name=adapter._collection_name,
            scroll_filter=expected_filter,
            limit=10_000,
            with_payload=True,
            offset="cursor-2",
        ),
    ]


@pytest.mark.asyncio
async def test_find_by_parent_chunk_ids_empty_returns_empty_without_scrolling(mock_qdrant_client):
    adapter = QdrantVectorAdapter(client=mock_qdrant_client, vector_size=1536)
    mock_qdrant_client.scroll = AsyncMock()

    chunks = await adapter.find_by_parent_chunk_ids([])

    assert chunks == []
    mock_qdrant_client.scroll.assert_not_called()


@pytest.mark.asyncio
async def test_scroll_all_guards_against_repeated_offset_infinite_loop(
    mock_qdrant_client, caplog: pytest.LogCaptureFixture
):
    adapter = QdrantVectorAdapter(client=mock_qdrant_client, vector_size=1536)

    r1, r2, r3 = (MagicMock(id=f"uuid-{i}") for i in range(1, 4))
    mock_qdrant_client.scroll = AsyncMock(
        side_effect=[
            ([r1], "stuck-cursor"),
            ([r2], "stuck-cursor"),
            ([r3], None),
        ]
    )

    with caplog.at_level("WARNING"):
        point_ids = await adapter.find_point_ids_by_document_id("doc-stuck")

    assert point_ids == ["uuid-1", "uuid-2"]
    assert mock_qdrant_client.scroll.await_count == 2
    assert any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
async def test_delete_points_by_ids_with_points(mock_qdrant_client):
    adapter = QdrantVectorAdapter(client=mock_qdrant_client, vector_size=1536)
    mock_qdrant_client.delete = AsyncMock()

    await adapter.delete_points_by_ids(["point-1", "point-2"])

    mock_qdrant_client.delete.assert_awaited_once_with(
        collection_name=adapter._collection_name,
        points_selector=PointIdsList(points=["point-1", "point-2"]),
    )


@pytest.mark.asyncio
async def test_delete_points_by_ids_with_empty_list(mock_qdrant_client):
    adapter = QdrantVectorAdapter(client=mock_qdrant_client, vector_size=1536)
    mock_qdrant_client.delete = AsyncMock()

    await adapter.delete_points_by_ids([])

    mock_qdrant_client.delete.assert_not_called()
