import logging
import uuid
from datetime import UTC, datetime
from typing import Any, cast

from bson import ObjectId
from gridfs.errors import NoFile
from motor.motor_asyncio import AsyncIOMotorDatabase, AsyncIOMotorGridFSBucket
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    VectorParams,
)

from ai_service.knowledge.schemas import (
    Document,
    DocumentProps,
    SimilaritySearchResult,
    VectorDocument,
    VectorDocumentMetadata,
)

logger = logging.getLogger(__name__)

COLLECTION_NAME = "knowledge_documents"
VECTOR_COLLECTION_NAME = "knowledge_chunks"

PARENT_LOOKUP_SCORE = 0.5
DOCUMENT_LOOKUP_SCORE = 1.0
_SCROLL_PAGE_LIMIT = 10_000


class DocumentRepository:
    def __init__(self, db: AsyncIOMotorDatabase[dict[str, Any]]) -> None:
        self._collection = db[COLLECTION_NAME]
        self._gridfs = AsyncIOMotorGridFSBucket(db, bucket_name="knowledge_files")

    async def save_original_file(
        self, document_id: str, content: bytes, file_name: str, mime_type: str
    ) -> None:
        """업로드된 원본 파일을 GridFS에 안전하게 저장한다.

        새 파일을 먼저 업로드한 뒤 이전 리비전만 정리하여, 업로드 실패 시
        기존 원본 파일이 유실되지 않도록 한다.
        """
        new_file_id = await self._gridfs.upload_from_stream(
            document_id,
            content,
            metadata={"fileName": file_name, "mimeType": mime_type},
        )
        try:
            await self._delete_original_file(document_id, exclude_id=new_file_id)
        except Exception:
            logger.warning(
                "원본 파일 구버전 정리 실패 (무시하고 계속 진행): document_id=%s, new_file_id=%s",
                document_id,
                new_file_id,
                exc_info=True,
            )

    async def get_original_file(self, document_id: str) -> tuple[bytes, str, str] | None:
        """(content, file_name, mime_type)를 반환한다. 원본이 없으면 None."""
        try:
            stream = await self._gridfs.open_download_stream_by_name(document_id)
        except NoFile:
            return None
        content: bytes = await stream.read()
        metadata = stream.metadata or {}
        return (
            content,
            metadata.get("fileName", document_id),
            metadata.get("mimeType", "application/octet-stream"),
        )

    async def _delete_original_file(
        self, document_id: str, exclude_id: Any | None = None
    ) -> None:
        async for grid_out in self._gridfs.find({"filename": document_id}):
            if exclude_id is not None and grid_out._id == exclude_id:
                continue
            await self._gridfs.delete(grid_out._id)

    async def persist(self, document: Document) -> Document:
        record: dict[str, Any] = {
            "fileName": document.file_name,
            "mimeType": document.mime_type,
            "status": document.status,
            "chunkCount": document.chunk_count,
            "createdAt": document.created_at,
            "errorMessage": document.error_message,
        }
        result = await self._collection.insert_one(record)
        return self._to_domain({**record, "_id": result.inserted_id})

    async def find_by_id(self, id: str) -> Document | None:
        if not ObjectId.is_valid(id):
            return None
        record = await self._collection.find_one({"_id": ObjectId(id)})
        return self._to_domain(record) if record else None

    async def find_all(self) -> list[Document]:
        cursor = self._collection.find().sort("createdAt", -1)
        records = await cursor.to_list(length=None)
        return [self._to_domain(r) for r in records]

    async def update(self, document: Document) -> Document:
        await self._collection.update_one(
            {"_id": ObjectId(document.id)},
            {
                "$set": {
                    "status": document.status,
                    "chunkCount": document.chunk_count,
                    "errorMessage": document.error_message,
                }
            },
        )
        return document

    async def remove(self, id: str) -> bool:
        if not ObjectId.is_valid(id):
            return False
        await self._delete_original_file(id)
        result = await self._collection.delete_one({"_id": ObjectId(id)})
        deleted_count = getattr(result, "deleted_count", None)
        if isinstance(deleted_count, int) and not isinstance(deleted_count, bool):
            return deleted_count > 0
        return True

    @staticmethod
    def _to_domain(record: dict[str, Any]) -> Document:
        return Document.restore(
            DocumentProps(
                id=str(record["_id"]) if record.get("_id") is not None else None,
                file_name=record["fileName"],
                mime_type=record["mimeType"],
                status=record["status"],
                chunk_count=record["chunkCount"],
                created_at=record.get("createdAt") or datetime.now(UTC),
                error_message=record.get("errorMessage"),
            )
        )


def _to_point_id(raw_id: str) -> str:
    return str(uuid.UUID(hex=raw_id[:32]))


def _to_metadata(payload: dict[str, object]) -> VectorDocumentMetadata:
    return VectorDocumentMetadata(
        document_id=str(payload["documentId"]),
        file_name=str(payload["fileName"]),
        chunk_index=int(payload["chunkIndex"]),  # type: ignore[call-overload]
        char_count=payload.get("charCount"),  # type: ignore[arg-type]
        parent_text=payload.get("parentText"),  # type: ignore[arg-type]
        parent_chunk_id=payload.get("parentChunkId"),  # type: ignore[arg-type]
    )


class QdrantVectorAdapter:
    def __init__(
        self,
        client: AsyncQdrantClient,
        vector_size: int,
        collection_name: str = VECTOR_COLLECTION_NAME,
    ) -> None:
        self._client = client
        self._vector_size = vector_size
        self._collection_name = collection_name

    async def ensure_collection(self) -> None:
        exists = await self._client.collection_exists(self._collection_name)
        if not exists:
            await self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(size=self._vector_size, distance=Distance.COSINE),
            )
            logger.info(
                "Qdrant 컬렉션 생성 완료: %s (%d차원)", self._collection_name, self._vector_size
            )

        for field_name in ("documentId", "parentChunkId"):
            try:
                await self._client.create_payload_index(
                    self._collection_name,
                    field_name=field_name,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug("payload 인덱스(%s) 생성 건너뜀: %s", field_name, e)

        try:
            await self._client.create_payload_index(
                self._collection_name,
                field_name="text",
                field_schema=PayloadSchemaType.TEXT,
            )
        except Exception as e:  # noqa: BLE001
            logger.debug("payload 인덱스(text) 생성 건너뜀: %s", e)

    async def upsert(self, documents: list[VectorDocument]) -> None:
        if not documents:
            return

        points = [
            PointStruct(
                id=_to_point_id(doc.id),
                vector=doc.embedding,
                payload={
                    "id": doc.id,
                    "text": doc.text,
                    "documentId": doc.metadata.document_id,
                    "fileName": doc.metadata.file_name,
                    "chunkIndex": doc.metadata.chunk_index,
                    **(
                        {"charCount": doc.metadata.char_count}
                        if doc.metadata.char_count is not None
                        else {}
                    ),
                    **(
                        {"parentText": doc.metadata.parent_text}
                        if doc.metadata.parent_text is not None
                        else {}
                    ),
                    **(
                        {"parentChunkId": doc.metadata.parent_chunk_id}
                        if doc.metadata.parent_chunk_id is not None
                        else {}
                    ),
                },
            )
            for doc in documents
        ]
        await self._client.upsert(collection_name=self._collection_name, points=points)

    async def find_similar(
        self, query_embedding: list[float], top_k: int, threshold: float | None = None
    ) -> list[SimilaritySearchResult]:
        response = await self._client.query_points(
            collection_name=self._collection_name,
            query=query_embedding,
            limit=top_k,
            with_payload=True,
            score_threshold=threshold,
        )
        return [
            SimilaritySearchResult(
                text=str(point.payload["text"]) if point.payload else "",
                score=point.score,
                metadata=_to_metadata(point.payload or {}),
            )
            for point in response.points
        ]

    async def _scroll_all(
        self,
        scroll_filter: Filter,
        *,
        with_payload: bool,
        with_vectors: bool | None = None,
    ) -> list[Any]:
        all_records: list[Any] = []
        next_offset: Any | None = None
        seen_offsets: set[Any] = set()

        while True:
            kwargs: dict[str, Any] = {
                "collection_name": self._collection_name,
                "scroll_filter": scroll_filter,
                "limit": _SCROLL_PAGE_LIMIT,
                "with_payload": with_payload,
            }
            if with_vectors is not None:
                kwargs["with_vectors"] = with_vectors
            if next_offset is not None:
                kwargs["offset"] = next_offset

            records, next_offset = await self._client.scroll(**kwargs)
            all_records.extend(records)

            if next_offset is None:
                break
            if next_offset in seen_offsets:
                logger.warning(
                    "Qdrant scroll 반복 오프셋 감지로 페이지네이션 중단: "
                    "collection=%s, offset=%r, collected=%d",
                    self._collection_name,
                    next_offset,
                    len(all_records),
                )
                break
            seen_offsets.add(next_offset)

        return all_records

    async def find_by_parent_chunk_ids(
        self, parent_chunk_ids: list[str]
    ) -> list[SimilaritySearchResult]:
        if not parent_chunk_ids:
            return []

        records = await self._scroll_all(
            Filter(
                must=[FieldCondition(key="parentChunkId", match=MatchAny(any=parent_chunk_ids))]
            ),
            with_payload=True,
        )
        results = [
            SimilaritySearchResult(
                text=str(r.payload["text"]) if r.payload else "",
                score=PARENT_LOOKUP_SCORE,
                metadata=_to_metadata(r.payload or {}),
            )
            for r in records
        ]
        results.sort(key=lambda r: r.metadata.chunk_index)
        return results

    async def find_chunks_by_document_id(self, document_id: str) -> list[SimilaritySearchResult]:
        records = await self._scroll_all(
            Filter(must=[FieldCondition(key="documentId", match=MatchValue(value=document_id))]),
            with_payload=True,
        )
        results = [
            SimilaritySearchResult(
                text=str(r.payload["text"]) if r.payload else "",
                score=DOCUMENT_LOOKUP_SCORE,
                metadata=_to_metadata(r.payload or {}),
            )
            for r in records
        ]
        results.sort(key=lambda r: r.metadata.chunk_index)
        return results

    async def delete_by_document_id(self, document_id: str) -> None:
        await self._client.delete(
            collection_name=self._collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="documentId", match=MatchValue(value=document_id))]
                )
            ),
        )

    async def find_point_ids_by_document_id(self, document_id: str) -> list[str]:
        records = await self._scroll_all(
            Filter(must=[FieldCondition(key="documentId", match=MatchValue(value=document_id))]),
            with_payload=False,
            with_vectors=False,
        )
        return [str(r.id) for r in records]

    async def delete_points_by_ids(self, point_ids: list[str]) -> None:
        if not point_ids:
            return
        await self._client.delete(
            collection_name=self._collection_name,
            points_selector=PointIdsList(points=cast(list[int | str | uuid.UUID], point_ids)),
        )


# Backward compatibility aliases
DocumentRepositoryImpl = DocumentRepository
QdrantVectorStore = QdrantVectorAdapter

__all__ = [
    "COLLECTION_NAME",
    "DOCUMENT_LOOKUP_SCORE",
    "DocumentRepository",
    "DocumentRepositoryImpl",
    "PARENT_LOOKUP_SCORE",
    "QdrantVectorAdapter",
    "QdrantVectorStore",
    "VECTOR_COLLECTION_NAME",
]
