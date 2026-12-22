import logging
import re
import struct
import time
import uuid
from dataclasses import dataclass
from typing import Any, cast

from redis.asyncio import Redis

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SemanticCacheHit:
    answer: str
    score: float
    sources: list[dict[str, Any]] | None = None


INDEX_NAME = "sem_cache_idx"
KEY_PREFIX = "sem:cache:"
INVALIDATE_BATCH_SIZE = 100
INDEX_ALREADY_EXISTS_MESSAGE = "Index already exists"
_TAG_ESCAPE_PATTERN = re.compile(r"[,.<>{}\[\]\"':;!@#$%^&*()\-+=~|/\\ ]")


def _escape_tag_value(value: str) -> str:
    return _TAG_ESCAPE_PATTERN.sub(lambda m: f"\\{m.group(0)}", value)


def _decode_str(value: object) -> str | None:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    if isinstance(value, str):
        return value
    return None


class RedisSemanticCacheAdapter:
    """RediSearch(FT.CREATE/FT.SEARCH) 모듈이 활성화된 Redis가 필요하다.

    docker-compose의 기본 `redis:alpine` 이미지에는 이 모듈이 없다 —
    이 어댑터를 실제로 쓰려면 `redis/redis-stack-server`(또는 RediSearch 모듈이
    포함된 이미지)로 교체해야 한다. NestJS(v1) 구현도 동일한 전제를 두고 있었다.
    """

    def __init__(self, redis_client: Redis, embedding_dimension: int) -> None:
        self._redis = redis_client
        self._embedding_dimension = embedding_dimension
        self._index_ready = False

    async def ensure_index(self) -> None:
        try:
            await cast(Any, self._redis).execute_command(
                "FT.CREATE",
                INDEX_NAME,
                "ON",
                "HASH",
                "PREFIX",
                "1",
                KEY_PREFIX,
                "SCHEMA",
                "embedding",
                "VECTOR",
                "HNSW",
                "6",
                "TYPE",
                "FLOAT32",
                "DIM",
                str(self._embedding_dimension),
                "DISTANCE_METRIC",
                "COSINE",
                "tenant",
                "TAG",
            )
        except Exception as e:
            if INDEX_ALREADY_EXISTS_MESSAGE not in str(e):
                self._index_ready = False
                raise
            try:
                info = await cast(Any, self._redis).execute_command("FT.INFO", INDEX_NAME)
            except Exception:
                logger.warning(
                    "시맨틱 캐시 기존 인덱스(%s) 스키마 조회(FT.INFO) 실패 — "
                    "시맨틱 캐시를 비활성 상태로 유지합니다.",
                    INDEX_NAME,
                    exc_info=True,
                )
                self._index_ready = False
                return
            if not self._has_compatible_schema(info):
                logger.warning(
                    "시맨틱 캐시 기존 인덱스(%s) 스키마가 호환되지 않음 "
                    "(tenant TAG 및 embedding VECTOR 필요) — "
                    "기존 인덱스를 삭제하지 않고 시맨틱 캐시를 비활성 상태로 유지합니다.",
                    INDEX_NAME,
                )
                self._index_ready = False
                return
        self._index_ready = True

    @staticmethod
    def _has_compatible_schema(info: object) -> bool:
        attributes: object = None
        if isinstance(info, dict):
            for key, value in info.items():
                decoded_key = _decode_str(key)
                if decoded_key is not None and decoded_key.lower() == "attributes":
                    attributes = value
                    break
        elif isinstance(info, (list, tuple)):
            for i in range(0, len(info) - 1, 2):
                decoded_key = _decode_str(info[i])
                if decoded_key is not None and decoded_key.lower() == "attributes":
                    attributes = info[i + 1]
                    break
        else:
            return False

        if not isinstance(attributes, (list, tuple)):
            return False

        has_tenant_tag = False
        has_embedding_vector = False
        for entry in attributes:
            fields: dict[str, str] = {}
            if isinstance(entry, dict):
                for key, value in entry.items():
                    decoded_key = _decode_str(key)
                    decoded_val = _decode_str(value)
                    if decoded_key is not None and decoded_val is not None:
                        fields[decoded_key.lower()] = decoded_val
            elif isinstance(entry, (list, tuple)):
                for i in range(0, len(entry) - 1, 2):
                    decoded_key = _decode_str(entry[i])
                    decoded_val = _decode_str(entry[i + 1])
                    if decoded_key is not None and decoded_val is not None:
                        fields[decoded_key.lower()] = decoded_val
            else:
                continue

            field_name = fields.get("attribute") or fields.get("identifier")
            field_type = fields.get("type")
            if field_name is None or field_type is None:
                continue

            normalized_name = field_name.lower()
            normalized_type = field_type.upper()
            if normalized_name == "tenant" and normalized_type == "TAG":
                has_tenant_tag = True
            elif normalized_name == "embedding" and normalized_type == "VECTOR":
                has_embedding_vector = True

        return has_tenant_tag and has_embedding_vector

    async def find_similar(
        self, embedding: list[float], threshold: float, tenant: str
    ) -> SemanticCacheHit | None:
        if not self._index_ready:
            return None
        blob = struct.pack(f"<{len(embedding)}f", *embedding)
        reply = await cast(Any, self._redis).execute_command(
            "FT.SEARCH",
            INDEX_NAME,
            f"(@tenant:{{{_escape_tag_value(tenant)}}})=>[KNN 1 @embedding $vec AS dist]",
            "PARAMS",
            "2",
            "vec",
            blob,
            "SORTBY",
            "dist",
            "RETURN",
            "2",
            "answer",
            "dist",
            "DIALECT",
            "2",
        )

        parsed = self._parse_knn_reply(reply)
        if parsed is None:
            return None

        score = 1 - parsed[1]
        return SemanticCacheHit(answer=parsed[0], score=score) if score >= threshold else None

    async def store(
        self,
        embedding: list[float],
        question: str,
        answer: str,
        ttl_seconds: int,
        tenant: str,
    ) -> None:
        if not self._index_ready:
            return
        key = f"{KEY_PREFIX}{uuid.uuid4()}"
        blob = struct.pack(f"<{len(embedding)}f", *embedding)
        await self._redis.hset(
            key,
            mapping={
                "embedding": blob,
                "answer": answer,
                "question": question,
                "tenant": tenant,
                "createdAt": str(int(time.time() * 1000)),
            },
        )
        await self._redis.expire(key, ttl_seconds)

    async def invalidate_all(self, prefix: str = KEY_PREFIX) -> int:
        deleted_count = 0
        batch: list[Any] = []
        async for key in self._redis.scan_iter(match=f"{prefix}*"):
            batch.append(key)
            if len(batch) >= INVALIDATE_BATCH_SIZE:
                deleted = await self._redis.delete(*batch)
                deleted_count += deleted if isinstance(deleted, int) else len(batch)
                batch.clear()
        if batch:
            deleted = await self._redis.delete(*batch)
            deleted_count += deleted if isinstance(deleted, int) else len(batch)
        return deleted_count

    @staticmethod
    def _parse_knn_reply(reply: object) -> tuple[str, float] | None:
        if not isinstance(reply, list) or not reply or not reply[0]:
            return None

        fields = reply[2] if len(reply) > 2 else None
        if not isinstance(fields, list):
            return None

        result: dict[str, str] = {}
        for i in range(0, len(fields), 2):
            key = fields[i]
            value = fields[i + 1]
            result[key.decode() if isinstance(key, bytes) else key] = (
                value.decode() if isinstance(value, bytes) else value
            )

        if "answer" not in result or "dist" not in result:
            return None

        return result["answer"], float(result["dist"])
