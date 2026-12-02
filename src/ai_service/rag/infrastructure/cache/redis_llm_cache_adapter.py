from typing import Any

from redis.asyncio import Redis

LLM_CACHE_KEY_PREFIX = "llm:cache:"
INVALIDATE_BATCH_SIZE = 100


class RedisLlmCacheAdapter:
    def __init__(self, redis_client: Redis) -> None:
        self._redis = redis_client

    async def get(self, key: str) -> str | None:
        value = await self._redis.get(key)
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value

    async def set_with_ttl(self, key: str, value: str, ttl_seconds: int) -> None:
        await self._redis.set(key, value, ex=ttl_seconds)

    async def invalidate(self, key: str) -> None:
        await self._redis.delete(key)

    async def invalidate_all(self, prefix: str = LLM_CACHE_KEY_PREFIX) -> int:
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
