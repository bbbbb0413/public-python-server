from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

from ai_service.rag.infrastructure.cache.redis_llm_cache_adapter import (
    INVALIDATE_BATCH_SIZE,
    LLM_CACHE_KEY_PREFIX,
    RedisLlmCacheAdapter,
)


def _async_iter(items: list[str]) -> AsyncIterator[str]:
    async def _gen() -> AsyncIterator[str]:
        for item in items:
            yield item

    return _gen()


class TestRedisLlmCacheAdapter:
    async def test_redis가_bytes를_반환해도_str로_디코드해서_돌려준다(self) -> None:
        mock_redis = AsyncMock()
        mock_redis.get.return_value = b"cached answer"
        adapter = RedisLlmCacheAdapter(mock_redis)

        result = await adapter.get("some-key")

        assert result == "cached answer"
        assert isinstance(result, str)

    async def test_redis_client가_decode_responses로_이미_str을_반환하면_그대로_돌려준다(
        self,
    ) -> None:
        mock_redis = AsyncMock()
        mock_redis.get.return_value = "cached answer"
        adapter = RedisLlmCacheAdapter(mock_redis)

        result = await adapter.get("some-key")

        assert result == "cached answer"

    async def test_캐시_미스이면_None을_그대로_돌려준다(self) -> None:
        mock_redis = AsyncMock()
        mock_redis.get.return_value = None
        adapter = RedisLlmCacheAdapter(mock_redis)

        result = await adapter.get("some-key")

        assert result is None

    async def test_invalidate_all은_접두사_일치_키가_없으면_delete를_호출하지_않고_0을_반환한다(
        self,
    ) -> None:
        mock_redis = AsyncMock()
        mock_redis.scan_iter = lambda match: _async_iter([])
        adapter = RedisLlmCacheAdapter(mock_redis)

        deleted = await adapter.invalidate_all()

        assert deleted == 0
        mock_redis.delete.assert_not_called()

    async def test_invalidate_all은_scan_iter로_탐색한_키를_배치로_삭제하고_삭제_건수를_반환한다(
        self,
    ) -> None:
        total_keys = INVALIDATE_BATCH_SIZE * 2 + 5
        keys = [f"{LLM_CACHE_KEY_PREFIX}{i}" for i in range(total_keys)]
        captured_matches: list[str] = []

        def fake_scan_iter(*, match: str) -> AsyncIterator[str]:
            captured_matches.append(match)
            return _async_iter(keys)

        mock_redis = AsyncMock()
        mock_redis.scan_iter = fake_scan_iter
        mock_redis.delete.side_effect = lambda *batch: len(batch)
        adapter = RedisLlmCacheAdapter(mock_redis)

        deleted = await adapter.invalidate_all()

        assert captured_matches == [f"{LLM_CACHE_KEY_PREFIX}*"]
        assert deleted == total_keys
        assert mock_redis.delete.await_count == 3
        batch_sizes = [len(call.args) for call in mock_redis.delete.await_args_list]
        assert batch_sizes == [INVALIDATE_BATCH_SIZE, INVALIDATE_BATCH_SIZE, 5]

    async def test_invalidate_all은_커스텀_접두사를_지원한다(self) -> None:
        captured_matches: list[str] = []

        def fake_scan_iter(*, match: str) -> AsyncIterator[str]:
            captured_matches.append(match)
            return _async_iter(["custom:1", "custom:2"])

        mock_redis = AsyncMock()
        mock_redis.scan_iter = fake_scan_iter
        mock_redis.delete.return_value = 2
        adapter = RedisLlmCacheAdapter(mock_redis)

        deleted = await adapter.invalidate_all(prefix="custom:")

        assert captured_matches == ["custom:*"]
        assert deleted == 2
        mock_redis.delete.assert_awaited_once_with("custom:1", "custom:2")
