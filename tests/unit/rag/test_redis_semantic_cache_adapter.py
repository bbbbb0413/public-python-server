from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest

from ai_service.rag.infrastructure.cache.redis_semantic_cache_adapter import (
    INDEX_ALREADY_EXISTS_MESSAGE,
    INDEX_NAME,
    INVALIDATE_BATCH_SIZE,
    KEY_PREFIX,
    RedisSemanticCacheAdapter,
    _escape_tag_value,
)


def _async_iter(items: list[bytes | str]) -> AsyncIterator[bytes | str]:
    async def _gen() -> AsyncIterator[bytes | str]:
        for item in items:
            yield item

    return _gen()


class TestRedisSemanticCacheAdapter:
    @pytest.mark.asyncio
    async def test_invalidate_all은_일치_키가_없으면_delete를_호출하지_않고_0을_반환한다(
        self,
    ) -> None:
        mock_redis = AsyncMock()
        mock_redis.scan_iter = lambda match: _async_iter([])
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=4)

        deleted = await adapter.invalidate_all()

        assert deleted == 0
        mock_redis.delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_invalidate_all은_단일_배치_키를_삭제하고_삭제_건수를_반환한다(
        self,
    ) -> None:
        keys: list[bytes | str] = [f"{KEY_PREFIX}{i}".encode() for i in range(3)]
        captured_matches: list[str] = []

        def fake_scan_iter(*, match: str) -> AsyncIterator[bytes | str]:
            captured_matches.append(match)
            return _async_iter(keys)

        mock_redis = AsyncMock()
        mock_redis.scan_iter = fake_scan_iter
        mock_redis.delete.return_value = 3
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=4)
        adapter._index_ready = True

        deleted = await adapter.invalidate_all()

        assert captured_matches == [f"{KEY_PREFIX}*"]
        assert deleted == 3
        mock_redis.delete.assert_awaited_once_with(*keys)

    @pytest.mark.asyncio
    async def test_invalidate_all은_100건_초과_키를_배치_단위로_분할_삭제한다(
        self,
    ) -> None:
        total_keys = INVALIDATE_BATCH_SIZE + 25
        keys: list[bytes | str] = [f"{KEY_PREFIX}{i}".encode() for i in range(total_keys)]
        captured_matches: list[str] = []

        def fake_scan_iter(*, match: str) -> AsyncIterator[bytes | str]:
            captured_matches.append(match)
            return _async_iter(keys)

        mock_redis = AsyncMock()
        mock_redis.scan_iter = fake_scan_iter
        mock_redis.delete.side_effect = lambda *batch: len(batch)
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=4)
        adapter._index_ready = True

        deleted = await adapter.invalidate_all()

        assert captured_matches == [f"{KEY_PREFIX}*"]
        assert deleted == total_keys
        assert mock_redis.delete.await_count == 2
        batch_sizes = [len(call.args) for call in mock_redis.delete.await_args_list]
        assert batch_sizes == [INVALIDATE_BATCH_SIZE, 25]

    @pytest.mark.asyncio
    async def test_invalidate_all은_index_ready가_False여도_잔존_키를_정리한다(
        self,
    ) -> None:
        keys: list[bytes | str] = [f"{KEY_PREFIX}stale-1".encode(), f"{KEY_PREFIX}stale-2".encode()]
        mock_redis = AsyncMock()
        mock_redis.scan_iter = lambda match: _async_iter(keys)
        mock_redis.delete.return_value = 2
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=4)
        assert adapter._index_ready is False

        deleted = await adapter.invalidate_all()

        assert deleted == 2
        mock_redis.delete.assert_awaited_once_with(*keys)

    @pytest.mark.asyncio
    async def test_invalidate_all은_커스텀_접두사를_지원한다(self) -> None:
        captured_matches: list[str] = []

        def fake_scan_iter(*, match: str) -> AsyncIterator[bytes | str]:
            captured_matches.append(match)
            return _async_iter([b"custom:sem:1", b"custom:sem:2"])

        mock_redis = AsyncMock()
        mock_redis.scan_iter = fake_scan_iter
        mock_redis.delete.return_value = 2
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=4)

        deleted = await adapter.invalidate_all(prefix="custom:sem:")

        assert captured_matches == ["custom:sem:*"]
        assert deleted == 2
        mock_redis.delete.assert_awaited_once_with(b"custom:sem:1", b"custom:sem:2")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tenant_scope", "expected_escaped"),
        [
            ("default_0123456789abcdef01234567", "default_0123456789abcdef01234567"),
            ("org-1_0123456789abcdef01234567", r"org\-1_0123456789abcdef01234567"),
        ],
    )
    async def test_스코프가_결합된_tenant_값의_find_similar_태그_이스케이프와_store_연동(
        self, tenant_scope: str, expected_escaped: str
    ) -> None:
        mock_redis = AsyncMock()
        mock_redis.execute_command.return_value = [
            1,
            b"sem:cache:entry-1",
            [b"answer", "캐시 응답".encode(), b"dist", b"0.05"],
        ]
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=2)
        adapter._index_ready = True

        await adapter.store(
            embedding=[0.5, 0.5],
            question="질문",
            answer="캐시 응답",
            ttl_seconds=3600,
            tenant=tenant_scope,
        )

        mock_redis.hset.assert_awaited_once()
        _, hset_kwargs = mock_redis.hset.await_args
        assert hset_kwargs["mapping"]["tenant"] == tenant_scope
        mock_redis.expire.assert_awaited_once()

        hit = await adapter.find_similar(
            embedding=[0.5, 0.5],
            threshold=0.85,
            tenant=tenant_scope,
        )

        assert hit is not None
        assert hit.answer == "캐시 응답"
        assert hit.score == pytest.approx(0.95)
        search_args = mock_redis.execute_command.await_args.args
        assert search_args[0] == "FT.SEARCH"
        assert search_args[1] == INDEX_NAME
        assert f"(@tenant:{{{expected_escaped}}})=>" in search_args[2]

    @pytest.mark.parametrize(
        ("raw_value", "expected"),
        [
            ("", ""),
            ("default_0123456789abcdef01234567", "default_0123456789abcdef01234567"),
            (r"org/team\1_abcdef0123456789abcdef01", r"org\/team\\1_abcdef0123456789abcdef01"),
            ("org-1 team/sub\\leaf", r"org\-1\ team\/sub\\leaf"),
            ("a/b", r"a\/b"),
            (r"a\b", r"a\\b"),
        ],
    )
    def test_escape_tag_value는_슬래시와_역슬래시_및_특수문자를_단일_패스로_이스케이프한다(
        self, raw_value: str, expected: str
    ) -> None:
        assert _escape_tag_value(raw_value) == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tenant_scope", "expected_escaped"),
        [
            (r"org/team\1_abcdef0123456789abcdef01", r"org\/team\\1_abcdef0123456789abcdef01"),
            ("", ""),
        ],
    )
    async def test_find_similar은_슬래시_역슬래시_빈문자열_tenant를_안전하게_전달한다(
        self, tenant_scope: str, expected_escaped: str
    ) -> None:
        mock_redis = AsyncMock()
        mock_redis.execute_command.return_value = [0]
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=2)
        adapter._index_ready = True

        result = await adapter.find_similar(
            embedding=[0.5, 0.5],
            threshold=0.85,
            tenant=tenant_scope,
        )

        assert result is None
        search_args = mock_redis.execute_command.await_args.args
        assert search_args[0] == "FT.SEARCH"
        assert search_args[1] == INDEX_NAME
        expected_query = f"(@tenant:{{{expected_escaped}}})=>[KNN 1 @embedding $vec AS dist]"
        assert search_args[2] == expected_query

    @pytest.mark.asyncio
    async def test_ensure_index는_FT_CREATE_성공_시_index_ready를_True로_설정한다(self) -> None:
        mock_redis = AsyncMock()
        mock_redis.execute_command.return_value = b"OK"
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=4)

        await adapter.ensure_index()

        assert adapter._index_ready is True
        assert mock_redis.execute_command.await_count == 1
        assert mock_redis.execute_command.await_args.args[0] == "FT.CREATE"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "ft_info_reply",
        [
            [
                b"index_name",
                b"sem_cache_idx",
                b"attributes",
                [
                    [
                        b"identifier",
                        b"embedding",
                        b"attribute",
                        b"embedding",
                        b"type",
                        b"VECTOR",
                    ],
                    [
                        b"identifier",
                        b"tenant",
                        b"attribute",
                        b"tenant",
                        b"type",
                        b"TAG",
                        b"SEPARATOR",
                        b",",
                        b"CASESENSITIVE",
                    ],
                ],
            ],
            [
                "index_name",
                "sem_cache_idx",
                "attributes",
                [
                    ["identifier", "embedding", "type", "vector"],
                    ["identifier", "tenant", "type", "tag"],
                ],
            ],
            {
                b"index_name": b"sem_cache_idx",
                b"attributes": [
                    {b"identifier": b"embedding", b"attribute": b"embedding", b"type": b"VECTOR"},
                    {b"identifier": b"tenant", b"attribute": b"tenant", b"type": b"TAG"},
                ],
            },
            {
                "index_name": "sem_cache_idx",
                "attributes": [
                    {"identifier": "embedding", "attribute": "embedding", "type": "VECTOR"},
                    {"identifier": "tenant", "attribute": "tenant", "type": "TAG"},
                ],
            },
        ],
    )
    async def test_ensure_index는_기존_인덱스가_호환_스키마이면_index_ready를_True로_설정한다(
        self, ft_info_reply: object
    ) -> None:
        mock_redis = AsyncMock()
        mock_redis.execute_command.side_effect = [
            Exception(INDEX_ALREADY_EXISTS_MESSAGE),
            ft_info_reply,
            [
                1,
                b"sem:cache:entry-1",
                [b"answer", "호환 인덱스 답변".encode(), b"dist", b"0.05"],
            ],
        ]
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=2)

        await adapter.ensure_index()

        assert adapter._index_ready is True
        assert mock_redis.execute_command.await_args_list[1].args == ("FT.INFO", INDEX_NAME)

        hit = await adapter.find_similar(embedding=[0.5, 0.5], threshold=0.85, tenant="default_abc")
        assert hit is not None
        assert hit.answer == "호환 인덱스 답변"

        await adapter.store(
            embedding=[0.5, 0.5],
            question="질문",
            answer="호환 인덱스 답변",
            ttl_seconds=60,
            tenant="default_abc",
        )
        mock_redis.hset.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "incompatible_info",
        [
            # tenant 필드 누락 (구 스키마)
            [
                b"index_name",
                b"sem_cache_idx",
                b"attributes",
                [
                    [b"identifier", b"embedding", b"attribute", b"embedding", b"type", b"VECTOR"],
                ],
            ],
            # tenant 타입 불일치 (TEXT != TAG)
            {
                "index_name": "sem_cache_idx",
                "attributes": [
                    {"identifier": "embedding", "type": "VECTOR"},
                    {"identifier": "tenant", "type": "TEXT"},
                ],
            },
            # embedding 누락
            {
                "index_name": "sem_cache_idx",
                "attributes": [
                    {"identifier": "tenant", "type": "TAG"},
                ],
            },
            # 빈 응답 / 예상치 못한 구조
            [],
            None,
        ],
    )
    async def test_ensure_index는_스키마_불일치_시_DROPINDEX_없이_WARNING을_남기고_비활성_유지한다(
        self,
        incompatible_info: object,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_redis = AsyncMock()
        mock_redis.execute_command.side_effect = [
            Exception(INDEX_ALREADY_EXISTS_MESSAGE),
            incompatible_info,
        ]
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=2)

        with caplog.at_level("WARNING"):
            await adapter.ensure_index()

        assert adapter._index_ready is False
        assert any(r.levelname == "WARNING" for r in caplog.records)
        executed_commands = [call.args[0] for call in mock_redis.execute_command.await_args_list]
        assert executed_commands == ["FT.CREATE", "FT.INFO"]
        assert "FT.DROPINDEX" not in executed_commands

        hit = await adapter.find_similar(embedding=[0.5, 0.5], threshold=0.85, tenant="default_abc")
        assert hit is None
        assert mock_redis.execute_command.await_count == 2

    @pytest.mark.asyncio
    async def test_ensure_index는_FT_INFO_예외_시_WARNING을_남기고_index_ready를_False로_유지한다(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_redis = AsyncMock()
        mock_redis.execute_command.side_effect = [
            Exception(INDEX_ALREADY_EXISTS_MESSAGE),
            RuntimeError("FT.INFO failed"),
        ]
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=2)

        with caplog.at_level("WARNING"):
            await adapter.ensure_index()

        assert adapter._index_ready is False
        warning_records = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warning_records) == 1
        assert warning_records[0].exc_info is not None
        executed_commands = [call.args[0] for call in mock_redis.execute_command.await_args_list]
        assert executed_commands == ["FT.CREATE", "FT.INFO"]

    @pytest.mark.asyncio
    async def test_ensure_index는_기타_FT_CREATE_예외를_재전파하고_index_ready를_False로_유지한다(
        self,
    ) -> None:
        mock_redis = AsyncMock()
        mock_redis.execute_command.side_effect = RuntimeError("unknown command 'FT.CREATE'")
        adapter = RedisSemanticCacheAdapter(mock_redis, embedding_dimension=2)

        with pytest.raises(RuntimeError, match="unknown command 'FT.CREATE'"):
            await adapter.ensure_index()

        assert adapter._index_ready is False
        assert mock_redis.execute_command.await_count == 1
