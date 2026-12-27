import asyncio
import logging
from unittest.mock import AsyncMock

import pytest

from ai_service.llm_gateway import circuit_breaker as cb_module
from ai_service.llm_gateway.circuit_breaker import (
    FAILURE_THRESHOLD,
    RESET_TIMEOUT_MS,
    CircuitBreakerAdapter,
)


async def test_get_state_returns_half_open_after_timeout_without_redis_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_at = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at + RESET_TIMEOUT_MS)

    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {
        "status": "open",
        "failureCount": str(FAILURE_THRESHOLD),
        "openedAt": str(opened_at),
    }
    adapter = CircuitBreakerAdapter(redis_client)

    snapshot = await adapter.get_state("model-a")

    assert snapshot.status == "half-open"
    assert snapshot.failure_count == FAILURE_THRESHOLD
    assert snapshot.opened_at == opened_at
    redis_client.hset.assert_not_called()
    redis_client.expire.assert_not_called()


async def test_get_state_remains_open_before_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_at = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at + RESET_TIMEOUT_MS - 1)

    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {
        "status": "open",
        "failureCount": str(FAILURE_THRESHOLD),
        "openedAt": str(opened_at),
    }
    adapter = CircuitBreakerAdapter(redis_client)

    snapshot = await adapter.get_state("model-a")

    assert snapshot.status == "open"
    redis_client.hset.assert_not_called()


async def test_can_call_persists_half_open_transition_to_redis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_at = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at + RESET_TIMEOUT_MS)

    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {
        "status": "open",
        "failureCount": str(FAILURE_THRESHOLD),
        "openedAt": str(opened_at),
    }
    adapter = CircuitBreakerAdapter(redis_client)

    allowed = await adapter.can_call("model-a")

    assert allowed is True
    redis_client.hset.assert_awaited_once_with(
        "cb:model-a",
        mapping={
            "status": "half-open",
            "failureCount": str(FAILURE_THRESHOLD),
            "openedAt": str(opened_at),
        },
    )
    redis_client.expire.assert_awaited_once()


async def test_can_call_does_not_write_when_status_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_at = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at + RESET_TIMEOUT_MS - 1)

    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {
        "status": "open",
        "failureCount": str(FAILURE_THRESHOLD),
        "openedAt": str(opened_at),
    }
    adapter = CircuitBreakerAdapter(redis_client)

    allowed = await adapter.can_call("model-a")

    assert allowed is False
    redis_client.hset.assert_not_called()


async def test_can_call_allows_call_even_if_redis_save_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_at = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at + RESET_TIMEOUT_MS)

    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {
        "status": "open",
        "failureCount": str(FAILURE_THRESHOLD),
        "openedAt": str(opened_at),
    }
    redis_client.hset.side_effect = ConnectionError("redis write failed")
    adapter = CircuitBreakerAdapter(redis_client)

    allowed = await adapter.can_call("model-a")

    assert allowed is True


async def test_can_call_does_not_write_when_already_half_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_at = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at + RESET_TIMEOUT_MS + 1_000)

    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {
        "status": "half-open",
        "failureCount": str(FAILURE_THRESHOLD),
        "openedAt": str(opened_at),
    }
    adapter = CircuitBreakerAdapter(redis_client)

    allowed = await adapter.can_call("model-a")

    assert allowed is True
    redis_client.hset.assert_not_called()
    redis_client.expire.assert_not_called()


async def test_can_call_allows_call_even_if_redis_expire_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_at = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at + RESET_TIMEOUT_MS)

    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {
        "status": "open",
        "failureCount": str(FAILURE_THRESHOLD),
        "openedAt": str(opened_at),
    }
    redis_client.expire.side_effect = ConnectionError("redis expire failed")
    adapter = CircuitBreakerAdapter(redis_client)

    allowed = await adapter.can_call("model-a")

    assert allowed is True


async def test_half_open_persisted_state_reopens_on_failure_and_closes_on_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store: dict[str, dict[str, str]] = {}

    async def fake_hgetall(key: str) -> dict[str, str]:
        return dict(store.get(key, {}))

    async def fake_hset(key: str, mapping: dict[str, str]) -> None:
        store[key] = dict(mapping)

    redis_client = AsyncMock()
    redis_client.hgetall.side_effect = fake_hgetall
    redis_client.hset.side_effect = fake_hset
    adapter = CircuitBreakerAdapter(redis_client)

    t0 = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: t0)
    for _ in range(FAILURE_THRESHOLD):
        await adapter.record_failure("model-a")

    assert store["cb:model-a"]["status"] == "open"

    # 타임아웃 경과 후 get_state는 Redis 쓰기 없이 half-open 반환
    t1 = t0 + RESET_TIMEOUT_MS
    monkeypatch.setattr(cb_module, "_now_ms", lambda: t1)
    assert (await adapter.get_state("model-a")).status == "half-open"
    assert store["cb:model-a"]["status"] == "open"

    # can_call은 half-open 전이를 Redis에 영속화
    assert await adapter.can_call("model-a") is True
    assert store["cb:model-a"]["status"] == "half-open"

    # half-open 상태에서 실패하면 새 openedAt으로 즉시 재개방
    t2 = t1 + 500
    monkeypatch.setattr(cb_module, "_now_ms", lambda: t2)
    await adapter.record_failure("model-a")
    assert store["cb:model-a"]["status"] == "open"
    assert store["cb:model-a"]["openedAt"] == str(t2)

    # 다시 타임아웃 경과 -> half-open -> 성공 시 closed 및 카운터 초기화
    t3 = t2 + RESET_TIMEOUT_MS
    monkeypatch.setattr(cb_module, "_now_ms", lambda: t3)
    assert await adapter.can_call("model-a") is True
    assert store["cb:model-a"]["status"] == "half-open"

    await adapter.record_success("model-a")
    snap = await adapter.get_state("model-a")
    assert snap.status == "closed"
    assert snap.failure_count == 0
    assert snap.opened_at is None


async def test_get_state_falls_back_to_closed_on_redis_read_error() -> None:
    redis_client = AsyncMock()
    redis_client.hgetall.side_effect = ConnectionError("redis down")
    adapter = CircuitBreakerAdapter(redis_client)

    snapshot = await adapter.get_state("model-a")

    assert snapshot.status == "closed"
    assert snapshot.failure_count == 0
    assert snapshot.opened_at is None
    redis_client.hset.assert_not_called()


@pytest.mark.parametrize("failing_method", ["hset", "expire"])
async def test_record_success_fails_open_when_redis_write_fails(
    failing_method: str, caplog: pytest.LogCaptureFixture
) -> None:
    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {}
    getattr(redis_client, failing_method).side_effect = ConnectionError(
        f"redis {failing_method} failed"
    )
    adapter = CircuitBreakerAdapter(redis_client)

    with caplog.at_level(logging.ERROR):
        await adapter.record_success("model-a")

    assert any("Circuit Breaker 상태 저장 실패" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("failing_method", ["hset", "expire"])
async def test_record_failure_fails_open_when_redis_write_fails(
    failing_method: str, caplog: pytest.LogCaptureFixture
) -> None:
    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {}
    getattr(redis_client, failing_method).side_effect = ConnectionError(
        f"redis {failing_method} failed"
    )
    adapter = CircuitBreakerAdapter(redis_client)

    with caplog.at_level(logging.ERROR):
        await adapter.record_failure("model-a")

    assert any("Circuit Breaker 상태 저장 실패" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("method_name", ["record_success", "record_failure"])
async def test_redis_write_propagates_cancelled_error(method_name: str) -> None:
    redis_client = AsyncMock()
    redis_client.hgetall.return_value = {}
    redis_client.hset.side_effect = asyncio.CancelledError()
    adapter = CircuitBreakerAdapter(redis_client)

    with pytest.raises(asyncio.CancelledError):
        await getattr(adapter, method_name)("model-a")
