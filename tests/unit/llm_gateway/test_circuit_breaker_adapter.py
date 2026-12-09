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
