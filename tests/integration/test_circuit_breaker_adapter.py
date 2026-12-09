import pytest

from ai_service.llm_gateway import circuit_breaker as cb_module
from ai_service.llm_gateway.circuit_breaker import (
    FAILURE_THRESHOLD,
    RESET_TIMEOUT_MS,
    CircuitBreakerAdapter,
)

pytestmark = pytest.mark.integration


async def test_new_model_can_call(redis_test_client) -> None:  # type: ignore[no-untyped-def]
    adapter = CircuitBreakerAdapter(redis_test_client)

    assert await adapter.can_call("model-a") is True


async def test_failures_persist_across_instances(redis_test_client) -> None:  # type: ignore[no-untyped-def]
    adapter = CircuitBreakerAdapter(redis_test_client)

    for _ in range(FAILURE_THRESHOLD):
        await adapter.record_failure("model-a")

    reloaded = CircuitBreakerAdapter(redis_test_client)
    assert await reloaded.can_call("model-a") is False

    state = await reloaded.get_state("model-a")
    assert state.status == "open"
    assert state.failure_count == FAILURE_THRESHOLD


async def test_record_success_resets_persisted_state(redis_test_client) -> None:  # type: ignore[no-untyped-def]
    adapter = CircuitBreakerAdapter(redis_test_client)
    await adapter.record_failure("model-a")
    await adapter.record_success("model-a")

    state = await adapter.get_state("model-a")
    assert state.status == "closed"
    assert state.failure_count == 0


async def test_open_transitions_to_half_open_in_get_state_and_persists_on_can_call(
    redis_test_client,  # type: ignore[no-untyped-def]
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_at = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at)

    adapter = CircuitBreakerAdapter(redis_test_client)
    for _ in range(FAILURE_THRESHOLD):
        await adapter.record_failure("model-a")

    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at + RESET_TIMEOUT_MS)

    snapshot = await adapter.get_state("model-a")
    assert snapshot.status == "half-open"
    raw_after_get = await redis_test_client.hgetall("cb:model-a")
    assert raw_after_get["status"] == "open"

    assert await adapter.can_call("model-a") is True
    raw_after_can_call = await redis_test_client.hgetall("cb:model-a")
    assert raw_after_can_call["status"] == "half-open"
