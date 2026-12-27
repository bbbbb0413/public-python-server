from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from ai_service.core.config import Settings, get_settings
from ai_service.llm_gateway import circuit_breaker as cb_module
from ai_service.llm_gateway.circuit_breaker import (
    FAILURE_THRESHOLD,
    RESET_TIMEOUT_MS,
    CircuitBreakerAdapter,
)
from ai_service.llm_gateway.dependencies import (
    get_circuit_breaker,
    get_llm_cost_log_repository,
)
from ai_service.llm_gateway.schemas import ModelCostSum
from ai_service.main import app
from tests.unit.llm_gateway.fakes import FakeCircuitBreaker, FakeLlmCostLogRepository


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


async def test_get_costs_returns_camel_case_payload() -> None:
    repo = FakeLlmCostLogRepository()

    async def fake_sum_by_model(from_, to):  # noqa: ANN001, ANN202
        return [ModelCostSum(model="model-a", total_cost_usd=1.23)]

    repo.sum_by_model = fake_sum_by_model  # type: ignore[method-assign]
    app.dependency_overrides[get_llm_cost_log_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/llm-gateway/costs")

    assert response.status_code == 200
    body = response.json()
    assert body["items"] == [{"model": "model-a", "totalCostUsd": 1.23}]
    assert "from" in body
    assert "to" in body


async def test_get_costs_normalizes_naive_iso_datetimes_to_utc() -> None:
    repo = FakeLlmCostLogRepository()
    captured: list[tuple[datetime, datetime]] = []

    async def fake_sum_by_model(from_: datetime, to: datetime) -> list[ModelCostSum]:
        captured.append((from_, to))
        return []

    repo.sum_by_model = fake_sum_by_model  # type: ignore[method-assign]
    app.dependency_overrides[get_llm_cost_log_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/llm-gateway/costs",
            params={"from": "2026-12-01T00:00:00", "to": "2026-12-02T00:00:00"},
        )

    assert response.status_code == 200
    assert len(captured) == 1
    assert captured[0][0] == datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC)
    assert captured[0][1] == datetime(2026, 12, 2, 0, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "params",
    [
        {"from": "not-a-date"},
        {"to": "not-a-date"},
        {"from": ""},
        {"to": ""},
        {"from": "2026-02-30T00:00:00Z"},
        {"from": "2026-12-10T00:00:00Z", "to": "2026-12-01T00:00:00Z"},
        {"from": "2026-12-10T00:00:00", "to": "2026-12-01T00:00:00Z"},
        {"from": "2026-12-01T12:00:00+09:00", "to": "2026-12-01T02:00:00Z"},
    ],
)
async def test_get_costs_returns_400_on_invalid_or_inverted_range(
    params: dict[str, str],
) -> None:
    repo = FakeLlmCostLogRepository()
    called = False

    async def fake_sum_by_model(from_: datetime, to: datetime) -> list[ModelCostSum]:
        nonlocal called
        called = True
        return []

    repo.sum_by_model = fake_sum_by_model  # type: ignore[method-assign]
    app.dependency_overrides[get_llm_cost_log_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/llm-gateway/costs", params=params)

    assert response.status_code == 400
    body = response.json()
    assert isinstance(body.get("detail"), str)
    assert body["detail"].strip() != ""
    assert called is False


async def test_get_costs_accepts_equal_from_and_to_and_cross_timezone_order() -> None:
    repo = FakeLlmCostLogRepository()
    captured: list[tuple[datetime, datetime]] = []

    async def fake_sum_by_model(from_: datetime, to: datetime) -> list[ModelCostSum]:
        captured.append((from_, to))
        return []

    repo.sum_by_model = fake_sum_by_model  # type: ignore[method-assign]
    app.dependency_overrides[get_llm_cost_log_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        same_res = await client.get(
            "/llm-gateway/costs",
            params={"from": "2026-12-01T00:00:00Z", "to": "2026-12-01T00:00:00Z"},
        )
        tz_res = await client.get(
            "/llm-gateway/costs",
            params={"from": "2026-12-01T10:00:00+09:00", "to": "2026-12-01T02:00:00Z"},
        )

    assert same_res.status_code == 200
    assert tz_res.status_code == 200
    assert len(captured) == 2


async def test_get_costs_handles_single_bound_parameters() -> None:
    repo = FakeLlmCostLogRepository()
    captured: list[tuple[datetime, datetime]] = []

    async def fake_sum_by_model(from_: datetime, to: datetime) -> list[ModelCostSum]:
        captured.append((from_, to))
        return []

    repo.sum_by_model = fake_sum_by_model  # type: ignore[method-assign]
    app.dependency_overrides[get_llm_cost_log_repository] = lambda: repo

    future_from = (datetime.now(UTC) + timedelta(days=1)).isoformat()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        to_only_res = await client.get(
            "/llm-gateway/costs",
            params={"to": "2026-12-10T00:00:00Z"},
        )
        future_from_res = await client.get(
            "/llm-gateway/costs",
            params={"from": future_from},
        )

    assert to_only_res.status_code == 200
    assert captured[0] == (
        datetime(2026, 12, 3, 0, 0, 0, tzinfo=UTC),
        datetime(2026, 12, 10, 0, 0, 0, tzinfo=UTC),
    )
    assert future_from_res.status_code == 400


async def test_get_breakers_returns_status_for_primary_and_configured_chain_deduplicated() -> None:
    breaker = FakeCircuitBreaker()
    app.dependency_overrides[get_circuit_breaker] = lambda: breaker
    app.dependency_overrides[get_settings] = lambda: Settings(
        llm_provider="ollama",
        ollama_model="primary-model",
        llm_fallback_chain="model-a,model-b,model-a,primary-model",
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/llm-gateway/breakers")

    assert response.status_code == 200
    body = response.json()
    assert [item["model"] for item in body] == ["primary-model", "model-a", "model-b"]
    assert all(item["status"] == "closed" for item in body)
    assert all("failureCount" in item and "openedAt" in item for item in body)


async def test_get_breakers_includes_primary_model_with_default_settings() -> None:
    breaker = FakeCircuitBreaker()
    app.dependency_overrides[get_circuit_breaker] = lambda: breaker
    app.dependency_overrides[get_settings] = lambda: Settings(
        llm_provider="ollama",
        ollama_model="qwen2.5:14b",
        llm_fallback_chain=None,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/llm-gateway/breakers")

    assert response.status_code == 200
    body = response.json()
    assert len(body) >= 1
    assert body[0]["model"] == "qwen2.5:14b"


async def test_get_breakers_exposes_half_open_status_without_redis_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened_at = 1_000_000
    monkeypatch.setattr(cb_module, "_now_ms", lambda: opened_at + RESET_TIMEOUT_MS)

    redis_client = AsyncMock()

    async def fake_hgetall(key: str) -> dict[str, str]:
        if key == "cb:qwen2.5:14b":
            return {
                "status": "open",
                "failureCount": str(FAILURE_THRESHOLD),
                "openedAt": str(opened_at),
            }
        return {}

    redis_client.hgetall.side_effect = fake_hgetall
    adapter = CircuitBreakerAdapter(redis_client)

    app.dependency_overrides[get_circuit_breaker] = lambda: adapter
    app.dependency_overrides[get_settings] = lambda: Settings(
        llm_provider="ollama",
        ollama_model="qwen2.5:14b",
        llm_fallback_chain=None,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/llm-gateway/breakers")

    assert response.status_code == 200
    body = response.json()
    assert body[0] == {
        "model": "qwen2.5:14b",
        "status": "half-open",
        "failureCount": FAILURE_THRESHOLD,
        "openedAt": opened_at,
    }
    assert body[1]["model"] == "claude-sonnet-4-6"
    assert body[1]["status"] == "closed"
    redis_client.hset.assert_not_called()
    redis_client.expire.assert_not_called()


async def test_get_breakers_deduplicates_when_primary_matches_default_chain() -> None:
    breaker = FakeCircuitBreaker()
    app.dependency_overrides[get_circuit_breaker] = lambda: breaker
    app.dependency_overrides[get_settings] = lambda: Settings(
        llm_provider="claude",
        claude_model="claude-sonnet-4-6",
        llm_fallback_chain=None,
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/llm-gateway/breakers")

    assert response.status_code == 200
    body = response.json()
    assert [item["model"] for item in body] == ["claude-sonnet-4-6"]


@pytest.mark.parametrize(
    ("provider", "extra_settings", "expected_primary"),
    [
        ("openai", {"openai_model": None}, "gpt-4o-mini"),
        ("openai", {"openai_model": "   "}, "gpt-4o-mini"),
        ("gemini", {"google_model": None}, "gemini-1.5-flash"),
        ("gemini", {"google_model": "   "}, "gemini-1.5-flash"),
    ],
)
async def test_get_breakers_exposes_provider_default_model_when_unset_or_blank(
    provider: str, extra_settings: dict[str, str | None], expected_primary: str
) -> None:
    breaker = FakeCircuitBreaker()
    app.dependency_overrides[get_circuit_breaker] = lambda: breaker
    app.dependency_overrides[get_settings] = lambda: Settings(
        llm_provider=provider,
        llm_fallback_chain=None,
        **extra_settings,  # type: ignore[arg-type]
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/llm-gateway/breakers")

    assert response.status_code == 200
    body = response.json()
    assert len(body) >= 1
    assert body[0]["model"] == expected_primary
