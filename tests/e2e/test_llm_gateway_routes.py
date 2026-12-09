from datetime import UTC, datetime

import pytest
from httpx import ASGITransport, AsyncClient

from ai_service.core.config import Settings, get_settings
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
        {"from": "2026-12-10T00:00:00Z", "to": "2026-12-01T00:00:00Z"},
        {"from": "2026-12-10T00:00:00", "to": "2026-12-01T00:00:00Z"},
    ],
)
async def test_get_costs_returns_400_on_invalid_or_inverted_range(
    params: dict[str, str],
) -> None:
    repo = FakeLlmCostLogRepository()
    app.dependency_overrides[get_llm_cost_log_repository] = lambda: repo

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/llm-gateway/costs", params=params)

    assert response.status_code == 400
    assert "detail" in response.json()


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
