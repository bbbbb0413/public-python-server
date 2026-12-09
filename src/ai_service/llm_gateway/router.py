from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from ai_service.core.config import Settings, get_settings
from ai_service.llm_gateway.application.llm_routing_service import LlmRoutingService
from ai_service.llm_gateway.dependencies import (
    CircuitBreakerDep,
    LlmCostLogRepositoryDep,
)
from ai_service.llm_gateway.schemas import BreakerStatusOut, CostSummaryOut

router = APIRouter(prefix="/llm-gateway", tags=["llm-gateway"])


def _parse_iso_datetime(raw: str, field_name: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} 파라미터는 유효한 ISO 8601 날짜 형식이어야 합니다.",
        ) from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


@router.get("/costs", response_model=CostSummaryOut, response_model_by_alias=True)
async def get_costs(
    repo: LlmCostLogRepositoryDep,
    from_: str | None = Query(default=None, alias="from"),
    to: str | None = Query(default=None),
) -> CostSummaryOut:
    to_date = _parse_iso_datetime(to, "to") if to is not None else datetime.now(UTC)
    from_date = (
        _parse_iso_datetime(from_, "from") if from_ is not None else to_date - timedelta(days=7)
    )
    if from_date > to_date:
        raise HTTPException(
            status_code=400,
            detail="조회 시작 시각(from)은 종료 시각(to)보다 이후일 수 없습니다.",
        )

    items = await repo.sum_by_model(from_date, to_date)
    return CostSummaryOut.of(items, from_date, to_date)


@router.get("/breakers", response_model=list[BreakerStatusOut], response_model_by_alias=True)
async def get_breaker_statuses(
    breaker: CircuitBreakerDep, settings: Annotated[Settings, Depends(get_settings)]
) -> list[BreakerStatusOut]:
    models = list(dict.fromkeys(LlmRoutingService(settings).resolve_chain()))

    statuses: list[BreakerStatusOut] = []
    for model in models:
        snapshot = await breaker.get_state(model)
        statuses.append(BreakerStatusOut.from_snapshot(snapshot))
    return statuses


__all__ = ["router"]
