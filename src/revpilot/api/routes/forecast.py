"""Revenue forecast endpoint."""

from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import Engine

from revpilot.api.deps import engine_dep
from revpilot.services.forecast import revenue_forecast

router = APIRouter(prefix="/forecast", tags=["forecast"])


@router.get("")
def forecast(
    dataset: str = Query(..., description="olist or demo"),
    months: int = Query(default=6, ge=1, le=24),
    engine: Engine = Depends(engine_dep),
) -> dict[str, Any]:
    return revenue_forecast(engine, dataset, months)
