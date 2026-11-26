"""Revenue forecast endpoint."""

from typing import Any

from fastapi import APIRouter, Depends, Query

from revpilot.api.deps import settings_dep
from revpilot.config import Settings
from revpilot.db.session import get_engine
from revpilot.services.forecast import revenue_forecast

router = APIRouter(prefix="/forecast", tags=["forecast"])


@router.get("/")
def forecast(
    dataset: str = Query(default="demo"),
    months: int = Query(default=6, ge=1, le=24),
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    engine = get_engine()
    return revenue_forecast(engine, settings, dataset, months)
