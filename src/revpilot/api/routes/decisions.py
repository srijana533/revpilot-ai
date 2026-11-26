"""Decision engine endpoints: budget optimizer, what-if planner, action centre."""

from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from revpilot.api.deps import settings_dep
from revpilot.config import Settings
from revpilot.db.session import get_engine
from revpilot.services.decisions import action_centre, budget_optimizer, what_if

router = APIRouter(prefix="/decisions", tags=["decisions"])


class BudgetRequest(BaseModel):
    dataset: str
    monthly_budget: float


class WhatIfRequest(BaseModel):
    dataset: str
    changes: dict[str, Any]


@router.post("/budget")
def optimize_budget(
    request: BudgetRequest,
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    engine = get_engine()
    return budget_optimizer(engine, settings, request.monthly_budget, request.dataset)


@router.post("/what-if")
def what_if_scenario(
    request: WhatIfRequest,
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    engine = get_engine()
    return what_if(engine, settings, request.dataset, request.changes)


@router.get("/actions")
def get_actions(
    dataset: str = Query(default="demo"),
    limit: int = Query(default=50, ge=1, le=500),
    settings: Settings = Depends(settings_dep),
) -> list[dict[str, Any]]:
    engine = get_engine()
    return action_centre(engine, settings, dataset, limit)
