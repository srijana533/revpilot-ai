"""Decision endpoints: budget optimizer, what-if planner, action centre."""

from typing import Any, Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import Engine

from revpilot.api.deps import engine_dep
from revpilot.services.decisions import action_centre, budget_optimizer, what_if

router = APIRouter(prefix="/decisions", tags=["decisions"])


class BudgetRequest(BaseModel):
    dataset: str
    monthly_budget: float = Field(gt=0, le=1_000_000_000, description="In the dataset currency")
    max_share: float = Field(default=0.5, gt=0, le=1, description="Max share of budget per channel")
    scale_limit: float = Field(
        default=2.0, gt=0, le=20, description="Max multiple of a channel's historical monthly spend"
    )
    exclude: list[str] = Field(default_factory=list, max_length=50)


class WhatIfRequest(BaseModel):
    dataset: str
    monthly_budget: float | None = Field(default=None, gt=0, le=1_000_000_000)
    conversion_lift: float = Field(default=0.0, ge=-0.9, le=5, description="0.1 = +10% conversions")
    churn_reduction: float = Field(default=0.0, ge=0, le=0.95, description="0.2 = 20% less churn")
    arpa_change: float = Field(
        default=0.0, ge=-0.9, le=5, description="0.05 = +5% revenue per account"
    )
    months: int = Field(default=12, ge=1, le=36)


@router.post("/budget")
def optimize(request: BudgetRequest, engine: Engine = Depends(engine_dep)) -> dict[str, Any]:
    return budget_optimizer(
        engine,
        request.dataset,
        request.monthly_budget,
        max_share=request.max_share,
        scale_limit=request.scale_limit,
        exclude=request.exclude,
    )


@router.post("/what-if")
def scenario(request: WhatIfRequest, engine: Engine = Depends(engine_dep)) -> dict[str, Any]:
    return what_if(
        engine,
        request.dataset,
        monthly_budget=request.monthly_budget,
        conversion_lift=request.conversion_lift,
        churn_reduction=request.churn_reduction,
        arpa_change=request.arpa_change,
        months=request.months,
    )


@router.get("/actions")
def actions(
    module: Literal["leads", "churn"] | None = None,
    limit: int = Query(default=50, ge=1, le=1_000),
    engine: Engine = Depends(engine_dep),
) -> dict[str, Any]:
    return action_centre(engine, module, limit)
