"""Growth Goal Planner and planning-currency endpoints (deterministic, no AI)."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import Engine

from revpilot.api.deps import engine_dep
from revpilot.services.currency import CurrencyError, rates_table
from revpilot.services.planner import GoalRequest, plan_goal

router = APIRouter(tags=["planner"])


@router.post("/planner/goal")
def goal(request: GoalRequest, engine: Engine = Depends(engine_dep)) -> dict[str, Any]:
    """Feasibility, channel split, weekly targets, scenarios and a 30/60/90-day roadmap."""
    return plan_goal(engine, request)


@router.get("/currency/rates")
def rates(base: str = Query(default="USD", min_length=3, max_length=3)) -> dict[str, Any]:
    """Supported planning currencies with reference FX rates (an editable assumption)."""
    try:
        return rates_table(base)
    except CurrencyError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
