"""GTM metrics endpoints.

* `/metrics/overview`: revenue, accounts, churn and segments for any funnel dataset (SQL).
* `/metrics/dashboard`: the original synthetic-demo dashboard (recorded spend, pandas).
"""

from datetime import date
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import Engine

from revpilot.analytics.metrics import DashboardFilters, compute_dashboard
from revpilot.api.deps import engine_dep, settings_dep, tables_dep
from revpilot.config import Settings
from revpilot.data.tables import FunnelTables
from revpilot.services.analytics import olist_operations, revenue_overview

router = APIRouter(prefix="/metrics", tags=["metrics"])

MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"


def _month(value: str | None) -> date | None:
    return date.fromisoformat(f"{value}-01") if value else None


@router.get("/overview")
def overview(
    dataset: str = Query(..., description="olist or demo"),
    start: str | None = Query(default=None, pattern=MONTH_PATTERN),
    end: str | None = Query(default=None, pattern=MONTH_PATTERN),
    engine: Engine = Depends(engine_dep),
) -> dict[str, Any]:
    result = revenue_overview(engine, dataset, _month(start), _month(end))
    if dataset == "olist":
        result["operations"] = olist_operations(engine)
    return result


@router.get("/dashboard")
def dashboard(
    start: str | None = Query(default=None, pattern=MONTH_PATTERN, description="YYYY-MM"),
    end: str | None = Query(default=None, pattern=MONTH_PATTERN, description="YYYY-MM"),
    channels: list[str] | None = Query(default=None),
    gross_margin: float | None = Query(default=None, gt=0, le=1),
    tables: FunnelTables = Depends(tables_dep),
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    months = pd.to_datetime(tables.marketing_spend["month"])
    last = months.max()
    # Default: the last 12 months of data.
    start_ts = pd.Timestamp(f"{start}-01") if start else last - pd.DateOffset(months=11)
    end_ts = (pd.Timestamp(f"{end}-01") if end else last) + pd.offsets.MonthEnd(0)
    if start_ts > end_ts:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "start must be before end")

    known = set(tables.marketing_spend["channel"])
    if channels and (unknown := set(channels) - known):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"Unknown channel(s): {sorted(unknown)}"
        )

    filters = DashboardFilters(
        start=start_ts,
        end=end_ts,
        channels=tuple(channels) if channels else None,
        gross_margin=gross_margin or settings.gross_margin,
    )
    return compute_dashboard(tables, filters)
