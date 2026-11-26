"""GTM performance dashboard endpoint."""

from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status

from revpilot.analytics.metrics import DashboardFilters, compute_dashboard
from revpilot.api.deps import settings_dep, tables_dep
from revpilot.config import Settings
from revpilot.data.tables import FunnelTables

router = APIRouter(prefix="/metrics", tags=["metrics"])

MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"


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
