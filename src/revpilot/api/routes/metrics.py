"""GTM performance dashboard endpoint."""

from datetime import date, timedelta
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status

from revpilot.analytics.metrics import DashboardFilters, compute_dashboard
from revpilot.api.deps import settings_dep, tables_dep
from revpilot.config import Settings
from revpilot.data.tables import FunnelTables
from revpilot.db.session import get_engine

router = APIRouter(prefix="/metrics", tags=["metrics"])

MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"


@router.get("/dashboard")
def dashboard(
    dataset: str | None = Query(default=None, description="Dataset key; defaults to demo"),
    start: str | None = Query(default=None, pattern=MONTH_PATTERN, description="YYYY-MM"),
    end: str | None = Query(default=None, pattern=MONTH_PATTERN, description="YYYY-MM"),
    channels: list[str] | None = Query(default=None),
    gross_margin: float | None = Query(default=None, gt=0, le=1),
    tables: FunnelTables = Depends(tables_dep),
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    # If a real dataset is requested, serve analytics from the SQL layer
    if dataset and dataset != "demo":
        from revpilot.services.analytics import funnel_summary, kpis, revenue_summary

        engine = get_engine()
        default_end = date.today().replace(day=1)
        default_start = (default_end - timedelta(days=365)).replace(day=1)
        start_dt = date.fromisoformat(f"{start}-01") if start else default_start
        end_dt = date.fromisoformat(f"{end}-01") if end else default_end

        kpi_data = kpis(engine, dataset, start_dt, end_dt)
        monthly_data = revenue_summary(engine, dataset, start_dt, end_dt)
        return {
            "filters": {
                "dataset": dataset,
                "start": start_dt.isoformat(),
                "end": end_dt.isoformat(),
                "gross_margin": gross_margin or settings.gross_margin,
            },
            "kpis": kpi_data,
            "monthly": monthly_data,
        }

    # Legacy path for demo/synthetic data using the original tables-based approach
    months = pd.to_datetime(tables.marketing_spend["month"])
    last = months.max()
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
