"""Go-to-market KPIs computed from the funnel tables.

Definitions (all monthly figures use calendar months):

* **CAC** = marketing spend / new customers, over the selected period.
* **Conversion rate** = leads created in the period that converted / leads created in
  the period. Recent cohorts are still converting, so the latest months read low.
* **Churn rate** (logo, monthly) = customers lost in a month / customers active at the
  start of that month, averaged over the period.
* **ARPA** = average MRR per active customer at the end of the period.
* **LTV** = ARPA x gross margin / monthly churn rate.
* **Revenue growth** = change in MRR from the start to the end of the period.
* **ROI** (projected) = (new customers x LTV - spend) / spend.
* **Payback** = months of gross-margin revenue needed to recover CAC.

`compute_dashboard` is a pure function of the tables, so every number is unit-testable.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from revpilot.data.tables import FunnelTables


@dataclass(frozen=True)
class DashboardFilters:
    start: pd.Timestamp  # first day of the first month
    end: pd.Timestamp  # last day of the last month
    channels: tuple[str, ...] | None = None  # None = all channels
    gross_margin: float = 0.80


def _safe_div(numerator: float, denominator: float) -> float | None:
    if denominator == 0 or pd.isna(denominator) or pd.isna(numerator):
        return None
    return float(numerator / denominator)


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def _month_ends(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="ME")


def _active_at(subs: pd.DataFrame, moment: pd.Timestamp) -> pd.Series:
    """Subscriptions active at the end of the given day."""
    return (subs["started_on"] <= moment) & (
        subs["churned_on"].isna() | (subs["churned_on"] > moment)
    )


def _period_kpis(
    leads: pd.DataFrame,
    subs: pd.DataFrame,
    spend: pd.DataFrame,
    filters: DashboardFilters,
    overall_churn: float | None = None,
) -> dict[str, Any]:
    start, end = filters.start, filters.end
    in_period = lambda s: (s >= start) & (s <= end)  # noqa: E731

    period_leads = leads[in_period(leads["created_on"])]
    new_customers = int(in_period(subs["started_on"]).sum())
    total_spend = float(spend.loc[in_period(spend["month"]), "spend_usd"].sum())

    # Monthly logo churn, averaged over months that had customers at the start.
    churn_rates = []
    for month_end in _month_ends(start, end):
        month_start = month_end.replace(day=1)
        active_start = _active_at(subs, month_start - pd.Timedelta(days=1))
        churned = active_start & subs["churned_on"].between(month_start, month_end)
        if active_start.sum():
            churn_rates.append(churned.sum() / active_start.sum())
    churn = float(np.mean(churn_rates)) if churn_rates else None

    active_end = subs[_active_at(subs, end)]
    active_before = subs[_active_at(subs, start - pd.Timedelta(days=1))]
    mrr_end = float(active_end["mrr_usd"].sum())
    mrr_start = float(active_before["mrr_usd"].sum())
    arpa = _safe_div(mrr_end, len(active_end))

    # With few customers (e.g. a single channel), churn can be 0 in the window; fall
    # back to the overall rate rather than reporting infinite LTV.
    churn_for_ltv = churn if churn else overall_churn
    ltv = (
        arpa * filters.gross_margin / churn_for_ltv if arpa is not None and churn_for_ltv else None
    )
    cac = _safe_div(total_spend, new_customers)
    roi = _safe_div(new_customers * ltv - total_spend, total_spend) if ltv is not None else None
    payback = _safe_div(cac, arpa * filters.gross_margin) if cac and arpa else None

    return {
        "leads": len(period_leads),
        "new_customers": new_customers,
        "marketing_spend_usd": round(total_spend, 2),
        "cac_usd": _round(cac),
        "conversion_rate": _round(_safe_div(period_leads["converted"].sum(), len(period_leads)), 4),
        "monthly_churn_rate": _round(churn, 4),
        "active_customers": len(active_end),
        "mrr_usd": round(mrr_end, 2),
        "arpa_usd": _round(arpa),
        "ltv_usd": _round(ltv),
        "ltv_to_cac": _round(_safe_div(ltv, cac) if ltv is not None and cac else None),
        "revenue_growth": _round(_safe_div(mrr_end - mrr_start, mrr_start), 4),
        "roi": _round(roi, 4),
        "payback_months": _round(payback, 1),
    }


def _monthly_series(
    leads: pd.DataFrame, subs: pd.DataFrame, spend: pd.DataFrame, filters: DashboardFilters
) -> list[dict[str, Any]]:
    rows = []
    for month_end in _month_ends(filters.start, filters.end):
        month_start = month_end.replace(day=1)
        in_month = lambda s, a=month_start, b=month_end: (s >= a) & (s <= b)  # noqa: E731
        active_start = _active_at(subs, month_start - pd.Timedelta(days=1))
        churned = int((active_start & in_month(subs["churned_on"])).sum())
        new = int(in_month(subs["started_on"]).sum())
        month_spend = float(spend.loc[spend["month"] == month_start, "spend_usd"].sum())
        month_leads = leads[in_month(leads["created_on"])]
        active_end = _active_at(subs, month_end)
        rows.append(
            {
                "month": month_start.date().isoformat(),
                "leads": len(month_leads),
                "new_customers": new,
                "churned_customers": churned,
                "active_customers": int(active_end.sum()),
                "mrr_usd": round(float(subs.loc[active_end, "mrr_usd"].sum()), 2),
                "marketing_spend_usd": round(month_spend, 2),
                "cac_usd": _round(_safe_div(month_spend, new)),
                "conversion_rate": _round(
                    _safe_div(month_leads["converted"].sum(), len(month_leads)), 4
                ),
                "churn_rate": _round(_safe_div(churned, active_start.sum()), 4),
            }
        )
    return rows


def compute_dashboard(tables: FunnelTables, filters: DashboardFilters) -> dict[str, Any]:
    t = tables.with_timestamps()
    leads = t.leads
    subs = t.subscriptions.merge(
        leads[["id", "channel"]].rename(columns={"id": "lead_id"}), on="lead_id", how="left"
    )
    spend = t.marketing_spend

    all_channels = sorted(spend["channel"].unique().tolist())
    overall = _period_kpis(leads, subs, spend, filters)
    overall_churn = overall["monthly_churn_rate"]

    channels = list(filters.channels) if filters.channels else all_channels
    f_leads = leads[leads["channel"].isin(channels)]
    f_subs = subs[subs["channel"].isin(channels)]
    f_spend = spend[spend["channel"].isin(channels)]
    kpis = _period_kpis(f_leads, f_subs, f_spend, filters, overall_churn)

    by_channel = []
    for channel in channels:
        row = _period_kpis(
            leads[leads["channel"] == channel],
            subs[subs["channel"] == channel],
            spend[spend["channel"] == channel],
            filters,
            overall_churn,
        )
        by_channel.append({"channel": channel, **row})

    return {
        "filters": {
            "start": filters.start.date().isoformat(),
            "end": filters.end.date().isoformat(),
            "channels": channels,
            "gross_margin": filters.gross_margin,
        },
        "available_channels": all_channels,
        "data_range": {
            "first_month": spend["month"].min().date().isoformat(),
            "last_month": spend["month"].max().date().isoformat(),
        },
        "kpis": kpis,
        "monthly": _monthly_series(f_leads, f_subs, f_spend, filters),
        "by_channel": by_channel,
    }


def channel_benchmarks(tables: FunnelTables, gross_margin: float = 0.80) -> list[dict[str, Any]]:
    """Per-channel CAC, conversion and LTV over the full history (for AI prompts)."""
    t = tables.with_timestamps()
    spend = t.marketing_spend
    filters = DashboardFilters(
        start=spend["month"].min(),
        end=spend["month"].max() + pd.offsets.MonthEnd(0),
        gross_margin=gross_margin,
    )
    keys = ("channel", "cac_usd", "conversion_rate", "ltv_usd", "ltv_to_cac", "payback_months")
    return [{k: row[k] for k in keys} for row in compute_dashboard(tables, filters)["by_channel"]]
