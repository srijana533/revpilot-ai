"""Shared builders for the canonical funnel tables and their monthly summaries.

Account churn definition (used for every dataset, so numbers are comparable):
an account is *churned* once it has had no revenue for INACTIVITY_MONTHS consecutive
months. It is counted as churning in the first month without revenue. Months too close
to the end of the data to confirm inactivity get `None` (unknown), not 0.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

INACTIVITY_MONTHS = 3

LEAD_COLUMNS = [
    "external_id",
    "channel",
    "created_on",
    "converted",
    "converted_on",
    "account_id",
    "segment",
    "lead_type",
    "owner_id",
]


@dataclass
class FunnelData:
    """Everything the funnel module needs for one dataset, ready to load."""

    leads: pd.DataFrame
    account_months: pd.DataFrame
    monthly: pd.DataFrame
    segment_monthly: pd.DataFrame
    spend: pd.DataFrame | None = None  # recorded spend (synthetic only)
    extra_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    quality_notes: list[str] = field(default_factory=list)
    periods: dict[str, Any] = field(default_factory=dict)


def month_start(values: Any) -> pd.Series:
    """Datetime-like values -> first day of their month, as `date` objects."""
    stamps: pd.Series = pd.to_datetime(pd.Series(values))
    return stamps.dt.to_period("M").dt.to_timestamp().dt.date


def finish_leads(leads: pd.DataFrame) -> pd.DataFrame:
    """Validate canonical lead columns and add derived month/duration columns."""
    missing = [c for c in LEAD_COLUMNS if c not in leads.columns]
    if missing:
        raise ValueError(f"Lead frame missing columns: {missing}")
    out = leads[LEAD_COLUMNS].copy()
    out["external_id"] = out["external_id"].astype(str)
    out["channel"] = out["channel"].fillna("unknown").astype(str)
    out["created_on"] = pd.to_datetime(out["created_on"]).dt.date
    out["converted"] = out["converted"].astype(bool)
    converted_on = pd.to_datetime(out["converted_on"])
    # A conversion can't precede the lead; clip data-entry errors to the lead date.
    converted_on = converted_on.where(
        converted_on.isna() | (converted_on >= pd.to_datetime(out["created_on"])),
        pd.to_datetime(out["created_on"]),
    )
    out["converted_on"] = converted_on.dt.date.where(out["converted"], None)
    out["created_month"] = month_start(out["created_on"]).to_numpy()
    out["converted_month"] = [
        d.replace(day=1) if isinstance(d, date) else None for d in out["converted_on"]
    ]
    days = (pd.to_datetime(out["converted_on"]) - pd.to_datetime(out["created_on"])).dt.days
    out["days_to_convert"] = days.where(out["converted"]).astype("Int64")
    out = out.astype(object).where(out.notna(), None)
    out["converted"] = out["converted"].astype(bool)  # keep a real boolean column
    if out["external_id"].duplicated().any():
        raise ValueError("Duplicate lead ids")
    return out


def build_monthly(
    account_months: pd.DataFrame,
    months: pd.PeriodIndex,
    extras: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Monthly revenue, active/new/churned accounts from per-account monthly revenue."""
    am = account_months[account_months["revenue"] > 0].copy()
    am["period"] = pd.to_datetime(am["month"]).dt.to_period("M")
    end = months.max()

    by_month = am.groupby("period").agg(
        revenue=("revenue", "sum"),
        orders=("orders", "sum"),
        active_accounts=("account_id", "nunique"),
    )
    first = am.groupby("account_id")["period"].min()
    last = am.groupby("account_id")["period"].max()
    new = first.value_counts()
    churn_month = last + 1
    confirmed = (last + INACTIVITY_MONTHS) <= end
    churned = churn_month[confirmed].value_counts()

    frame = pd.DataFrame(index=months)
    frame = frame.join(by_month).fillna({"revenue": 0.0, "orders": 0, "active_accounts": 0})
    frame["new_accounts"] = new.reindex(months, fill_value=0).to_numpy()
    churned_values = churned.reindex(months, fill_value=0).astype(float)
    unknown = (months + (INACTIVITY_MONTHS - 1)) > end
    churned_values[unknown] = np.nan
    # The first month has no prior month, so churn into it is undefined.
    churned_values.iloc[0] = np.nan
    frame["churned_accounts"] = churned_values.to_numpy()

    for column in ("buyers", "avg_review_score", "late_delivery_rate"):
        frame[column] = np.nan
    if extras is not None:
        for column in extras.columns:
            frame[column] = extras[column].reindex(months).to_numpy()

    frame = frame.reset_index(names="period")
    frame["month"] = frame["period"].dt.to_timestamp().dt.date
    frame["orders"] = frame["orders"].astype(int)
    frame["active_accounts"] = frame["active_accounts"].astype(int)
    frame["churned_accounts"] = frame["churned_accounts"].astype("Int64")
    frame["buyers"] = frame["buyers"].astype("Int64")
    columns = [
        "month",
        "revenue",
        "orders",
        "active_accounts",
        "new_accounts",
        "churned_accounts",
        "buyers",
        "avg_review_score",
        "late_delivery_rate",
    ]
    out = frame[columns]
    return out.astype(object).where(out.notna(), None)


def build_segment_monthly(sales: pd.DataFrame, segment_column: str) -> pd.DataFrame:
    """Revenue and orders per segment per month from item-level sales."""
    grouped = (
        sales.groupby(["month", segment_column])
        .agg(revenue=("revenue", "sum"), orders=("order_id", "nunique"))
        .reset_index()
        .rename(columns={segment_column: "segment"})
    )
    grouped["revenue"] = grouped["revenue"].round(2)
    return grouped


def contiguous_active_months(counts: pd.Series, min_share_of_median: float = 0.1) -> pd.PeriodIndex:
    """Longest run of consecutive months whose volume is at least a share of the median.

    Removes sparse start-up months and partial trailing months from real exports.
    """
    counts = counts.sort_index()
    full = pd.period_range(counts.index.min(), counts.index.max(), freq="M")
    counts = counts.reindex(full, fill_value=0)
    ok = counts >= min_share_of_median * counts[counts > 0].median()
    best: tuple[int, int] = (0, -1)
    start = None
    for i, flag in enumerate(ok.to_numpy()):
        if flag and start is None:
            start = i
        if (not flag or i == len(ok) - 1) and start is not None:
            stop = i if flag else i - 1
            if stop - start > best[1] - best[0]:
                best = (start, stop)
            start = None
    return full[best[0] : best[1] + 1]
