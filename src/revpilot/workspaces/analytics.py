"""Compute company facts using only validated records in the selected workspace."""

import itertools
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from revpilot.services.analytics import wilson
from revpilot.services.decisions import allocate
from revpilot.services.forecast import MIN_HISTORY, backtest, simulate
from revpilot.workspaces.models import DataRow, Workspace
from revpilot.workspaces.schemas import PlanRequest


def company_rows(db: Session, workspace_id: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for kind, values, import_id in db.execute(
        select(DataRow.kind, DataRow.values, DataRow.import_id).where(
            DataRow.workspace_id == workspace_id
        )
    ):
        grouped[kind].append({**values, "_import": import_id})
    return grouped


def _sum(rows: list[dict], field: str) -> float:
    return float(sum((Decimal(str(row[field])) for row in rows), Decimal(0)))


def _ratio(n: float | None, d: float | None) -> float | None:
    return round(n / d, 6) if n is not None and d else None


def _count_flag(rows: list[dict], field: str) -> int | None:
    return sum(row[field] for row in rows) if rows and all(field in row for row in rows) else None


def _converted_customers(rows: list[dict], conversions: int | None) -> int | None:
    if conversions is None:
        return None
    converted = [row for row in rows if row["converted"]]
    if any(not row.get("converted_customer_id") for row in converted):
        return None
    return len({row["converted_customer_id"] for row in converted})


def _previous_month(month: str) -> str:
    return (date.fromisoformat(month + "-01") - timedelta(days=1)).strftime("%Y-%m")


def _date_span(rows: list[dict], key: str) -> tuple[str, str] | None:
    dates = [row[key][:7] for row in rows if key in row]
    return (min(dates), max(dates)) if dates else None


def _source(rows: list[dict]) -> list[str]:
    return sorted({row["_import"] for row in rows})


def _channels(leads: list[dict], spend: list[dict], periods_align: bool) -> list[dict]:
    per_channel: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"leads": [], "spend": []})
    for row in leads:
        if row.get("channel"):
            per_channel[row["channel"]]["leads"].append(row)
    for row in spend:
        if row.get("channel"):
            per_channel[row["channel"]]["spend"].append(row)
    results = []
    for channel, values in sorted(per_channel.items()):
        found, costs = values["leads"], values["spend"]
        conversions = _count_flag(found, "converted")
        customers = _converted_customers(found, conversions)
        cost = _sum(costs, "spend") if costs else None
        aligned = (
            periods_align
            and bool(found)
            and bool(costs)
            and {row["created_date"][:7] for row in found} == {row["date"][:7] for row in costs}
        )
        low, high = wilson(conversions, len(found)) if conversions is not None else (None, None)
        results.append(
            {
                "channel": channel,
                "leads": len(found) if found else None,
                "converted": conversions,
                "converted_customers": customers,
                "spend": cost,
                "conversion_rate": _ratio(conversions, len(found)),
                "conversion_low": low,
                "conversion_high": high,
                "cpl": _ratio(cost, len(found)) if aligned else None,
                "cac": _ratio(cost, customers) if aligned else None,
                "spend_months": len({row["date"][:7] for row in costs}),
                "periods_align": aligned,
                "sources": _source(found + costs),
            }
        )
    return results


def _retention(
    subscriptions: list[dict], events: list[dict], month: str | None
) -> tuple[float | None, list[dict], dict]:
    if not month or not subscriptions:
        return None, [], {}
    lost_events = [row for row in events if row["churn_date"][:7] == month]
    month_start = month + "-01"
    active = {
        row["customer_id"]
        for row in subscriptions
        if row["started_date"] < month_start and row.get("ended_date", "9999") >= month_start
    }
    ending = {row["customer_id"] for row in subscriptions if row.get("ended_date", "")[:7] == month}
    continuing = {
        row["customer_id"]
        for row in subscriptions
        if row["started_date"][:7] <= month and row.get("ended_date", "9999")[:7] > month
    }
    explicit = {row["customer_id"] for row in lost_events}
    lost = ((ending - continuing) | explicit) & active
    # A file with no event rows and no recorded ends provides no way to verify zero losses.
    observed = bool(events) or any("ended_date" in row for row in subscriptions)
    rate = _ratio(len(lost), len(active)) if observed else None
    return (
        rate,
        subscriptions + events,
        {
            "month": month,
            "starting_accounts": len(active),
            "lost_accounts": len(lost) if observed else None,
        },
    )


def company_context(db: Session, workspace: Workspace) -> dict:
    rows = company_rows(db, workspace.id)
    revenue = rows["revenue"] or rows["sales"]
    spend = rows["marketing_spend"] or rows["campaigns"]
    leads = rows["leads"]
    metrics: dict[str, dict] = {}
    warnings: list[str] = []
    periods = defaultdict(list)
    for row in revenue:
        periods[row["date"][:7]].append(row)
    monthly = [
        {"month": month, "revenue": _sum(records, "revenue"), "sources": _source(records)}
        for month, records in sorted(periods.items())
    ]
    latest = monthly[-1]["month"] if monthly else None

    def metric(
        key: str,
        value: Any,
        source: list[dict],
        trace: str,
        missing: str,
        provenance: str = "actual",
    ) -> None:
        metrics[key] = {
            "value": value,
            "provenance": provenance,
            "source_ids": _source(source),
            "calculation": trace,
            "missing": missing if value is None else None,
        }
        if value is None:
            warnings.append(missing)

    if rows["revenue"] and rows["sales"]:
        warnings.append("Revenue imports take precedence over sales to avoid double-counting.")
    if rows["marketing_spend"] and rows["campaigns"]:
        warnings.append(
            "Spend imports take precedence over campaign spend to avoid double-counting."
        )
    metric(
        "total_revenue",
        _sum(revenue, "revenue") if revenue else None,
        revenue,
        "Sum of imported revenue amounts",
        "Import revenue or sales records.",
    )
    latest_rows = periods.get(latest, []) if latest else []
    metric(
        "monthly_revenue",
        monthly[-1]["revenue"] if monthly else None,
        latest_rows,
        "Revenue summed for the latest imported month",
        "Import dated revenue or sales.",
    )
    prior = periods.get(_previous_month(latest), []) if latest else []
    growth = (
        _ratio(_sum(latest_rows, "revenue") - _sum(prior, "revenue"), _sum(prior, "revenue"))
        if latest_rows and prior
        else None
    )
    metric(
        "revenue_growth",
        growth,
        latest_rows + prior,
        "(Latest month revenue - prior month revenue) ÷ prior month revenue",
        "Revenue growth needs adjacent imported months and nonzero prior revenue.",
    )
    channel_declines = []
    if latest_rows and prior and all(row.get("channel") for row in [*latest_rows, *prior]):
        channels_in_period = {row["channel"] for row in [*latest_rows, *prior]}
        for channel in sorted(channels_in_period):
            current_rows = [row for row in latest_rows if row["channel"] == channel]
            previous_rows = [row for row in prior if row["channel"] == channel]
            delta = round(_sum(current_rows, "revenue") - _sum(previous_rows, "revenue"), 2)
            if delta < 0:
                channel_declines.append(
                    {
                        "channel": channel,
                        "change": delta,
                        "sources": _source(current_rows + previous_rows),
                    }
                )
        channel_declines.sort(key=lambda row: row["change"])
    if latest:
        warnings.append(
            "The last imported month can be partial. Confirm date coverage before comparing."
        )
    qualified = _count_flag(leads, "qualified")
    conversions = _count_flag(leads, "converted")
    metric(
        "leads",
        len(leads) if leads else None,
        leads,
        "Count of unique lead records",
        "Import a leads dataset.",
    )
    metric(
        "qualified_leads",
        qualified,
        leads,
        "Count of leads marked qualified",
        "Qualified leads require qualification status for every lead in the calculation.",
    )
    metric(
        "converted_leads",
        conversions,
        leads,
        "Count of leads marked converted",
        "Converted leads need explicit conversion flags or dates.",
    )
    customers = _converted_customers(leads, conversions)
    metric(
        "converted_customers",
        customers,
        leads,
        "Distinct customer IDs on converted leads",
        "Converted customers need conversion labels and customer IDs on converted leads.",
    )
    metric(
        "conversion_rate",
        _ratio(conversions, len(leads)),
        leads,
        "Converted leads ÷ imported leads",
        "Conversion rate needs complete conversion labels.",
    )
    marketing = _sum(spend, "spend") if spend else None
    metric(
        "marketing_expenditure",
        marketing,
        spend,
        "Sum of observed marketing spend",
        "Import marketing spend or campaign costs.",
    )
    aligned = bool(leads and spend) and (
        {row["created_date"][:7] for row in leads} == {row["date"][:7] for row in spend}
    )
    metric(
        "cac",
        _ratio(marketing, customers) if aligned else None,
        leads + spend,
        "Observed spend divided by unique converted customers in matching cohort months",
        "CAC needs spend and identifiable converted customers over matching cohort months.",
    )
    metric(
        "cpl",
        _ratio(marketing, len(leads)) if aligned else None,
        leads + spend,
        "Observed spend ÷ leads in matching acquisition-cohort months",
        "CPL needs spend and lead records over matching months.",
    )
    account_count = (
        len({row["customer_id"] for row in latest_rows})
        if (latest_rows and all("customer_id" in row for row in latest_rows))
        else 0
    )
    arpa = _ratio(_sum(latest_rows, "revenue"), account_count)
    metric(
        "arpa",
        arpa,
        latest_rows,
        "Latest month revenue ÷ distinct billed customer IDs",
        "ARPA needs customer identifiers on every latest-month revenue row.",
    )
    retention_month = latest
    if not retention_month:
        dates = [row["churn_date"] for row in rows["churn"]]
        dates.extend(row["ended_date"] for row in rows["subscriptions"] if "ended_date" in row)
        retention_month = max(dates)[:7] if dates else None
    churn, retention_sources, cohort = _retention(
        rows["subscriptions"], rows["churn"], retention_month
    )
    metric(
        "churn_rate",
        churn,
        retention_sources,
        "Lost starting accounts ÷ starting accounts",
        "Churn needs dated subscriptions, a starting cohort and observed loss records.",
    )
    metric(
        "retention_rate",
        round(1 - churn, 6) if churn is not None else None,
        retention_sources,
        "1 - observed churn rate",
        "Retention rate needs the same starting cohort and lost-account data as churn.",
    )
    margin = workspace.assumptions.get("gross_margin")
    ltv = _ratio(arpa * margin, churn) if arpa is not None and margin is not None else None
    metric(
        "ltv",
        ltv,
        latest_rows + retention_sources,
        "Monthly billed ARPA x gross-margin assumption ÷ monthly churn",
        "LTV needs billed ARPA, nonzero observed churn and a gross-margin assumption.",
        "estimate",
    )
    if any(not row.get("channel") for row in leads + spend):
        warnings.append("Channel results omit records without an acquisition channel.")
    return {
        "workspace_id": workspace.id,
        "currency": workspace.currency,
        "profile": workspace.profile,
        "business": workspace.business,
        "assumptions": workspace.assumptions,
        "datasets": [
            {"kind": kind, "rows": len(records), "sources": _source(records)}
            for kind, records in sorted(rows.items())
            if records
        ],
        "metrics": metrics,
        "revenue_months": monthly,
        "channel_declines": channel_declines,
        "retention_cohort": cohort,
        "channels": _channels(leads, spend, aligned),
        "warnings": warnings,
        "lead_period": _date_span(leads, "created_date"),
    }


def growth_plan(context: dict, draft: PlanRequest) -> dict:
    metrics = context["metrics"]
    assumptions = context["assumptions"]
    observed_rate = metrics["conversion_rate"]["value"]
    observed_cpl = metrics["cpl"]["value"]
    rate = draft.conversion_rate or observed_rate or assumptions.get("conversion_rate")
    cpl = draft.cpl or observed_cpl or assumptions.get("cpl")
    assumptions_used = {
        "conversion_rate": "user input"
        if draft.conversion_rate
        else "company records"
        if observed_rate
        else "workspace assumption",
        "cpl": "user input"
        if draft.cpl
        else "company records"
        if observed_cpl
        else "workspace assumption",
    }
    if not rate or not cpl:
        return {
            "ready": False,
            "warnings": [
                "Import matching lead and spend data or enter a positive conversion rate and CPL."
            ],
        }
    lead_count = draft.target_customers / rate
    channels = [
        row
        for row in context["channels"]
        if row["cpl"] and row["conversion_low"] and row["leads"] >= 20
    ]
    warnings = ["Projections assume the selected conversion rate and CPL continue."]
    by_channel = []
    if channels:
        budgets, overflow = allocate(
            [row["conversion_low"] / row["cpl"] for row in channels],
            [2 * row["spend"] / row["spend_months"] * draft.horizon_months for row in channels],
            draft.budget,
            0.5,
        )
        for row, budget, extra in zip(channels, budgets, overflow, strict=True):
            amount = budget / row["cpl"]
            by_channel.append(
                {
                    "channel": row["channel"],
                    "budget": budget,
                    "above_historical_scale": extra,
                    "leads": round(amount, 2),
                    "customers_low": round(amount * row["conversion_low"], 2),
                    "customers": round(amount * row["conversion_rate"], 2),
                    "customers_high": round(amount * row["conversion_high"], 2),
                    "source_ids": row["sources"],
                }
            )
    else:
        warnings.append(
            "A channel split needs matched spend and at least 20 labeled leads per channel."
        )
    return {
        "ready": True,
        "provenance": "projection",
        "currency": context["currency"],
        "horizon_months": draft.horizon_months,
        "assumptions": assumptions_used,
        "conversion_rate": rate,
        "cpl": cpl,
        "required_leads": round(lead_count, 2),
        "required_budget": round(lead_count * cpl, 2),
        "max_cac": round(draft.budget / draft.target_customers, 2),
        "scenarios": [
            {
                "case": name,
                "customers": round(draft.budget / (cpl * cost) * min(1, rate * conversion), 2),
            }
            for name, conversion, cost in (
                ("Conservative", 0.8, 1.2),
                ("Baseline", 1.0, 1.0),
                ("Optimistic", 1.2, 0.8),
            )
        ],
        "allocation": by_channel,
        "warnings": warnings,
    }


def company_forecast(context: dict) -> dict:
    import numpy as np

    monthly = context["revenue_months"]
    consecutive = len(monthly) >= MIN_HISTORY and all(
        _previous_month(right["month"]) == left["month"]
        for left, right in itertools.pairwise(monthly)
    )
    if not consecutive or not all(row["revenue"] > 0 for row in monthly):
        return {
            "ready": False,
            "warning": "Import at least nine consecutive positive revenue months.",
        }
    history = np.array([row["revenue"] for row in monthly], dtype=float)
    quantiles = np.percentile(simulate(history, 3), [10, 50, 90], axis=0)
    last = date.fromisoformat(monthly[-1]["month"] + "-01")
    points = []
    for offset, (low, median, high) in enumerate(quantiles.T, start=1):
        year, month = divmod(last.year * 12 + last.month - 1 + offset, 12)
        points.append(
            {
                "month": f"{year:04d}-{month + 1:02d}",
                "p10": round(float(low), 2),
                "p50": round(float(median), 2),
                "p90": round(float(high), 2),
            }
        )
    return {
        "ready": True,
        "provenance": "projection",
        "currency": context["currency"],
        "forecast": points,
        "backtest": backtest(history),
        "source_ids": sorted({sid for row in monthly for sid in row["sources"]}),
    }
