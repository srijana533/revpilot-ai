"""Decision engine — no AI calls. Budget optimizer, what-if planner, action centre."""

from datetime import date, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Engine

from revpilot.config import Settings
from revpilot.db.models import EntityScore
from revpilot.services.analytics import channel_performance, kpis
from revpilot.services.assumptions import get_assumptions


def _last_12(engine: Engine, dataset: str) -> tuple[date, date]:
    from sqlalchemy import func
    from revpilot.db.models import GTMMonthly

    with engine.connect() as conn:
        max_month = conn.execute(
            func.max(GTMMonthly.month).select().where(GTMMonthly.dataset == dataset)
        ).scalar_one_or_none()

    if max_month is None:
        end = date.today().replace(day=1)
    else:
        end = max_month if isinstance(max_month, date) else date.fromisoformat(str(max_month))

    start = (end.replace(day=1) - timedelta(days=365)).replace(day=1)
    return start, end


def budget_optimizer(
    engine: Engine,
    settings: Settings,
    monthly_budget: float,
    dataset: str,
) -> dict[str, Any]:
    """Allocate monthly_budget across channels by efficiency score."""
    start, end = _last_12(engine, dataset)
    channels = channel_performance(engine, dataset, start, end)
    assumptions = get_assumptions(engine, dataset)

    if not channels:
        return {
            "dataset": dataset,
            "monthly_budget": monthly_budget,
            "method_note": "No historical channel data found.",
            "channels": [],
        }

    # Efficiency = conversion_rate / max(estimated_cac, 1)
    for ch in channels:
        cr = ch.get("conversion_rate", 0.0)
        cac = ch.get("estimated_cac", 1.0) or 1.0
        ch["_efficiency"] = cr / max(cac, 1.0)

    total_efficiency = sum(ch["_efficiency"] for ch in channels) or 1.0

    # Initial proportional allocation
    for ch in channels:
        ch["_alloc"] = monthly_budget * ch["_efficiency"] / total_efficiency

    # Soft cap: no channel > 50% of budget
    cap = monthly_budget * 0.5
    capped = False
    for ch in channels:
        if ch["_alloc"] > cap:
            ch["_alloc"] = cap
            capped = True

    # Renormalize if capped
    if capped:
        total_alloc = sum(ch["_alloc"] for ch in channels)
        if total_alloc < monthly_budget:
            remainder = monthly_budget - total_alloc
            uncapped = [ch for ch in channels if ch["_alloc"] < cap]
            if uncapped:
                extra_total = sum(ch["_efficiency"] for ch in uncapped) or 1.0
                for ch in uncapped:
                    ch["_alloc"] += remainder * ch["_efficiency"] / extra_total

    # Build result
    result_channels = []
    for ch in channels:
        suggested = round(ch["_alloc"], 2)
        cpl_key = f"cpl_{ch['channel'].lower().replace(' ', '_').replace('/', '_').replace('-', '_')}"
        cpl = assumptions.get(cpl_key, 300.0)
        expected_leads = round(suggested / max(cpl, 1.0), 1)
        cr = ch.get("conversion_rate", 0.0)
        expected_conversions = round(expected_leads * cr, 1)
        estimated_cac = ch.get("estimated_cac", None)
        estimated_ltv = ch.get("estimated_ltv", None)
        expected_revenue = round(expected_conversions * (estimated_ltv or 0), 2)
        result_channels.append(
            {
                "channel": ch["channel"],
                "suggested_budget": suggested,
                "expected_leads": expected_leads,
                "expected_conversions": expected_conversions,
                "expected_revenue": expected_revenue,
                "expected_cac": estimated_cac,
                "is_estimate": True,
            }
        )

    return {
        "dataset": dataset,
        "monthly_budget": monthly_budget,
        "method_note": (
            "Channels ranked by efficiency (conversion_rate / CAC). "
            "No single channel exceeds 50% of budget."
        ),
        "channels": result_channels,
    }


def what_if(
    engine: Engine,
    settings: Settings,
    dataset: str,
    changes: dict[str, Any],
) -> dict[str, Any]:
    """Project 12 months forward with optional overrides applied to base KPIs."""
    start, end = _last_12(engine, dataset)
    base = kpis(engine, dataset, start, end)

    # Apply overrides
    conversion_rate = changes.get("conversion_rate", base.get("conversion_rate", 0.05))
    churn_rate = changes.get("churn_rate", base.get("estimated_churn_rate", 0.02))
    monthly_budget = changes.get("monthly_budget", None)
    avg_revenue = changes.get("avg_revenue_per_account", None)

    active_accounts = base.get("active_accounts", 100)
    assumptions = get_assumptions(engine, dataset)
    avg_cpl = sum(v for k, v in assumptions.items() if k.startswith("cpl_")) / max(
        sum(1 for k in assumptions if k.startswith("cpl_")), 1
    )

    if avg_revenue is None:
        total_rev = base.get("total_revenue", 0) or 0
        avg_revenue = (total_rev / max(active_accounts * 12, 1)) if active_accounts else 1000.0

    projections = []
    today = end
    cur_active = active_accounts

    for m in range(12):
        future_month = (today.replace(day=1) + timedelta(days=32 * (m + 1))).replace(day=1)

        # New accounts = budget * conversion_rate / cpl
        if monthly_budget:
            new_accounts = round(monthly_budget * conversion_rate / max(avg_cpl, 1))
        else:
            new_accounts = round(cur_active * conversion_rate * 0.1)

        churned = round(cur_active * churn_rate)
        cur_active = max(cur_active + new_accounts - churned, 0)
        monthly_revenue = cur_active * avg_revenue

        projections.append(
            {
                "month": future_month.isoformat(),
                "revenue": round(monthly_revenue, 2),
                "active_accounts": cur_active,
                "new_accounts": new_accounts,
                "churned_accounts": churned,
                "is_estimate": True,
            }
        )

    return {
        "dataset": dataset,
        "changes_applied": changes,
        "projections": projections,
    }


def action_centre(
    engine: Engine,
    settings: Settings,
    dataset: str,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Ranked list of actions: open leads + at-risk customers."""
    # Open leads
    lead_stmt = (
        select(EntityScore)
        .where(
            EntityScore.dataset == dataset,
            EntityScore.module == "leads",
            EntityScore.outcome.is_(None),
        )
        .order_by(EntityScore.probability.desc())
    )
    # At-risk customers (churn dataset)
    churn_stmt = (
        select(EntityScore)
        .where(
            EntityScore.module == "churn",
        )
        .order_by(EntityScore.probability.desc())
    )

    with engine.connect() as conn:
        lead_rows = list(conn.execute(lead_stmt).mappings())
        churn_rows = list(conn.execute(churn_stmt).mappings())

    DEFAULT_LEAD_VALUE = 1000.0
    DEFAULT_MONTHLY_CHURN_VALUE = 65.0

    actions = []

    for row in lead_rows:
        monthly_val = float(row["monthly_value"] or DEFAULT_LEAD_VALUE)
        prob = float(row["probability"])
        expected_value = round(prob * monthly_val, 2)
        grade = row["grade"]
        action_type = "call" if grade in ("A", "B") else "nurture"
        reasons = row["reasons"] or []
        reason_text = reasons[0]["label"] if reasons else "High engagement signal"
        actions.append(
            {
                "entity_id": row["entity_id"],
                "label": row["label"],
                "module": "leads",
                "dataset": row["dataset"],
                "action_type": action_type,
                "reason": reason_text,
                "probability": round(prob, 4),
                "grade": grade,
                "expected_value": expected_value,
            }
        )

    for row in churn_rows:
        monthly_val = float(row["monthly_value"] or DEFAULT_MONTHLY_CHURN_VALUE)
        prob = float(row["probability"])
        expected_value = round(prob * monthly_val, 2)
        grade = row["grade"]
        # Churn: high probability = high risk; A/B in churn scoring = most at risk
        # We invert: grade A/B in churn = highest churn prob = most urgent to save
        action_type = "save" if grade in ("A", "B") else "monitor"
        reasons = row["reasons"] or []
        reason_text = reasons[0]["label"] if reasons else "High churn risk"
        actions.append(
            {
                "entity_id": row["entity_id"],
                "label": row["label"],
                "module": "churn",
                "dataset": row["dataset"],
                "action_type": action_type,
                "reason": reason_text,
                "probability": round(prob, 4),
                "grade": grade,
                "expected_value": expected_value,
            }
        )

    actions.sort(key=lambda a: a["expected_value"], reverse=True)
    return actions[:limit]
