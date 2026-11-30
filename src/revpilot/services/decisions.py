"""Decision engine: budget allocation, what-if planning and the ranked action list.

Everything here is deterministic and derived from `analytics.channel_economics` (actual
funnel data + labelled assumptions). No AI is involved, so the same inputs always give the
same recommendation, and every projected number can be traced to its inputs.

Budget optimizer
* Each channel's value per unit of spend = conversion rate x value per conversion / CPL
  (i.e. LTV:CAC). Channels are ranked by the *pessimistic* end of their conversion-rate
  interval, so channels with little data don't win on luck.
* Returns are linear only up to a point, so each channel is capped at `scale_limit` x its
  historical monthly spend (its "proven scale") and at `max_share` of the budget.
* Money is allocated greedily to the best channel until its cap, then the next. If the
  budget exceeds the proven scale of all channels, the remainder is spread over the best
  channels and flagged as "above proven scale" (results there are less certain).
* Channels whose value per spend is below 1 (each unit of spend returns less than a unit of
  value) only receive money when nothing better has room left; they are flagged.
"""

from datetime import date
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Engine

from revpilot.db.models import EntityScore
from revpilot.services.analytics import (
    AnalyticsError,
    channel_economics,
    churn_stats,
    dataset_info,
    monthly_series,
)
from revpilot.services.assumptions import get_assumptions

MIN_LEADS = 20
DEFAULT_MAX_SHARE = 0.5
DEFAULT_SCALE_LIMIT = 2.0
# Buckets for leads whose source wasn't recorded: you can't buy more of them.
NOT_ACTIONABLE = {"unknown", "other", "other (small sources)"}


def _cents(amounts: list[float], total: float) -> list[float]:
    """Round to cents so the parts add up exactly to `total`."""
    if not amounts:
        return []
    cents = [round(a * 100) for a in amounts]
    cents[max(range(len(cents)), key=lambda i: cents[i])] += round(total * 100) - sum(cents)
    return [c / 100 for c in cents]


def allocate(
    efficiency: list[float], capacity: list[float], budget: float, max_share: float
) -> tuple[list[float], list[float]]:
    """Greedy allocation. Returns (amount per channel, part of it above proven scale).

    `efficiency` is value per unit of spend; `capacity` is each channel's proven scale.
    """
    n = len(efficiency)
    if n == 0 or budget <= 0:
        return [0.0] * n, [0.0] * n
    share_cap = budget * max(max_share, 1.0 / n)
    order = sorted(range(n), key=lambda i: efficiency[i], reverse=True)
    alloc = [0.0] * n
    remaining = budget

    # 1. Within proven scale, best channel first.
    for i in order:
        give = min(remaining, capacity[i], share_cap)
        alloc[i] += give
        remaining -= give
    within = list(alloc)
    # 2. Above proven scale, still respecting the share cap.
    for i in order:
        if remaining <= 1e-9:
            break
        give = min(remaining, share_cap - alloc[i])
        if give > 0:
            alloc[i] += give
            remaining -= give
    # 3. Anything left (only possible with tiny caps): split by efficiency.
    if remaining > 1e-9:
        weights = [max(efficiency[i], 1e-9) for i in range(n)]
        for i in range(n):
            alloc[i] += remaining * weights[i] / sum(weights)

    alloc = _cents(alloc, budget)
    above = [max(0.0, round(alloc[i] - within[i], 2)) for i in range(n)]
    return alloc, above


def _project(channel: dict[str, Any], spend: float) -> dict[str, Any]:
    cpl = channel["cpl"] or 0.0
    leads = spend / cpl if cpl else 0.0
    value = channel["value_per_conversion"] or 0.0
    conv = leads * channel["conversion_rate"]
    conv_low = leads * channel["conversion_rate_low"]
    conv_high = leads * channel["conversion_rate_high"]
    return {
        "leads": round(leads, 1),
        "conversions": round(conv, 1),
        "conversions_low": round(conv_low, 1),
        "conversions_high": round(conv_high, 1),
        "value": round(conv * value, 2),
        "value_low": round(conv_low * value, 2),
        "value_high": round(conv_high * value, 2),
        "cac": channel["cac"],
        "roi": round((conv * value - spend) / spend, 4) if spend else None,
    }


def _sum_projection(rows: list[dict[str, Any]], budget: float) -> dict[str, Any]:
    keys = (
        "leads",
        "conversions",
        "conversions_low",
        "conversions_high",
        "value",
        "value_low",
        "value_high",
    )
    totals = {k: round(sum(r[k] for r in rows), 2) for k in keys}
    totals["spend"] = round(budget, 2)
    totals["cac"] = round(budget / totals["conversions"], 2) if totals["conversions"] else None
    totals["roi"] = round((totals["value"] - budget) / budget, 4) if budget else None
    return totals


def eligible_channels(
    econ: dict[str, Any], exclude: list[str] | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Channels budget can be directed to, and the others with the reason they're left out."""
    excluded_by_user = set(exclude or [])
    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    for c in econ["channels"]:
        reason = None
        if c["channel"] in excluded_by_user:
            reason = "Excluded by you"
        elif c["channel"].lower() in NOT_ACTIONABLE:
            reason = "Source not recorded, so budget can't be directed to it"
        elif c["leads"] < MIN_LEADS:
            reason = f"Fewer than {MIN_LEADS} leads: too little data"
        elif c["conversions"] == 0:
            reason = "No conversions in the period"
        elif not c["cpl"] or c["value_per_conversion"] is None:
            reason = "No cost or value data"
        elif c.get("suspicious"):
            reason = "Conversion rate looks like a recording artefact"
        if reason:
            excluded.append({"channel": c["channel"], "reason": reason})
        else:
            eligible.append(c)
    return eligible, excluded


def budget_optimizer(
    engine: Engine,
    dataset: str,
    monthly_budget: float,
    *,
    max_share: float = DEFAULT_MAX_SHARE,
    scale_limit: float = DEFAULT_SCALE_LIMIT,
    exclude: list[str] | None = None,
) -> dict[str, Any]:
    if monthly_budget <= 0:
        raise AnalyticsError("Budget must be positive")
    econ = channel_economics(engine, dataset)
    # Undated data (X Education) has no monthly volumes, so proven scale can't be measured.
    dated = econ["window"] is not None
    months = econ["window"]["months"] if dated else 1
    eligible, excluded = eligible_channels(econ, exclude)
    if not eligible:
        raise AnalyticsError("No channel has enough data to optimise a budget")

    # Value per unit of spend, using the pessimistic conversion rate.
    efficiency = [c["conversion_rate_low"] * c["value_per_conversion"] / c["cpl"] for c in eligible]
    point_efficiency = [
        c["conversion_rate"] * c["value_per_conversion"] / c["cpl"] for c in eligible
    ]
    capacity = [scale_limit * c["spend"] / months if dated else float("inf") for c in eligible]
    alloc, above = allocate(efficiency, capacity, monthly_budget, max_share)

    # Current mix: historical spend shares applied to the same budget.
    hist_total = sum(c["spend"] for c in eligible)
    current = _cents([monthly_budget * c["spend"] / hist_total for c in eligible], monthly_budget)

    channels, current_rows = [], []
    for i, c in enumerate(eligible):
        projection = _project(c, alloc[i])
        current_rows.append(_project(c, current[i]))
        channels.append(
            {
                "channel": c["channel"],
                "budget": alloc[i],
                "share": round(alloc[i] / monthly_budget, 4),
                "current_mix_budget": current[i],
                "historical_monthly_spend": round(c["spend"] / months, 2) if dated else None,
                "above_proven_scale": above[i],
                "value_per_spend": round(point_efficiency[i], 3),
                "value_per_spend_pessimistic": round(efficiency[i], 3),
                "unprofitable": point_efficiency[i] < 1,
                "low_volume": c["low_volume"],
                "inputs": {
                    "cpl": c["cpl"],
                    "conversion_rate": c["conversion_rate"],
                    "conversion_rate_low": c["conversion_rate_low"],
                    "conversion_rate_high": c["conversion_rate_high"],
                    "value_per_conversion": c["value_per_conversion"],
                    "breakeven_cpl": c.get("breakeven_cpl"),
                },
                "projection": projection,
            }
        )
    channels.sort(key=lambda r: r["budget"], reverse=True)

    optimized = _sum_projection([c["projection"] for c in channels], monthly_budget)
    current_mix = _sum_projection(current_rows, monthly_budget)
    # How much could be spent where each unit of spend returns at least a unit of value,
    # within proven scale and the share cap.
    share_cap = monthly_budget * max(max_share, 1.0 / len(eligible))
    profitable_capacity = round(
        min(
            monthly_budget,
            sum(
                min(capacity[i], share_cap)
                for i in range(len(eligible))
                if point_efficiency[i] >= 1
            ),
        ),
        2,
    )
    uplift = None
    if current_mix["value"]:
        uplift = round((optimized["value"] - current_mix["value"]) / abs(current_mix["value"]), 4)

    warnings: list[str] = []
    total_above = float(sum(above))
    if dated and total_above > 0:
        warnings.append(
            f"{total_above:,.0f} of the budget goes beyond {scale_limit:g}x what channels have "
            "historically absorbed. Returns there are less certain; test before committing."
        )
    funded_unprofitable = [c["channel"] for c in channels if c["unprofitable"] and c["budget"] > 0]
    if profitable_capacity == 0:
        warnings.append(
            "No channel pays back at current assumptions: each unit spent returns less than a "
            "unit of customer value. Compare each channel's break-even cost per lead with what "
            "you actually pay; the fix is unit economics, not the budget split."
        )
    elif funded_unprofitable:
        warnings.append(
            f"Only about {profitable_capacity:,.0f} of this budget can go to channels that pay "
            f"back (within proven scale and the share cap). The rest goes to "
            f"{', '.join(funded_unprofitable)}, which return less value than they cost."
        )
    elif optimized["roi"] is not None and optimized["roi"] < 0:
        warnings.append(
            "The recommended mix loses money at these assumptions. Check the cost-per-lead and "
            "value assumptions."
        )
    if not dated:
        warnings.append(
            "This dataset has no dates, so channel scale limits can't be measured; only the "
            f"{max_share:.0%} share cap applies. Large shifts may not convert at historical rates."
        )

    return {
        "dataset": dataset,
        "currency": econ["currency"],
        "monthly_budget": monthly_budget,
        "channels": channels,
        "excluded": excluded,
        "optimized": optimized,
        "current_mix": current_mix,
        "uplift_vs_current_mix": uplift,
        "profitable_capacity": profitable_capacity,
        "warnings": warnings,
        "settings": {"max_share": max_share, "scale_limit": scale_limit},
        "based_on": {
            "window": econ["window"],
            "spend_source": econ["context"]["spend_source"],
            "assumptions_used": econ["assumptions_used"],
        },
        "is_projection": True,
        "method": [
            "Value per unit of spend = conversion rate x value per conversion / cost per lead.",
            "Channels are ranked by the pessimistic (lower 90%) conversion rate.",
            f"Each channel is capped at {scale_limit:g}x its historical monthly spend and "
            f"{max_share:.0%} of the budget; money goes to the best channel first.",
            "Projected leads = budget / cost per lead; conversions = leads x conversion rate "
            "(range from the 90% interval); value = conversions x value per conversion.",
            "'Current mix' spends the same budget in historical spend proportions.",
        ],
        "notes": econ["notes"],
    }


def what_if(
    engine: Engine,
    dataset: str,
    *,
    monthly_budget: float | None = None,
    conversion_lift: float = 0.0,
    churn_reduction: float = 0.0,
    arpa_change: float = 0.0,
    months: int = 12,
) -> dict[str, Any]:
    """Project account count and revenue under a scenario vs the current trajectory.

    Baseline: new paying accounts per month = average of the last 3 months (actual),
    measured churn and ARPA. Scenario: new accounts come from the optimizer's projection at
    `monthly_budget` (if given) x activation rate, adjusted by `conversion_lift`; churn is
    reduced by `churn_reduction` (relative) and ARPA changed by `arpa_change` (relative).
    """
    if not 1 <= months <= 36:
        raise AnalyticsError("months must be between 1 and 36")
    if (
        not -0.9 <= conversion_lift <= 5
        or not 0 <= churn_reduction <= 0.95
        or not -0.9 <= arpa_change <= 5
    ):
        raise AnalyticsError("Scenario changes are out of range")
    info = dataset_info(engine, dataset)
    history = monthly_series(engine, dataset)
    if len(history) < 3:
        raise AnalyticsError("Need at least 3 months of history")
    churn = churn_stats(engine, dataset)
    base_churn = churn["monthly_churn_rate"] or 0.0
    recent = history[-3:]
    base_new = sum(r["new_accounts"] for r in recent) / 3
    arpa = sum(r["revenue"] for r in recent) / max(sum(r["active_accounts"] for r in recent), 1)
    capture = get_assumptions(engine, dataset).get(
        "take_rate" if dataset == "olist" else "gross_margin", 1.0
    )

    scenario_new = base_new
    budget_note = None
    if monthly_budget:
        plan = budget_optimizer(engine, dataset, monthly_budget)
        econ_activation = channel_economics(engine, dataset)["totals"]["activation_rate"] or 1.0
        scenario_new = plan["optimized"]["conversions"] * econ_activation
        conversions = plan["optimized"]["conversions"]
        budget_note = (
            f"{monthly_budget:,.0f}/month allocated by the optimizer: about "
            f"{conversions:.0f} conversions x {econ_activation:.0%} activation."
        )
    scenario_new *= 1 + conversion_lift
    scenario_churn = base_churn * (1 - churn_reduction)
    scenario_arpa = arpa * (1 + arpa_change)

    def run(new: float, churn_rate: float, value: float) -> list[dict[str, Any]]:
        active = float(history[-1]["active_accounts"])
        last = date.fromisoformat(history[-1]["month"])
        rows = []
        for step in range(1, months + 1):
            year, month = divmod(last.year * 12 + last.month - 1 + step, 12)
            active = max(active * (1 - churn_rate) + new, 0.0)
            revenue = active * value
            rows.append(
                {
                    "month": date(year, month + 1, 1).isoformat(),
                    "active_accounts": round(active, 1),
                    "revenue": round(revenue, 2),
                    "captured_revenue": round(revenue * capture, 2),
                }
            )
        return rows

    baseline = run(base_new, base_churn, arpa)
    scenario = run(scenario_new, scenario_churn, scenario_arpa)
    total = lambda rows, k: round(sum(r[k] for r in rows), 2)  # noqa: E731
    return {
        "dataset": dataset,
        "currency": info["currency"],
        "months": months,
        "inputs": {
            "baseline": {
                "new_accounts_per_month": round(base_new, 1),
                "monthly_churn_rate": round(base_churn, 4),
                "arpa": round(arpa, 2),
                "starting_active_accounts": history[-1]["active_accounts"],
                "source": "actual (last 3 months; churn over all confirmed months)",
            },
            "scenario": {
                "new_accounts_per_month": round(scenario_new, 1),
                "monthly_churn_rate": round(scenario_churn, 4),
                "arpa": round(scenario_arpa, 2),
                "monthly_budget": monthly_budget,
                "conversion_lift": conversion_lift,
                "churn_reduction": churn_reduction,
                "arpa_change": arpa_change,
                "budget_note": budget_note,
            },
            "capture_rate": capture,
        },
        "baseline": baseline,
        "scenario": scenario,
        "summary": {
            "baseline_revenue": total(baseline, "revenue"),
            "scenario_revenue": total(scenario, "revenue"),
            "revenue_difference": round(total(scenario, "revenue") - total(baseline, "revenue"), 2),
            "baseline_captured": total(baseline, "captured_revenue"),
            "scenario_captured": total(scenario, "captured_revenue"),
            "baseline_end_accounts": baseline[-1]["active_accounts"],
            "scenario_end_accounts": scenario[-1]["active_accounts"],
        },
        "is_projection": True,
        "method": [
            "active(t) = active(t-1) x (1 - churn) + new accounts; revenue = active x ARPA.",
            "Baseline continues the last 3 months' new-account rate with measured churn and ARPA.",
            "Changes are applied as you set them; they are not predictions of what an action "
            "will achieve.",
        ],
    }


# --- Action centre ---------------------------------------------------------------

LEAD_ACTIONS = {
    "A": ("call", "Call within 24 hours"),
    "B": ("call", "Call this week"),
    "C": ("nurture", "Add to nurture email sequence"),
    "D": ("deprioritise", "Low priority: automated nurture only"),
}


def _lead_actions(engine: Engine, dataset: str, limit: int) -> dict[str, Any]:
    info = dataset_info(engine, dataset)
    a = get_assumptions(engine, dataset)
    value = a.get("revenue_per_enrolment", 0.0) * a.get("gross_margin", 1.0)
    stmt = (
        select(EntityScore.__table__)
        .where(EntityScore.module == "leads", EntityScore.dataset == dataset)
        .order_by(EntityScore.probability.desc())
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()
    items = []
    for r in rows:
        kind, text = LEAD_ACTIONS[r["grade"]]
        positive = [x for x in r["reasons"] if x["impact"] > 0][:2]
        items.append(
            {
                "entity_id": r["entity_id"],
                "label": r["label"],
                "action_type": kind,
                "action": text,
                "probability": r["probability"],
                "score": r["score"],
                "grade": r["grade"],
                "why": [f"{x['label']}: {x['value']} (+{x['impact']:.1f} pts)" for x in positive],
                "attributes": r["attributes"] or {},
                "expected_value": round(r["probability"] * value, 2),
            }
        )
    callable_ = [i for i in items if i["action_type"] == "call"]
    return {
        "module": "leads",
        "dataset": dataset,
        "currency": info["currency"],
        "items": items[:limit],
        "total_open": len(items),
        "summary": {
            "call_now": len(callable_),
            "expected_enrolments_from_calls": round(sum(i["probability"] for i in callable_), 1),
            "expected_value_from_calls": round(sum(i["expected_value"] for i in callable_), 2),
        },
        "value_basis": "probability x revenue per enrolment x gross margin (assumptions)",
        "notes": [
            "X Education has no dates, so some 'open' leads may be old. Scores are out-of-fold: "
            "no lead was scored by a model that saw its own outcome."
        ],
    }


def _churn_actions(engine: Engine, dataset: str, limit: int) -> dict[str, Any]:
    info = dataset_info(engine, dataset)
    a = get_assumptions(engine, dataset)
    save_rate, offer_cost = a["save_rate"], a["offer_cost"]
    months, margin = a["retained_months"], a["gross_margin"]
    stmt = select(EntityScore.__table__).where(
        EntityScore.module == "churn", EntityScore.dataset == dataset
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()
    items = []
    for r in rows:
        monthly = float(r["monthly_value"] or 0)
        p = float(r["probability"])
        attrs = r["attributes"] or {}
        # Expected profit of contacting: chance they'd leave x chance the offer works x
        # margin earned over the retained months, minus the offer cost.
        net = p * save_rate * monthly * months * margin - offer_cost
        items.append(
            {
                "entity_id": r["entity_id"],
                "label": r["label"],
                # Contact only when the expected value of the offer beats its cost.
                "action_type": "save" if net > 0 else "monitor",
                "action": attrs.get("action", "Proactive check-in call"),
                "risk_after_action": attrs.get("risk_after"),
                "probability": p,
                "risk_band": r["grade"],
                "why": [
                    f"{x['label']}: {x['value']} (+{x['impact']:.1f} pts)"
                    for x in r["reasons"]
                    if x["impact"] > 0
                ][:3],
                "attributes": attrs,
                "monthly_value": monthly,
                "revenue_at_risk": round(p * monthly, 2),
                "expected_net_value": round(net, 2),
            }
        )
    items.sort(key=lambda i: i["expected_net_value"], reverse=True)
    worth = [i for i in items if i["expected_net_value"] > 0]
    by_action: dict[str, dict[str, float]] = {}
    for i in worth:
        entry = by_action.setdefault(i["action"], {"customers": 0, "revenue_at_risk": 0.0})
        entry["customers"] += 1
        entry["revenue_at_risk"] += i["revenue_at_risk"]
    return {
        "module": "churn",
        "dataset": dataset,
        "currency": info["currency"],
        "items": items[:limit],
        "total_customers": len(items),
        "summary": {
            "high_risk": sum(1 for i in items if i["risk_band"] == "H"),
            "medium_risk": sum(1 for i in items if i["risk_band"] == "M"),
            "monthly_revenue_at_risk": round(sum(i["revenue_at_risk"] for i in items), 2),
            "worth_contacting": len(worth),
            "expected_net_value_of_campaign": round(sum(i["expected_net_value"] for i in worth), 2),
            "by_action": [
                {
                    "action": k,
                    "customers": int(v["customers"]),
                    "revenue_at_risk": round(v["revenue_at_risk"], 2),
                }
                for k, v in sorted(by_action.items(), key=lambda kv: -kv[1]["revenue_at_risk"])
            ],
        },
        "value_basis": (
            "churn probability x save rate x monthly charges x retained months x gross margin "
            "- offer cost (save rate, offer cost, months and margin are assumptions)"
        ),
        "assumptions_used": {
            "save_rate": save_rate,
            "offer_cost": offer_cost,
            "retained_months": months,
            "gross_margin": margin,
        },
        "notes": [
            "Recommended actions come from the churn model: the change (e.g. annual contract) "
            "associated with the largest drop in predicted risk for that customer. This is an "
            "association in historical data, not a proven effect; test offers on a sample first."
        ],
    }


def action_centre(engine: Engine, module: str | None = None, limit: int = 50) -> dict[str, Any]:
    """Ranked actions per module, using whichever scored datasets are loaded."""
    sections: dict[str, Any] = {}
    with engine.connect() as conn:
        loaded = {
            (m, d)
            for m, d in conn.execute(
                select(EntityScore.module, EntityScore.dataset).distinct()
            ).all()
        }
    for m, d in sorted(loaded):
        if module and m != module:
            continue
        if m == "leads":
            sections["leads"] = _lead_actions(engine, d, limit)
        elif m == "churn":
            sections["churn"] = _churn_actions(engine, d, limit)
    return {"sections": sections, "available": sorted(m for m, _ in loaded)}
