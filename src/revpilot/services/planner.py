"""Growth Goal Planner: "I have budget B and want N new customers by date D. Can I, and how?"

Deterministic and instant (no AI call). Everything is derived from one dataset's channel
economics (actual leads and conversions + labelled cost and value assumptions), the user's
inputs and an FX assumption when planning in another currency.

Model
* Timeline: a lead converts after the sales cycle (average days from lead to customer in the
  data, or the user's value). Leads created in the last `lag` weeks before the deadline become
  customers after it, so the plan generates leads only in the first `weeks - lag` weeks.
* Channels: the same eligibility rules as the budget optimizer. Channels are ranked by
  customers per unit of spend (or customer value per spend) using the pessimistic end of
  their conversion-rate interval, capped at `scale_limit` x the lead volume they delivered
  historically ("proven scale") and at `max_share` of the budget.
* The user's conversion rate and revenue per customer, when given, rescale every channel so
  the recommended mix converts at exactly that rate and earns that revenue on average;
  channels keep their relative performance.
* Scenarios: conservative = conversion rate x (1 - spread) and cost per lead x (1 + spread);
  optimistic the reverse. The spread is an editable assumption, not a statistical interval.
* Budget needed: the smallest budget whose allocation reaches the target (bisection).
"""

import math
from datetime import date, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy.engine import Engine

from revpilot.services.analytics import AnalyticsError, channel_economics, dataset_info
from revpilot.services.currency import FX, CurrencyError
from revpilot.services.decisions import (
    DEFAULT_MAX_SHARE,
    DEFAULT_SCALE_LIMIT,
    allocate,
    eligible_channels,
)

WEEKS_PER_MONTH = 52 / 12
MIN_WEEKS, MAX_WEEKS = 2, 104
MAX_CONVERSION = 0.99
PLANNER_DATASETS = ("olist", "xeducation", "demo")
PRIMARY_SHARE = 0.2

Objective = Literal["customers", "value"]


class GoalRequest(BaseModel):
    dataset: str = Field(description="Dataset whose channel performance is the benchmark")
    budget: float = Field(
        gt=0, le=1e11, description="Total marketing budget for the whole period (planning currency)"
    )
    target_customers: int = Field(ge=1, le=10_000_000, description="New customers wanted")
    horizon_weeks: int | None = Field(default=None, ge=MIN_WEEKS, le=MAX_WEEKS)
    deadline: date | None = Field(default=None, description="Alternative to horizon_weeks")
    start_date: date | None = Field(default=None, description="Defaults to today")
    currency: str | None = Field(default=None, description="Planning currency; dataset's if empty")
    fx_rate: float | None = Field(
        default=None, gt=0, lt=1e6, description="Planning-currency units per 1 dataset unit"
    )
    conversion_rate: float | None = Field(
        default=None, gt=0, le=MAX_CONVERSION, description="Your lead-to-customer rate (0.05 = 5%)"
    )
    revenue_per_customer: float | None = Field(
        default=None, gt=0, le=1e10, description="Average revenue per customer (planning currency)"
    )
    sales_cycle_days: float | None = Field(default=None, ge=0, le=365)
    scenario_spread: float = Field(default=0.2, ge=0, le=0.5)
    max_share: float = Field(default=DEFAULT_MAX_SHARE, gt=0, le=1)
    scale_limit: float = Field(default=DEFAULT_SCALE_LIMIT, gt=0, le=20)
    objective: Objective = "customers"
    exclude: list[str] = Field(default_factory=list, max_length=50)
    cpl_overrides: dict[str, float] = Field(
        default_factory=dict, description="Cost per lead by channel, in the planning currency"
    )

    @field_validator("dataset")
    @classmethod
    def known_dataset(cls, value: str) -> str:
        if value not in PLANNER_DATASETS:
            raise ValueError(f"dataset must be one of {', '.join(PLANNER_DATASETS)}")
        return value

    @field_validator("currency")
    @classmethod
    def upper(cls, value: str | None) -> str | None:
        return value.strip().upper() or None if value else None

    @field_validator("cpl_overrides")
    @classmethod
    def positive_cpl(cls, value: dict[str, float]) -> dict[str, float]:
        if len(value) > 50:
            raise ValueError("At most 50 cost-per-lead overrides")
        for channel, cpl in value.items():
            if not 0 < cpl <= 1e8:
                raise ValueError(f"Cost per lead for '{channel}' must be positive")
        return value

    @model_validator(mode="after")
    def horizon(self) -> "GoalRequest":
        if self.horizon_weeks is None and self.deadline is None:
            raise ValueError("Give either horizon_weeks or deadline")
        if self.horizon_weeks is None and self.deadline is not None:
            days = (self.deadline - self.start).days
            weeks = math.ceil(days / 7)
            if not MIN_WEEKS <= weeks <= MAX_WEEKS:
                raise ValueError(
                    f"The deadline must be {MIN_WEEKS}-{MAX_WEEKS} weeks after the start date"
                )
            self.horizon_weeks = weeks
        return self

    @property
    def start(self) -> date:
        return self.start_date or date.today()

    @property
    def weeks(self) -> int:
        assert self.horizon_weeks is not None  # set by the validator
        return self.horizon_weeks


# --- Small helpers ------------------------------------------------------------------


def _r(value: float | None, digits: int = 2) -> float | None:
    return None if value is None or math.isinf(value) else round(value, digits)


def _div(a: float, b: float) -> float | None:
    return a / b if b else None


def _fmt(amount: float | None, currency: str) -> str:
    return "n/a" if amount is None else f"{currency} {amount:,.0f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


class _Channels:
    """Planning inputs per eligible channel, in the planning currency."""

    def __init__(self, rows: list[dict[str, Any]], max_share: float, objective: Objective):
        self.rows = rows
        self.max_share = max_share
        self.objective = objective

    def efficiency(self) -> list[float]:
        return [
            r["cr_low"] / r["cpl"] * (r["value"] if self.objective == "value" else 1.0)
            for r in self.rows
        ]

    def allocate(self, budget: float, cpl_mult: float = 1.0) -> tuple[list[float], list[float]]:
        capacity = [r["cap_leads"] * r["cpl"] * cpl_mult for r in self.rows]
        return allocate(self.efficiency(), capacity, budget, self.max_share)

    def outcome(
        self, spend: list[float], cr_mult: float = 1.0, cpl_mult: float = 1.0
    ) -> dict[str, Any]:
        per = []
        for r, s in zip(self.rows, spend, strict=True):
            leads = s / (r["cpl"] * cpl_mult)
            cr = min(r["cr"] * cr_mult, MAX_CONVERSION)
            customers = leads * cr
            per.append({"leads": leads, "customers": customers, "value": customers * r["value"]})
        leads = sum(p["leads"] for p in per)
        customers = sum(p["customers"] for p in per)
        return {
            "per_channel": per,
            "leads": leads,
            "customers": customers,
            "value": sum(p["value"] for p in per),
        }

    def customers_at(self, budget: float, cr_mult: float = 1.0, cpl_mult: float = 1.0) -> float:
        spend, _ = self.allocate(budget, cpl_mult)
        return float(self.outcome(spend, cr_mult, cpl_mult)["customers"])

    def budget_needed(
        self, target: float, cr_mult: float = 1.0, cpl_mult: float = 1.0
    ) -> float | None:
        """Smallest budget whose allocation reaches `target` customers."""
        hi = 1.0
        while self.customers_at(hi, cr_mult, cpl_mult) < target:
            hi *= 2
            if hi > 1e13:
                return None
        lo = hi / 2 if hi > 1 else 0.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if self.customers_at(mid, cr_mult, cpl_mult) >= target:
                hi = mid
            else:
                lo = mid
            if hi - lo < max(0.5, hi * 1e-6):
                break
        return hi


# --- Planner --------------------------------------------------------------------------


def plan_goal(engine: Engine, req: GoalRequest) -> dict[str, Any]:
    info = dataset_info(engine, req.dataset)
    econ = channel_economics(engine, req.dataset)
    try:
        fx = FX.build(econ["currency"], req.currency, req.fx_rate)
    except CurrencyError as exc:
        raise AnalyticsError(str(exc)) from exc
    cur = fx.target
    weeks, start = req.weeks, req.start
    deadline = req.deadline or start + timedelta(weeks=weeks)
    dated = econ["window"] is not None
    hist_months = econ["window"]["months"] if dated else None
    labels = econ["labels"]
    conv_word = labels.get("conversion", "customer")

    eligible, excluded = eligible_channels(econ, req.exclude)
    if not eligible:
        raise AnalyticsError("No channel in this dataset has enough data to plan with")
    unknown_overrides = sorted(set(req.cpl_overrides) - {c["channel"] for c in eligible})
    if unknown_overrides:
        raise AnalyticsError(
            f"Cost-per-lead overrides for channels not in the plan: {', '.join(unknown_overrides)}"
        )

    # Timeline: leads must be created a sales cycle before the deadline.
    if req.sales_cycle_days is not None:
        cycle, cycle_source = float(req.sales_cycle_days), "input"
    else:
        timed = [
            (c["avg_days_to_convert"], c["conversions"])
            for c in eligible
            if c["avg_days_to_convert"] is not None
        ]
        if timed:
            cycle = sum(d * n for d, n in timed) / sum(n for _, n in timed)
            cycle_source = "actual"
        else:
            cycle, cycle_source = 0.0, "assumption"
    lag = round(cycle / 7)
    lead_weeks = weeks - lag
    blocked_by_cycle = lead_weeks < 1
    lead_weeks_eff = max(lead_weeks, 1)
    lead_months = lead_weeks_eff / WEEKS_PER_MONTH

    rows = []
    for c in eligible:
        override = req.cpl_overrides.get(c["channel"])
        hist_per_month = c["leads"] / hist_months if hist_months else None
        rows.append(
            {
                "channel": c["channel"],
                "cr": c["conversion_rate"],
                "cr_low": c["conversion_rate_low"],
                "cr_high": c["conversion_rate_high"],
                "cpl": float(override if override is not None else fx.to_plan(c["cpl"]) or 0.0),
                "cpl_source": "input"
                if override is not None
                else ("assumption" if c["spend_source"] == "assumption" else "recorded"),
                "value": float(fx.to_plan(c["value_per_conversion"]) or 0.0),
                "hist_leads_per_week": hist_per_month / WEEKS_PER_MONTH if hist_per_month else None,
                "cap_leads": req.scale_limit * hist_per_month * lead_months
                if hist_per_month
                else math.inf,
                "low_volume": c["low_volume"],
                "leads_in_data": c["leads"],
            }
        )
    model = _Channels(rows, req.max_share, req.objective)
    spend, above = model.allocate(req.budget)

    # Rescale to the user's conversion rate and revenue per customer, if given.
    native = model.outcome(spend)
    native_cr = native["customers"] / native["leads"]
    native_value = native["value"] / native["customers"] if native["customers"] else 0.0
    k_cr = req.conversion_rate / native_cr if req.conversion_rate else 1.0
    k_val = (
        req.revenue_per_customer / native_value
        if req.revenue_per_customer and native_value
        else 1.0
    )
    for r in rows:
        r["cr"] = min(r["cr"] * k_cr, MAX_CONVERSION)
        r["value"] *= k_val

    spread = req.scenario_spread
    scenario_defs = [
        ("conservative", "Conservative", 1 - spread, 1 + spread),
        ("realistic", "Realistic", 1.0, 1.0),
        ("optimistic", "Optimistic", 1 + spread, 1 - spread),
    ]
    target = req.target_customers
    scenarios = []
    for key, label, m_cr, m_cpl in scenario_defs:
        out = model.outcome(spend, m_cr, m_cpl)
        customers = 0.0 if blocked_by_cycle else out["customers"]
        value = 0.0 if blocked_by_cycle else out["value"]
        needed = None if blocked_by_cycle else model.budget_needed(target, m_cr, m_cpl)
        scenarios.append(
            {
                "scenario": key,
                "label": label,
                "conversion_multiplier": round(m_cr, 4),
                "cpl_multiplier": round(m_cpl, 4),
                "conversion_rate": _r(out["customers"] / out["leads"], 4),
                "cpl": _r(req.budget / out["leads"]),
                "leads": round(out["leads"], 1),
                "customers": round(customers, 1),
                "attainment": round(customers / target, 4),
                "meets_target": customers >= target - 1e-6,
                "cac": _r(_div(req.budget, customers)),
                "revenue": round(value, 2),
                "roas": _r(_div(value, req.budget), 3),
                "budget_needed": _r(needed),
            }
        )
    by_name = {s["scenario"]: s for s in scenarios}
    realistic, conservative = by_name["realistic"], by_name["conservative"]
    real_out = model.outcome(spend)

    # Goal math on the recommended mix.
    blend_cr = real_out["customers"] / real_out["leads"]
    required_leads = target / blend_cr
    hist_week = sum(r["hist_leads_per_week"] or 0 for r in rows) if dated else None
    proven_weekly_leads = (
        sum(req.scale_limit * (r["hist_leads_per_week"] or 0) for r in rows) if dated else None
    )
    proven_weekly_customers = (
        sum(req.scale_limit * (r["hist_leads_per_week"] or 0) * r["cr"] for r in rows)
        if dated
        else None
    )
    proven_customers = (
        proven_weekly_customers * lead_weeks_eff
        if proven_weekly_customers is not None and not blocked_by_cycle
        else None
    )
    avg_value = real_out["value"] / real_out["customers"] if real_out["customers"] else None
    goal = {
        "target_customers": target,
        "weeks": weeks,
        "conversion_rate": round(blend_cr, 4),
        "conversion_rate_source": "input" if req.conversion_rate else "projection",
        "dataset_conversion_rate": econ["totals"]["conversion_rate"],
        "required_leads": round(required_leads, 1),
        "required_leads_per_week": round(required_leads / lead_weeks_eff, 1),
        "required_customers_per_week": round(target / weeks, 2),
        "required_customers_per_month": round(target / weeks * WEEKS_PER_MONTH, 1),
        "max_affordable_cpl": round(req.budget / required_leads, 2),
        "planned_cpl": round(req.budget / real_out["leads"], 2),
        "max_affordable_cac": round(req.budget / target, 2),
        "planned_cac": realistic["cac"],
        "affordable_leads": round(real_out["leads"], 1),
        "required_conversion_rate": round(min(target / real_out["leads"], 1.0), 4),
        "historical_leads_per_week": _r(hist_week, 1),
        "lead_volume_multiple": _r(_div(required_leads / lead_weeks_eff, hist_week or 0), 2),
        "proven_scale_leads_per_week": _r(proven_weekly_leads, 1),
        "proven_scale_customers": _r(proven_customers, 1),
        "revenue_per_customer": _r(avg_value),
        "revenue_per_customer_source": "input" if req.revenue_per_customer else "estimate",
        "weekly_budget": round(req.budget / lead_weeks_eff, 2),
        "monthly_budget_equivalent": round(req.budget / lead_months, 2),
    }

    within_scale = proven_customers is None or target <= proven_customers + 1e-6
    above_total = float(sum(above)) if dated else 0.0

    # Verdict.
    reasons: list[str] = []
    if blocked_by_cycle:
        status = "not_feasible"
        headline = (
            f"Not feasible: {conv_word}s take about {cycle:.0f} days, longer than the "
            f"{weeks}-week deadline, so no lead created now converts in time."
        )
    elif not realistic["meets_target"]:
        status = "not_feasible"
        headline = (
            f"Not feasible as set: the realistic case reaches {realistic['customers']:,.0f} of "
            f"{target:,} customers ({realistic['attainment']:.0%})."
        )
    elif conservative["meets_target"] and within_scale:
        status = "feasible"
        headline = (
            f"Feasible: the plan reaches {target:,} customers even in the conservative case "
            f"({conservative['customers']:,.0f})."
        )
    else:
        status = "stretch"
        headline = (
            f"Achievable but at risk: the realistic case reaches {realistic['customers']:,.0f} "
            f"customers, the conservative case {conservative['customers']:,.0f}."
        )
    if not blocked_by_cycle:
        reasons.append(
            f"Your budget buys about {real_out['leads']:,.0f} leads at a blended "
            f"{_fmt(goal['planned_cpl'], cur)} per lead; the target needs {required_leads:,.0f} "
            f"leads at {_pct(blend_cr)} conversion."
        )
        if not within_scale and proven_customers is not None:
            reasons.append(
                f"These channels have historically supported about {proven_customers:,.0f} "
                f"customers in {lead_weeks_eff} weeks at {req.scale_limit:g}x their past volume; "
                "the target needs more, so part of the plan relies on unproven scale."
            )
        if realistic["budget_needed"] is not None:
            gap = req.budget - realistic["budget_needed"]
            reasons.append(
                f"The realistic case needs {_fmt(realistic['budget_needed'], cur)}"
                + (
                    f", {_fmt(gap, cur)} less than your budget."
                    if gap >= 0
                    else f", {_fmt(-gap, cur)} more than your budget."
                )
            )

    # Channel recommendations.
    channels = []
    for i, (r, c_out) in enumerate(zip(rows, real_out["per_channel"], strict=True)):
        share = spend[i] / req.budget
        customers = c_out["customers"]
        cac = _div(spend[i], customers)
        cust_cost = r["cpl"] / r["cr"]
        unprofitable = r["value"] < cust_cost
        if spend[i] <= 0:
            role = "hold"
        elif r["low_volume"]:
            role = "test"
        elif share >= PRIMARY_SHARE:
            role = "primary"
        else:
            role = "supporting"
        why = (
            f"{_pct(r['cr'])} conversion at {_fmt(r['cpl'], cur)} per lead = "
            f"{_fmt(cust_cost, cur)} per customer"
        )
        if role == "hold":
            why += "; better channels have room for the budget"
        if unprofitable:
            why += f"; costs more than a customer is worth ({_fmt(r['value'], cur)})"
        if r["low_volume"]:
            why += f"; only {r['leads_in_data']} leads in the data, so start small"
        if dated and above[i] > 0:
            why += f"; {_fmt(above[i], cur)} of it is beyond proven scale"
        channels.append(
            {
                "channel": r["channel"],
                "role": role,
                "budget": spend[i],
                "share": round(share, 4),
                "weekly_budget": round(spend[i] / lead_weeks_eff, 2),
                "leads": round(c_out["leads"], 1),
                "customers": round(customers, 1),
                "cac": _r(cac),
                "cpl": round(r["cpl"], 2),
                "cpl_source": r["cpl_source"],
                "conversion_rate": round(r["cr"], 4),
                "value_per_customer": round(r["value"], 2),
                "value_per_spend": round(r["cr"] * r["value"] / r["cpl"], 3),
                "above_proven_scale": round(above[i], 2) if dated else 0.0,
                "historical_leads_per_week": _r(r["hist_leads_per_week"], 1),
                "low_volume": r["low_volume"],
                "unprofitable": unprofitable,
                "why": why,
            }
        )
    channels.sort(key=lambda c: c["budget"], reverse=True)

    weekly = _weekly(
        start, weeks, lag, lead_weeks_eff, blocked_by_cycle, req.budget, real_out, required_leads
    )
    levers = _levers(
        req, cur, status, scenarios, goal, lag, proven_weekly_customers, blocked_by_cycle, cycle
    )
    roadmap = _roadmap(cur, weeks, lag, lead_weeks_eff, weekly, channels, goal, labels)
    risks = _risks(
        req,
        info,
        econ,
        fx,
        goal,
        channels,
        cycle,
        cycle_source,
        lag,
        weeks,
        within_scale,
        above_total,
        k_cr,
        dated,
    )
    assumptions = _assumptions(req, econ, fx, cycle, cycle_source, k_cr, goal, channels)

    return {
        "dataset": req.dataset,
        "dataset_title": info["title"],
        "dataset_kind": info["kind"],
        "labels": labels,
        "currency": cur,
        "fx": fx.describe(),
        "objective": req.objective,
        "budget": req.budget,
        "timeline": {
            "start": start.isoformat(),
            "deadline": deadline.isoformat(),
            "weeks": weeks,
            "sales_cycle_days": round(cycle, 1),
            "sales_cycle_source": cycle_source,
            "lag_weeks": lag,
            "lead_generation_weeks": max(lead_weeks, 0),
            "last_lead_week_start": (start + timedelta(weeks=lead_weeks_eff - 1)).isoformat(),
        },
        "verdict": {
            "status": status,
            "headline": headline,
            "reasons": reasons,
            "attainment": realistic["attainment"],
        },
        "goal_math": goal,
        "scenarios": scenarios,
        "channels": channels,
        "excluded": excluded,
        "levers": levers,
        "weekly": weekly,
        "roadmap": roadmap,
        "risks": risks,
        "assumptions": assumptions,
        "notes": econ["notes"],
        "is_projection": True,
        "method": [
            f"Leads convert after the sales cycle ({cycle:.0f} days), so leads are generated in "
            f"weeks 1-{lead_weeks_eff} and the last {lag} week(s) only close earlier leads.",
            "Channels are ranked by "
            + (
                "customers per unit of spend"
                if req.objective == "customers"
                else "customer value per unit of spend"
            )
            + " at the pessimistic end of their 90% conversion interval, capped at "
            f"{req.scale_limit:g}x their historical lead volume and {req.max_share:.0%} of the "
            "budget. Money goes to the best channel first.",
            "Leads = spend / cost per lead; customers = leads x conversion rate; revenue = "
            "customers x revenue per customer.",
            f"Scenarios move conversion rate and cost per lead by ±{spread:.0%} together "
            "(an assumption you can change), not by a statistical interval.",
            "Budget needed = the smallest budget whose recommended split reaches the target.",
        ]
        + (
            [f"Amounts are converted from {fx.source} at {fx.describe()['label']} (assumption)."]
            if fx.converts
            else []
        ),
    }


def _weekly(
    start: date,
    weeks: int,
    lag: int,
    lead_weeks: int,
    blocked: bool,
    budget: float,
    real_out: dict[str, Any],
    required_leads: float,
) -> list[dict[str, Any]]:
    blend = real_out["customers"] / real_out["leads"]
    proj_leads = real_out["leads"] / lead_weeks
    need_leads = required_leads / lead_weeks
    rows = []
    cum = {"leads": 0.0, "need_leads": 0.0, "customers": 0.0, "need_customers": 0.0, "spend": 0.0}
    for w in range(1, weeks + 1):
        generating = w <= lead_weeks
        source_week = w - lag
        closing = not blocked and 1 <= source_week <= lead_weeks
        spend = budget / lead_weeks if generating else 0.0
        target_leads = need_leads if generating else 0.0
        projected_leads = proj_leads if generating else 0.0
        target_customers = need_leads * blend if closing else 0.0
        projected_customers = proj_leads * blend if closing else 0.0
        cum["spend"] += spend
        cum["need_leads"] += target_leads
        cum["leads"] += projected_leads
        cum["need_customers"] += target_customers
        cum["customers"] += projected_customers
        row: dict[str, Any] = {
            "week": w,
            "week_start": (start + timedelta(weeks=w - 1)).isoformat(),
            "phase": "Generate leads" if generating else "Close earlier leads",
            "spend": round(spend, 2),
            "target_leads": round(target_leads, 1),
            "projected_leads": round(projected_leads, 1),
            "target_customers": round(target_customers, 2),
            "projected_customers": round(projected_customers, 2),
        }
        row.update(
            {
                "cumulative_spend": round(cum["spend"], 2),
                "cumulative_target_leads": round(cum["need_leads"], 1),
                "cumulative_projected_leads": round(cum["leads"], 1),
                "cumulative_target_customers": round(cum["need_customers"], 1),
                "cumulative_projected_customers": round(cum["customers"], 1),
            }
        )
        rows.append(row)
    return rows


def _levers(
    req: GoalRequest,
    cur: str,
    status: str,
    scenarios: list[dict[str, Any]],
    goal: dict[str, Any],
    lag: int,
    proven_weekly_customers: float | None,
    blocked: bool,
    cycle: float,
) -> list[dict[str, Any]]:
    """Ways to close the gap (or the slack when the goal is comfortable)."""
    by = {s["scenario"]: s for s in scenarios}
    real, cons = by["realistic"], by["conservative"]
    target = req.target_customers
    out: list[dict[str, Any]] = []
    if blocked:
        out.append(
            {
                "lever": "deadline",
                "text": f"Move the deadline to at least {lag + 2} weeks so leads have time to "
                f"convert (sales cycle about {cycle:.0f} days), or shorten the sales cycle.",
                "value": lag + 2,
            }
        )
        return out
    if real["budget_needed"] is not None and real["budget_needed"] > req.budget:
        out.append(
            {
                "lever": "budget",
                "text": f"Raise the budget to about {_fmt(real['budget_needed'], cur)} "
                f"(realistic) or {_fmt(cons['budget_needed'], cur)} (conservative).",
                "value": real["budget_needed"],
            }
        )
    if not real["meets_target"]:
        out.append(
            {
                "lever": "target",
                "text": f"Or keep the budget and aim for about {real['customers']:,.0f} customers "
                f"({cons['customers']:,.0f} to {by['optimistic']['customers']:,.0f}).",
                "value": real["customers"],
            }
        )
        out.append(
            {
                "lever": "conversion",
                "text": f"Or lift conversion from {_pct(goal['conversion_rate'])} to "
                f"{_pct(goal['required_conversion_rate'])} through better qualification and "
                "follow-up, with the same leads.",
                "value": goal["required_conversion_rate"],
            }
        )
        out.append(
            {
                "lever": "cost_per_lead",
                "text": f"Or bring the blended cost per lead from {_fmt(goal['planned_cpl'], cur)} "
                f"down to {_fmt(goal['max_affordable_cpl'], cur)}.",
                "value": goal["max_affordable_cpl"],
            }
        )
    if (
        proven_weekly_customers
        and goal["proven_scale_customers"] is not None
        and target > goal["proven_scale_customers"]
    ):
        weeks_needed = math.ceil(target / proven_weekly_customers) + lag
        out.append(
            {
                "lever": "deadline",
                "text": f"At the volume these channels have proven ({req.scale_limit:g}x history), "
                f"{target:,} customers take about {weeks_needed} weeks instead of {req.weeks}. "
                "Add new channels to go faster.",
                "value": weeks_needed,
            }
        )
    if status != "not_feasible" and real["budget_needed"] is not None:
        reserve = req.budget - real["budget_needed"]
        if reserve > 0.05 * req.budget:
            out.append(
                {
                    "lever": "reserve",
                    "text": f"The realistic case needs {_fmt(real['budget_needed'], cur)}. Hold "
                    f"back about {_fmt(reserve, cur)} and release it only if weekly results track "
                    "the conservative case.",
                    "value": reserve,
                }
            )
    return out


def _milestone(weekly: list[dict[str, Any]], day: int) -> dict[str, Any] | None:
    """The last full week ending on or before `day` (the deadline week at the end)."""
    week = len(weekly) if day >= len(weekly) * 7 else max(day // 7, 1)
    return weekly[week - 1] if weekly else None


def _roadmap(
    cur: str,
    weeks: int,
    lag: int,
    lead_weeks: int,
    weekly: list[dict[str, Any]],
    channels: list[dict[str, Any]],
    goal: dict[str, Any],
    labels: dict[str, str],
) -> list[dict[str, Any]]:
    """A 30/60/90-day execution roadmap built from the plan's numbers (no AI)."""
    horizon_days = weeks * 7
    funded = [c for c in channels if c["budget"] > 0]
    primary = [c for c in funded if c["role"] == "primary"] or funded[:2]
    tests = [c for c in funded if c["role"] == "test"]
    support = [c for c in funded if c["role"] == "supporting"]
    best_room = next((c for c in primary if c["above_proven_scale"] == 0), None)
    names = lambda cs: ", ".join(c["channel"] for c in cs) or "none"  # noqa: E731
    max_cpl = _fmt(goal["max_affordable_cpl"], cur)
    conv = labels.get("conversion", "customer")

    # A deadline up to a week past day 90 (e.g. 13 weeks = 91 days) belongs to the last phase.
    last_end = horizon_days if 90 < horizon_days <= 97 else 90
    windows = [(1, 30), (31, 60), (61, last_end)]
    phases = []
    for start_day, end_day in windows:
        name = f"Days {start_day}-{end_day}"
        if start_day > horizon_days:
            phases.append(
                {
                    "phase": name,
                    "status": "after_deadline",
                    "goal": "After the deadline: review results and plan the next cycle",
                    "actions": [
                        "Compare actual customers, cost per lead and conversion with this plan.",
                        "Keep nurturing leads that have not converted yet.",
                    ],
                    "milestones": [],
                }
            )
            continue
        end = min(end_day, horizon_days)
        m = _milestone(weekly, end)
        assert m is not None
        generating_until = lead_weeks * 7
        actions: list[str] = []
        if start_day == 1:
            goal_text = "Launch the channels and measure cost per lead from week 1"
            actions.append(
                "Set up source tracking so every lead and customer is tagged with its channel; "
                "review leads, cost per lead and conversions weekly."
            )
            actions.append(
                f"Launch {names(primary)} first: together "
                f"{_fmt(sum(c['weekly_budget'] for c in primary), cur)} per week."
            )
            if support:
                actions.append(
                    f"Run {names(support)} as supporting channels at their planned weekly budgets."
                )
            if tests:
                actions.append(
                    f"Test {names(tests)} with small budgets; they have little history in the data."
                )
            if lag:
                actions.append(
                    f"Agree a follow-up routine with sales: a lead takes about {lag} week(s) to "
                    f"become a {conv}, so the first customers arrive around week {lag + 1}."
                )
            else:
                actions.append(
                    "Agree a follow-up routine with sales and measure how long leads take to "
                    f"become a {conv}; the plan assumes it happens within the same week."
                )
        elif start_day == 31:
            goal_text = "Optimise: move budget to the channels that beat the plan"
            actions.append(
                f"Compare each channel's actual cost per lead with the plan. Above {max_cpl} per "
                "lead (blended), the goal can't be reached on this budget: cut the worst channel."
            )
            if best_room:
                actions.append(
                    f"Shift freed budget to {best_room['channel']}, which still has room within "
                    "its proven volume."
                )
            actions.append(
                "Check conversion by channel against plan; fix follow-up speed for channels that "
                "produce leads but not customers."
            )
        else:
            goal_text = "Scale what works and close the pipeline"
            actions.append(
                "Keep the best-performing channels at full budget; stop tests that missed."
            )
            actions.append("Start the retention and onboarding plan for the customers already won.")
        if start_day <= generating_until < end:
            actions.append(
                f"Stop buying new leads after week {lead_weeks} (day {generating_until}): later "
                "leads would convert after the deadline. Focus on closing the pipeline."
            )
        if generating_until < start_day:
            actions.insert(0, "No new lead buying: close and onboard the leads already generated.")
        milestones = [
            f"By day {m['week'] * 7}: {m['cumulative_target_leads']:,.0f} leads (plan target), "
            f"{m['cumulative_target_customers']:,.0f} customers (plan target)",
            f"Spend to date: {_fmt(m['cumulative_spend'], cur)}",
        ]
        if start_day == 1:
            milestones.append(f"Blended cost per lead at or below {max_cpl}")
        if end == horizon_days:
            milestones.append(f"Deadline: {goal['target_customers']:,} customers")
        phases.append(
            {
                "phase": name,
                "status": "in_plan",
                "goal": goal_text,
                "actions": actions,
                "milestones": milestones,
            }
        )
    if horizon_days > last_end:
        phases.append(
            {
                "phase": f"Days {last_end + 1}-{horizon_days}",
                "status": "in_plan",
                "goal": "Continue the plan to the deadline",
                "actions": ["Repeat the day-31-60 review every month until the deadline."],
                "milestones": [f"Deadline: {goal['target_customers']:,} customers"],
            }
        )
    return phases


def _risk(level: str, risk: str, detail: str) -> dict[str, str]:
    return {"level": level, "risk": risk, "detail": detail}


def _risks(
    req: GoalRequest,
    info: dict[str, Any],
    econ: dict[str, Any],
    fx: FX,
    goal: dict[str, Any],
    channels: list[dict[str, Any]],
    cycle: float,
    cycle_source: str,
    lag: int,
    weeks: int,
    within_scale: bool,
    above_total: float,
    k_cr: float,
    dated: bool,
) -> list[dict[str, str]]:
    cur = fx.target
    out = []
    if lag and lag / weeks >= 0.25:
        out.append(
            _risk(
                "high" if lag / weeks >= 0.5 else "medium",
                "Sales cycle eats into the deadline",
                f"Leads take about {cycle:.0f} days to convert, so only the first "
                f"{max(weeks - lag, 0)} of {weeks} weeks can generate leads that close in time.",
            )
        )
    if cycle_source == "assumption":
        out.append(
            _risk(
                "medium",
                "Sales cycle unknown",
                "The dataset has no dates, so the time from lead to customer is set to 0 days. "
                "Enter your real sales cycle; a longer one shortens the lead-generation window.",
            )
        )
    multiple = goal["lead_volume_multiple"]
    if multiple is not None and multiple > 1.5:
        out.append(
            _risk(
                "high" if multiple > req.scale_limit else "medium",
                "Needs more lead volume than history",
                f"The goal needs {goal['required_leads_per_week']:,.0f} leads per week, "
                f"{multiple:.1f}x the {goal['historical_leads_per_week']:,.0f} per week these "
                "channels produced. Costs per lead usually rise as you scale.",
            )
        )
    if not within_scale or above_total > 0:
        out.append(
            _risk(
                "high",
                "Beyond proven channel scale",
                f"{_fmt(above_total, cur)} of the budget goes beyond {req.scale_limit:g}x what "
                "channels absorbed historically; results there are less certain. Test first.",
            )
        )
    if not dated:
        out.append(
            _risk(
                "medium",
                "Channel limits unknown",
                "This dataset has no dates, so how many leads each channel can supply per week "
                f"isn't known; only the {req.max_share:.0%} share cap limits the split.",
            )
        )
    if (
        goal["planned_cac"]
        and goal["revenue_per_customer"]
        and (goal["planned_cac"] > goal["revenue_per_customer"])
    ):
        out.append(
            _risk(
                "high",
                "Customers cost more than they are worth",
                f"Planned CAC {_fmt(goal['planned_cac'], cur)} is above revenue per customer "
                f"{_fmt(goal['revenue_per_customer'], cur)}. Hitting the target loses money "
                "unless revenue per customer or conversion improves.",
            )
        )
    unprofitable = [c["channel"] for c in channels if c["unprofitable"] and c["budget"] > 0]
    if unprofitable and not (
        goal["planned_cac"]
        and goal["revenue_per_customer"]
        and goal["planned_cac"] > goal["revenue_per_customer"]
    ):
        out.append(
            _risk(
                "medium",
                "Some funded channels don't pay back",
                f"{', '.join(unprofitable)} cost more per customer than a customer is worth.",
            )
        )
    top = channels[0] if channels else None
    if top and top["share"] > 0.5 - 1e-9 and len([c for c in channels if c["budget"] > 0]) > 1:
        out.append(
            _risk(
                "medium",
                "Concentration in one channel",
                f"{top['channel']} gets {top['share']:.0%} of the budget; a cost rise there hits "
                "the whole plan.",
            )
        )
    tests = [c["channel"] for c in channels if c["low_volume"] and c["budget"] > 0]
    if tests:
        out.append(
            _risk(
                "low",
                "Thin data for some channels",
                f"{', '.join(tests)} have under 50 leads in the data; their rates are uncertain.",
            )
        )
    if k_cr < 0.67 or k_cr > 1.5:
        out.append(
            _risk(
                "medium",
                "Your conversion rate differs a lot from the benchmark",
                f"Your {_pct(req.conversion_rate)} is {k_cr:.1f}x the rate this channel mix "
                "achieved in the data, so the benchmark's channel ranking may not apply to you.",
            )
        )
    if fx.converts:
        out.append(
            _risk(
                "medium",
                "Costs converted from another market",
                f"Costs and values come from {info['title']} in {fx.source}, converted to {cur} "
                f"at {fx.describe()['label']}. Prices in your market may differ; enter your own "
                "cost per lead where you know it.",
            )
        )
    if econ["context"]["spend_source"] == "assumption" and not req.cpl_overrides:
        out.append(
            _risk(
                "medium",
                "Cost per lead is an assumption",
                "The dataset has no spend data; costs per lead are editable assumptions. Replace "
                "them with your actual costs for a reliable plan.",
            )
        )
    out.append(
        _risk(
            "low",
            "Benchmark is not your business",
            f"Channel performance comes from {info['title']} "
            f"({'real data' if info['kind'] == 'real' else 'synthetic demo data'}). Use it as a "
            "starting point and replace it with your own results as they come in.",
        )
    )
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(out, key=lambda r: order[r["level"]])


def _assumptions(
    req: GoalRequest,
    econ: dict[str, Any],
    fx: FX,
    cycle: float,
    cycle_source: str,
    k_cr: float,
    goal: dict[str, Any],
    channels: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cur = fx.target
    out = [
        {
            "name": "Budget, target and deadline",
            "value": f"{_fmt(req.budget, cur)} for {req.target_customers:,} customers in "
            f"{req.weeks} weeks",
            "provenance": "input",
            "detail": "Entered by you.",
        },
        {
            "name": "Conversion rate (lead to customer)",
            "value": _pct(goal["conversion_rate"]),
            "provenance": "input" if req.conversion_rate else "actual",
            "detail": "Your rate, applied to the recommended mix (channels keep their relative "
            "performance)."
            if req.conversion_rate
            else f"Historical channel rates from the data, blended over the recommended mix "
            f"(all channels: {_pct(econ['totals']['conversion_rate'])}).",
        },
        {
            "name": "Revenue per customer",
            "value": _fmt(goal["revenue_per_customer"], cur),
            "provenance": "input" if req.revenue_per_customer else "estimate",
            "detail": "Entered by you."
            if req.revenue_per_customer
            else "The dataset's estimated lifetime value per conversion (after take rate or "
            "margin), from data and assumptions.",
        },
        {
            "name": "Cost per lead",
            "value": ", ".join(f"{c['channel']} {_fmt(c['cpl'], cur)}" for c in channels[:6]),
            "provenance": "input"
            if req.cpl_overrides
            else ("assumption" if econ["context"]["spend_source"] == "assumption" else "actual"),
            "detail": "Your overrides where given; otherwise the dataset's cost-per-lead "
            "assumptions (edit them on the Datasets & Assumptions page)"
            + (", converted with the FX rate." if fx.converts else "."),
        },
        {
            "name": "Sales cycle",
            "value": f"{cycle:.0f} days",
            "provenance": cycle_source,
            "detail": {
                "input": "Entered by you.",
                "actual": "Average days from lead to conversion in the data, weighted by "
                "conversions.",
                "assumption": "Not in the data; set to 0 days.",
            }[cycle_source],
        },
        {
            "name": "Scenario range",
            "value": f"±{req.scenario_spread:.0%} on conversion rate and cost per lead",
            "provenance": "assumption",
            "detail": "How far results may differ from the realistic case.",
        },
        {
            "name": "Channel limits",
            "value": f"Up to {req.scale_limit:g}x historical lead volume and "
            f"{req.max_share:.0%} of the budget per channel",
            "provenance": "assumption",
            "detail": "Beyond these, results are less certain.",
        },
    ]
    if fx.converts:
        d = fx.describe()
        out.insert(
            1,
            {
                "name": "Exchange rate",
                "value": d["label"],
                "provenance": "assumption",
                "detail": f"Source: {d['rate_source']}. Converted values are estimates, not "
                "historical figures.",
            },
        )
    return out
