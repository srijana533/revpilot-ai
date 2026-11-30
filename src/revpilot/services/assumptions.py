"""Editable estimation assumptions, one set per dataset.

The real datasets don't contain marketing spend or the company's own margin, so any CAC,
LTV or ROI computed from them depends on these assumptions. Every assumption has a label,
unit, allowed range and explanation, is shown next to the numbers it drives, and can be
changed by the user. Defaults live in code; user overrides are stored in `assumptions`.

Cost-per-lead (CPL) keys are `cpl:<channel>` using the channel name exactly as it appears in
the data; channels without their own entry use `cpl_default`.
"""

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import delete, select
from sqlalchemy.engine import Engine

from revpilot.db.models import Assumption

Unit = Literal["currency", "ratio", "months"]


@dataclass(frozen=True)
class AssumptionSpec:
    key: str
    label: str
    unit: Unit
    default: float
    minimum: float
    maximum: float
    description: str


def _cpl(channel: str, default: float, ceiling: float) -> AssumptionSpec:
    return AssumptionSpec(
        f"cpl:{channel}",
        f"Cost per lead: {channel}",
        "currency",
        default,
        0.0,
        ceiling,
        f"Estimated cost to acquire one lead through '{channel}'.",
    )


_SPECS: dict[str, list[AssumptionSpec]] = {
    "olist": [
        AssumptionSpec(
            "take_rate",
            "Olist take rate",
            "ratio",
            0.10,
            0.01,
            0.5,
            "Share of seller GMV Olist keeps as commission. Converts GMV into Olist's own "
            "revenue for LTV and ROI. Not in the dataset.",
        ),
        AssumptionSpec(
            "cpl_default",
            "Cost per lead: other channels",
            "currency",
            80.0,
            0.0,
            5_000.0,
            "Used for channels without their own cost-per-lead entry.",
        ),
        _cpl("organic_search", 60.0, 5_000.0),
        _cpl("paid_search", 150.0, 5_000.0),
        _cpl("social", 90.0, 5_000.0),
        _cpl("direct_traffic", 30.0, 5_000.0),
        _cpl("email", 20.0, 5_000.0),
        _cpl("referral", 40.0, 5_000.0),
        _cpl("display", 120.0, 5_000.0),
        _cpl("other_publicities", 100.0, 5_000.0),
        _cpl("unknown", 80.0, 5_000.0),
    ],
    "xeducation": [
        AssumptionSpec(
            "revenue_per_enrolment",
            "Revenue per enrolment",
            "currency",
            25_000.0,
            0.0,
            1_000_000.0,
            "Course revenue from one converted lead. Not in the dataset.",
        ),
        AssumptionSpec(
            "gross_margin",
            "Gross margin",
            "ratio",
            0.60,
            0.05,
            1.0,
            "Share of course revenue left after delivery costs.",
        ),
        AssumptionSpec(
            "cpl_default",
            "Cost per lead: other sources",
            "currency",
            250.0,
            0.0,
            50_000.0,
            "Used for lead sources without their own cost-per-lead entry.",
        ),
        _cpl("Google", 400.0, 50_000.0),
        _cpl("Direct Traffic", 150.0, 50_000.0),
        _cpl("Olark Chat", 200.0, 50_000.0),
        _cpl("Organic Search", 150.0, 50_000.0),
        _cpl("Reference", 300.0, 50_000.0),
        _cpl("Welingak Website", 250.0, 50_000.0),
        _cpl("Referral Sites", 200.0, 50_000.0),
        _cpl("Facebook", 350.0, 50_000.0),
    ],
    "demo": [
        AssumptionSpec(
            "gross_margin",
            "Gross margin",
            "ratio",
            0.80,
            0.05,
            1.0,
            "Share of subscription revenue left after cost of service.",
        ),
    ],
    "telco": [
        AssumptionSpec(
            "save_rate",
            "Retention offer success rate",
            "ratio",
            0.25,
            0.0,
            1.0,
            "Share of contacted at-risk customers who stay because of the offer.",
        ),
        AssumptionSpec(
            "offer_cost",
            "Cost of one retention offer",
            "currency",
            40.0,
            0.0,
            10_000.0,
            "Discount or service credit given to each contacted customer.",
        ),
        AssumptionSpec(
            "retained_months",
            "Extra months a saved customer stays",
            "months",
            12.0,
            1.0,
            60.0,
            "How long a customer who accepts an offer is expected to keep paying.",
        ),
        AssumptionSpec(
            "gross_margin",
            "Gross margin",
            "ratio",
            0.60,
            0.05,
            1.0,
            "Share of monthly charges left after cost of service.",
        ),
    ],
}


class AssumptionError(ValueError):
    pass


def specs(dataset: str) -> list[AssumptionSpec]:
    return list(_SPECS.get(dataset, []))


def get_defaults(dataset: str) -> dict[str, float]:
    return {s.key: s.default for s in specs(dataset)}


def get_assumptions(engine: Engine, dataset: str) -> dict[str, float]:
    """Defaults merged with the user's stored overrides."""
    result = get_defaults(dataset)
    with engine.connect() as conn:
        rows = conn.execute(
            select(Assumption.key, Assumption.value).where(Assumption.dataset == dataset)
        ).all()
    for key, value in rows:
        if key in result:  # ignore overrides for keys that no longer exist
            result[key] = float(value)
    return result


def describe(engine: Engine, dataset: str) -> list[dict[str, Any]]:
    """Every assumption with its current value and whether the user changed it."""
    current = get_assumptions(engine, dataset)
    return [
        {**asdict(s), "value": current[s.key], "is_default": current[s.key] == s.default}
        for s in specs(dataset)
    ]


def cpl_for(assumptions: dict[str, float], channel: str) -> tuple[float, str]:
    """(cost per lead, which assumption key provided it)."""
    key = f"cpl:{channel}"
    if key in assumptions:
        return assumptions[key], key
    return assumptions.get("cpl_default", 0.0), "cpl_default"


def validate(dataset: str, overrides: dict[str, float]) -> None:
    by_key = {s.key: s for s in specs(dataset)}
    errors = []
    for key, value in overrides.items():
        spec = by_key.get(key)
        if spec is None:
            errors.append(f"Unknown assumption '{key}'")
        elif not spec.minimum <= value <= spec.maximum:
            errors.append(f"{spec.label} must be between {spec.minimum:g} and {spec.maximum:g}")
    if errors:
        raise AssumptionError("; ".join(errors))


def set_assumptions(engine: Engine, dataset: str, overrides: dict[str, float]) -> None:
    validate(dataset, overrides)
    now = datetime.now(UTC)
    with engine.begin() as conn:
        for key, value in overrides.items():
            conn.execute(
                delete(Assumption).where(Assumption.dataset == dataset, Assumption.key == key)
            )
            conn.execute(
                Assumption.__table__.insert().values(  # type: ignore[attr-defined]
                    dataset=dataset, key=key, value=float(value), updated_at=now
                )
            )


def reset_assumptions(engine: Engine, dataset: str) -> None:
    with engine.begin() as conn:
        conn.execute(delete(Assumption).where(Assumption.dataset == dataset))
