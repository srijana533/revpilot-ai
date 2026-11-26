"""Editable per-dataset assumption store (cached from DB, can be reset to defaults).

Default assumptions encode the estimation parameters used when real spend data is
absent (cost-per-lead, take rates, revenue per enrolment). The API layer annotates
returned values with is_estimate=True; this module just returns plain dicts.
"""

from datetime import UTC, datetime

from sqlalchemy import delete, select
from sqlalchemy.engine import Engine

from revpilot.db.models import Assumption

_DEFAULTS: dict[str, dict[str, float]] = {
    "olist": {
        "take_rate": 0.12,
        "cpl_organic_search": 350.0,
        "cpl_paid_search": 600.0,
        "cpl_social": 250.0,
        "cpl_direct": 200.0,
        "cpl_email": 100.0,
        "cpl_referral": 150.0,
        "cpl_unknown": 300.0,
    },
    "xeducation": {
        "revenue_per_enrolment_inr": 15000.0,
        "cpl_google": 200.0,
        "cpl_direct": 120.0,
        "cpl_olark_chat": 80.0,
        "cpl_organic": 90.0,
        "cpl_other": 150.0,
    },
    "demo": {
        "take_rate": 1.0,
        "cpl_referral": 150.0,
        "cpl_paid_search": 600.0,
        "cpl_organic_search": 350.0,
        "cpl_social": 250.0,
        "cpl_direct": 200.0,
        "cpl_email": 100.0,
    },
    "telco": {
        "monthly_plan_value_usd": 65.0,
    },
}


def get_defaults(dataset: str) -> dict[str, float]:
    return dict(_DEFAULTS.get(dataset, {}))


def get_assumptions(engine: Engine, dataset: str) -> dict[str, float]:
    """Return defaults merged with any DB overrides for the dataset."""
    result = get_defaults(dataset)
    with engine.connect() as conn:
        rows = conn.execute(
            select(Assumption.key, Assumption.value).where(Assumption.dataset == dataset)
        ).all()
    for key, value in rows:
        result[key] = float(value)
    return result


def set_assumptions(engine: Engine, dataset: str, overrides: dict[str, float]) -> None:
    """Upsert the given key/value pairs for dataset."""
    now = datetime.now(UTC)
    with engine.begin() as conn:
        for key, value in overrides.items():
            existing = conn.execute(
                select(Assumption.id).where(
                    Assumption.dataset == dataset, Assumption.key == key
                )
            ).scalar_one_or_none()
            if existing is not None:
                conn.execute(
                    Assumption.__table__.update()
                    .where(Assumption.id == existing)
                    .values(value=value, updated_at=now)
                )
            else:
                conn.execute(
                    Assumption.__table__.insert().values(
                        dataset=dataset,
                        key=key,
                        value=value,
                        updated_at=now,
                    )
                )


def reset_assumptions(engine: Engine, dataset: str) -> None:
    """Remove all DB overrides for dataset so defaults take effect."""
    with engine.begin() as conn:
        conn.execute(delete(Assumption).where(Assumption.dataset == dataset))
