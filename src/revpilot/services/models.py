"""Training orchestrator: lead scoring (X Education / demo) and churn (Telco).

Scores written to `entity_scores` are always *out-of-fold*: each row is scored by a model
that never saw it during training, so the stored probabilities are honest. Only actionable
rows are stored:

* leads: leads that have not enrolled yet (X Education has no dates, so we cannot tell
  which of them are still active; the UI says so)
* churn: customers who have not churned (people who already left cannot be saved)
"""

import logging
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.engine import Engine

from revpilot.config import Settings
from revpilot.db.models import EntityScore, TelcoCustomer, XEducationLead
from revpilot.ml.scoring import FeatureSpec, ScoringModel, TrainingResult, grade
from revpilot.ml.scoring import train as scoring_train

logger = logging.getLogger(__name__)

LEADS_SPEC = FeatureSpec(
    categorical=(
        "lead_origin",
        "lead_source",
        "do_not_email",
        "specialization",
        "occupation",
        "city",
        "free_copy",
    ),
    spline_numeric=("total_visits", "page_views_per_visit", "time_on_site_seconds"),
    labels={
        "lead_origin": "Lead origin",
        "lead_source": "Lead source",
        "do_not_email": "Opted out of email",
        "occupation": "Occupation",
        "city": "City",
        "free_copy": "Downloaded free interview guide",
        "total_visits": "Website visits",
        "page_views_per_visit": "Pages per visit",
        "time_on_site_seconds": "Time on site (s)",
    },
)

CHURN_SPEC = FeatureSpec(
    categorical=(
        "gender",
        "partner",
        "dependents",
        "phone_service",
        "multiple_lines",
        "internet_service",
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies",
        "contract",
        "paperless_billing",
        "payment_method",
    ),
    numeric=("tenure_months", "monthly_charges"),
    log_numeric=("total_charges",),
    labels={
        "tenure_months": "Tenure (months)",
        "monthly_charges": "Monthly charges",
        "total_charges": "Total charges to date (low = new customer)",
        "contract": "Contract type",
        "internet_service": "Internet service",
        "payment_method": "Payment method",
        "online_security": "Online security",
        "online_backup": "Online backup",
        "device_protection": "Device protection",
        "tech_support": "Tech support",
        "paperless_billing": "Paperless billing",
        "streaming_tv": "Streaming TV",
        "streaming_movies": "Streaming movies",
        "multiple_lines": "Multiple lines",
        "phone_service": "Phone service",
    },
)

# Churn probability bands. Probabilities are calibrated, so the bands mean what they say.
HIGH_RISK = 0.50
MEDIUM_RISK = 0.25


def risk_band(probability: float) -> str:
    """H / M / L churn-risk band for a calibrated probability."""
    if probability >= HIGH_RISK:
        return "H"
    return "M" if probability >= MEDIUM_RISK else "L"


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _read(engine: Engine, model: type) -> pd.DataFrame:
    table = model.__table__  # type: ignore[attr-defined]
    with engine.connect() as conn:
        rows = conn.execute(select(table)).all()
    columns = list(table.columns.keys())
    return pd.DataFrame([tuple(r) for r in rows], columns=columns)


def _write_scores(
    engine: Engine,
    result: TrainingResult,
    frame: pd.DataFrame,
    *,
    module: str,
    dataset: str,
    entity_id: str,
    label: str,
    actionable: pd.Series,
    monthly_value: str | None = None,
    attributes: list[dict[str, Any]] | None = None,
    attribute_columns: tuple[str, ...] = (),
) -> int:
    """Store out-of-fold scores for the actionable rows. Returns rows written."""
    model = result.model
    oof = result.oof_probabilities.to_numpy()
    reference = np.sort(oof)
    open_idx = np.flatnonzero(actionable.to_numpy())
    subset = frame.iloc[open_idx]
    probabilities = oof[open_idx]
    percentiles = np.round(
        100 * np.searchsorted(reference, probabilities, side="right") / len(oof), 1
    )
    reasons = model.explain(subset, top=5, probabilities=probabilities)

    rows: list[dict[str, Any]] = []
    for i, (_, record) in enumerate(subset.iterrows()):
        probability = float(probabilities[i])
        rows.append(
            {
                "module": module,
                "dataset": dataset,
                "entity_id": str(record[entity_id]),
                "label": str(record[label]),
                "probability": round(probability, 5),
                "score": float(percentiles[i]),
                "grade": risk_band(probability)
                if module == "churn"
                else grade(float(percentiles[i])),
                "reasons": [r.as_dict() for r in reasons[i]],
                "attributes": attributes[i]
                if attributes is not None
                else {c: _jsonable(record[c]) for c in attribute_columns},
                "monthly_value": float(record[monthly_value]) if monthly_value else None,
                "outcome": None,
                "split": "open",
            }
        )

    with engine.begin() as conn:
        conn.execute(
            delete(EntityScore).where(EntityScore.module == module, EntityScore.dataset == dataset)
        )
        for start in range(0, len(rows), 2_000):
            conn.execute(EntityScore.__table__.insert(), rows[start : start + 2_000])  # type: ignore[attr-defined]
    logger.info("Wrote %d %s scores for %s", len(rows), module, dataset)
    return len(rows)


def train_leads_xeducation(engine: Engine, settings: Settings) -> ScoringModel | None:
    frame = _read(engine, XEducationLead)
    if len(frame) < 200:
        logger.warning("Fewer than 200 X Education rows; skipping lead model")
        return None
    for column in ("do_not_email", "free_copy"):  # booleans are treated as categories
        frame[column] = frame[column].map({True: "Yes", False: "No"})

    result = scoring_train(
        frame, frame["converted"].astype(int), LEADS_SPEC, task="leads", validation="cv"
    )
    result.model.save(settings.model_path("leads", "xeducation"))
    _write_scores(
        engine,
        result,
        frame,
        module="leads",
        dataset="xeducation",
        entity_id="prospect_id",
        label="lead_number",
        actionable=~frame["converted"].astype(bool),
        attribute_columns=(
            "lead_source",
            "lead_origin",
            "occupation",
            "total_visits",
            "time_on_site_seconds",
        ),
    )
    return result.model


def train_leads_demo(engine: Engine, settings: Settings) -> None:
    """Demo (synthetic) leads use the original time-split model; no entity scores."""
    from revpilot.data.tables import load_tables
    from revpilot.ml.lead_scoring import train

    tables = load_tables(engine)
    if tables.leads.empty:
        logger.warning("No demo leads in the database; skipping demo lead model")
        return
    train(tables).save(settings.model_path("leads", "demo"))


# Retention levers the churn model can evaluate: (column, from value, to value, action text).
RETENTION_LEVERS: tuple[tuple[str, str, str, str], ...] = (
    ("contract", "Month-to-month", "One year", "Offer a discounted 1-year contract"),
    ("online_security", "No", "Yes", "Add free online security for 3 months"),
    ("tech_support", "No", "Yes", "Offer complimentary tech support"),
    (
        "payment_method",
        "Electronic check",
        "Credit card (automatic)",
        "Move to automatic card payment",
    ),
)


def retention_actions(
    model: ScoringModel, frame: pd.DataFrame, oof: np.ndarray
) -> list[dict[str, Any]]:
    """For each customer, the lever with the largest predicted drop in churn risk.

    The model's change in probability for a lever is added to the out-of-fold probability
    shown to the user. It describes how risk differs for otherwise similar customers, which
    is an association, not a guaranteed effect.
    """
    base = model.predict_proba(frame)
    best_delta = np.zeros(len(frame))
    best_action = np.array(["Proactive check-in call"] * len(frame), dtype=object)
    for column, current, target, text in RETENTION_LEVERS:
        applies = (frame[column] == current).to_numpy()
        if not applies.any():
            continue
        delta = model.counterfactual(frame, {column: target}) - base
        better = applies & (delta < best_delta)
        best_delta[better] = delta[better]
        best_action[better] = text
    out = []
    for i in range(len(frame)):
        record = frame.iloc[i]
        out.append(
            {
                "action": best_action[i],
                "risk_after": round(float(np.clip(oof[i] + best_delta[i], 0, 1)), 4),
                "risk_reduction": round(float(-best_delta[i]), 4),
                "contract": record["contract"],
                "tenure_months": int(record["tenure_months"]),
                "internet_service": record["internet_service"],
                "payment_method": record["payment_method"],
            }
        )
    return out


def train_churn(engine: Engine, settings: Settings) -> ScoringModel | None:
    frame = _read(engine, TelcoCustomer)
    if len(frame) < 200:
        logger.warning("Fewer than 200 Telco rows; skipping churn model")
        return None
    result = scoring_train(
        frame, frame["churned"].astype(int), CHURN_SPEC, task="churn", validation="cv"
    )
    result.model.save(settings.model_path("churn", "telco"))
    actionable = ~frame["churned"].astype(bool)
    open_rows = frame[actionable.to_numpy()]
    actions = retention_actions(
        result.model, open_rows, result.oof_probabilities.to_numpy()[actionable.to_numpy()]
    )
    _write_scores(
        engine,
        result,
        frame,
        module="churn",
        dataset="telco",
        entity_id="customer_id",
        label="customer_id",
        actionable=actionable,
        monthly_value="monthly_charges",
        attributes=actions,
    )
    return result.model


def train_all(engine: Engine, settings: Settings, datasets: list[str]) -> None:
    """Train the models for whichever datasets are loaded. One failure doesn't stop the rest."""
    jobs = {
        "xeducation": train_leads_xeducation,
        "demo": train_leads_demo,
        "telco": train_churn,
    }
    for key, job in jobs.items():
        if key not in datasets:
            continue
        try:
            job(engine, settings)
        except Exception:
            logger.exception("Training for %s failed", key)
