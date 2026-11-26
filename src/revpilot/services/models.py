"""Training orchestrator: leads (XEducation or demo) and churn (Telco)."""

import logging
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.engine import Engine

from revpilot.config import Settings
from revpilot.db.models import EntityScore, TelcoCustomer, XEducationLead
from revpilot.ml.scoring import FeatureSpec, TrainingResult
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
        "contract": "Contract type",
        "internet_service": "Internet service",
        "payment_method": "Payment method",
    },
)


def _load_xed(engine: Engine) -> pd.DataFrame:
    with engine.connect() as conn:
        rows = conn.execute(select(XEducationLead)).all()
    if not rows:
        return pd.DataFrame()
    cols = XEducationLead.__table__.columns.keys()
    return pd.DataFrame([dict(zip(cols, r, strict=True)) for r in rows])


def _load_telco(engine: Engine) -> pd.DataFrame:
    with engine.connect() as conn:
        rows = conn.execute(select(TelcoCustomer)).all()
    if not rows:
        return pd.DataFrame()
    cols = TelcoCustomer.__table__.columns.keys()
    return pd.DataFrame([dict(zip(cols, r, strict=True)) for r in rows])


def _write_entity_scores(
    engine: Engine,
    result: TrainingResult,
    *,
    module: str,
    dataset: str,
    entity_id_col: str,
    label_col: str,
    monthly_value_col: str | None,
    outcome_col: str,
    open_frame: pd.DataFrame | None,
) -> None:
    """Write EntityScore rows for training rows + open rows."""
    model = result.model
    train_frame = result.oof_probabilities.index
    # get the original dataframe from the model's last training pass - we need to look up
    # entity IDs from the frames passed in; we'll receive them separately
    rows_to_write = []

    def _make_rows(
        frame: pd.DataFrame, oof_probs: pd.Series | None, split: str
    ) -> None:
        if frame.empty:
            return
        if oof_probs is not None:
            probs = oof_probs.values
        else:
            probs = model.predict_proba(frame)

        scored = model.score(frame)
        for i, (idx, scored_row) in enumerate(scored.iterrows()):
            entity_id = str(frame.loc[idx, entity_id_col])
            label = str(frame.loc[idx, label_col]) if label_col != entity_id_col else entity_id
            monthly_value = None
            if monthly_value_col and monthly_value_col in frame.columns:
                monthly_value = float(frame.loc[idx, monthly_value_col])

            outcome: bool | None = None
            if split == "backtest" and outcome_col in frame.columns:
                outcome_val = frame.loc[idx, outcome_col]
                if pd.notna(outcome_val):
                    outcome = bool(outcome_val)

            prob = float(probs[i])
            rows_to_write.append(
                {
                    "module": module,
                    "dataset": dataset,
                    "entity_id": entity_id,
                    "label": label,
                    "probability": round(prob, 5),
                    "score": float(scored_row["score"]),
                    "grade": scored_row["grade"],
                    "reasons": scored_row["reasons"],
                    "attributes": {},
                    "monthly_value": monthly_value,
                    "outcome": outcome,
                    "split": split,
                }
            )

    # We need the original frame to write backtest scores
    # The TrainingResult has oof_probabilities indexed by the training frame index
    # We'll write them from whatever frame we were given in train_leads/train_churn

    if open_frame is not None and not open_frame.empty:
        _make_rows(open_frame, None, "open")

    if rows_to_write:
        with engine.begin() as conn:
            conn.execute(
                delete(EntityScore).where(
                    EntityScore.module == module,
                    EntityScore.dataset == dataset,
                )
            )
            if rows_to_write:
                conn.execute(EntityScore.__table__.insert(), rows_to_write)

    logger.info("Wrote %d EntityScore rows for %s/%s", len(rows_to_write), module, dataset)


def train_leads(engine: Engine, settings: Settings) -> None:
    """Train lead scoring model on X Education data (or demo fallback)."""
    xed_frame = _load_xed(engine)
    dataset = "xeducation"

    if len(xed_frame) < 200:
        # Fallback to demo leads
        logger.warning("Fewer than 200 XEd rows, falling back to demo leads")
        from revpilot.data.synthetic import generate
        from revpilot.data.tables import load_tables
        from revpilot.ml.lead_scoring import lead_features, open_leads, train, training_frame

        tables = load_tables(engine)
        if tables.leads.empty:
            tables = load_tables.__wrapped__(engine) if hasattr(load_tables, "__wrapped__") else load_tables(engine)
        if tables.leads.empty:
            tables = generate()
        demo_model = train(tables)
        path = settings.model_path("leads", "demo")
        demo_model.save(path)
        logger.info("Saved demo leads model to %s", path)
        return

    # Boolean columns need to be cast to str for categorical treatment
    for col in ("do_not_email", "free_copy"):
        if col in xed_frame.columns:
            xed_frame[col] = xed_frame[col].astype(str)

    y = xed_frame["converted"].astype(int)
    result = scoring_train(
        xed_frame,
        y,
        LEADS_SPEC,
        task="leads",
        validation="cv",
    )
    path = settings.model_path("leads", "xeducation")
    result.model.save(path)
    logger.info("Saved xeducation leads model to %s", path)

    # Write entity scores for open leads (outcome unknown = all rows as "open" since no dates)
    open_frame = xed_frame[~xed_frame["converted"].astype(bool)].copy()
    _write_entity_scores(
        engine,
        result,
        module="leads",
        dataset=dataset,
        entity_id_col="prospect_id",
        label_col="prospect_id",
        monthly_value_col=None,
        outcome_col="converted",
        open_frame=open_frame,
    )


def train_churn(engine: Engine, settings: Settings) -> None:
    """Train churn model on Telco data."""
    frame = _load_telco(engine)
    if len(frame) < 200:
        logger.warning("Fewer than 200 Telco rows, skipping churn model training")
        return

    y = frame["churned"].astype(int)
    result = scoring_train(
        frame,
        y,
        CHURN_SPEC,
        task="churn",
        validation="cv",
    )
    path = settings.model_path("churn", "telco")
    result.model.save(path)
    logger.info("Saved telco churn model to %s", path)

    # Write entity scores for all customers
    _write_entity_scores(
        engine,
        result,
        module="churn",
        dataset="telco",
        entity_id_col="customer_id",
        label_col="customer_id",
        monthly_value_col="monthly_charges",
        outcome_col="churned",
        open_frame=None,
    )
    # Also write all rows as backtest
    all_rows_to_write = []
    probs = result.model.predict_proba(frame)
    scored = result.model.score(frame)
    for i, (idx, scored_row) in enumerate(scored.iterrows()):
        entity_id = str(frame.loc[idx, "customer_id"])
        monthly_value = float(frame.loc[idx, "monthly_charges"])
        outcome = bool(frame.loc[idx, "churned"])
        all_rows_to_write.append(
            {
                "module": "churn",
                "dataset": "telco",
                "entity_id": entity_id,
                "label": entity_id,
                "probability": round(float(probs[i]), 5),
                "score": float(scored_row["score"]),
                "grade": scored_row["grade"],
                "reasons": scored_row["reasons"],
                "attributes": {},
                "monthly_value": monthly_value,
                "outcome": outcome,
                "split": "backtest",
            }
        )

    with engine.begin() as conn:
        conn.execute(
            delete(EntityScore).where(
                EntityScore.module == "churn",
                EntityScore.dataset == "telco",
            )
        )
        if all_rows_to_write:
            conn.execute(EntityScore.__table__.insert(), all_rows_to_write)
    logger.info("Wrote %d churn EntityScore rows", len(all_rows_to_write))


def train_all(engine: Engine, settings: Settings, datasets: list[str]) -> None:
    """Train models for all relevant datasets."""
    if "xeducation" in datasets or "demo" in datasets:
        try:
            train_leads(engine, settings)
        except Exception as exc:
            logger.error("Lead model training failed: %s", exc)

    if "telco" in datasets:
        try:
            train_churn(engine, settings)
        except Exception as exc:
            logger.error("Churn model training failed: %s", exc)
