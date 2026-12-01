"""Conservative company-only modeling with chronological validation."""

from threading import BoundedSemaphore

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy.orm import Session

from revpilot.ml.segmentation import segment_customers, validate_customers
from revpilot.workspaces.analytics import company_rows

MODEL_SLOTS = BoundedSemaphore(1)
MIN_TRAIN = 200
MIN_CLASS = 10

FEATURES = {
    "leads": ("leads", "lead_id", "created_date", "converted", ("engagement",), ("channel",)),
    "churn": (
        "customers",
        "customer_id",
        "snapshot_date",
        "churned",
        ("tenure_months", "monthly_value"),
        ("plan",),
    ),
}


def _unready(warning: str) -> dict:
    return {"ready": False, "warning": warning}


def predict(db: Session, workspace_id: str, task: str) -> dict:
    kind, entity, timestamp, target, numeric, category = FEATURES[task]
    rows = company_rows(db, workspace_id)[kind]
    fields = [*numeric, *category]
    records = [row for row in rows if all(row.get(key) is not None for key in (*fields, timestamp))]
    labeled = sorted((row for row in records if target in row), key=lambda row: row[timestamp])
    pending = [row for row in records if target not in row]
    if len(labeled) < MIN_TRAIN:
        return _unready(
            f"Import at least {MIN_TRAIN} dated historical {kind} with both outcomes, "
            f"an explicit {target} label, and {', '.join(fields)}. "
            "Use features recorded before the outcome and a consistent outcome window."
        )
    # A date belongs entirely to training or testing.
    cutoff = labeled[int(len(labeled) * 0.8)][timestamp]
    train = [row for row in labeled if row[timestamp] < cutoff]
    test = [row for row in labeled if row[timestamp] >= cutoff]
    for split in (train, test):
        positives = sum(row[target] for row in split)
        if min(positives, len(split) - positives) < MIN_CLASS:
            return _unready(
                "Chronological validation needs at least ten positive and ten negative "
                "examples in both the training period and the more recent holdout."
            )
    if not MODEL_SLOTS.acquire(blocking=False):
        return _unready("A model is already running. Try again shortly.")
    try:
        transform = ColumnTransformer(
            [
                ("numeric", StandardScaler(), list(numeric)),
                (
                    "category",
                    OneHotEncoder(handle_unknown="ignore", min_frequency=5),
                    list(category),
                ),
            ]
        )
        fitted = Pipeline([("features", transform), ("model", LogisticRegression(max_iter=1000))])
        training = pd.DataFrame(train)
        testing = pd.DataFrame(test)
        fitted.fit(training[fields], training[target].to_numpy())
        auc = float(roc_auc_score(testing[target], fitted.predict_proba(testing[fields])[:, 1]))
        if auc < 0.55:
            return _unready(
                f"Holdout ROC AUC was {auc:.3f}. "
                "This model does not qualify for operational scoring."
            )
        prospective = [row for row in pending if row[timestamp] > labeled[-1][timestamp]]
        scores = []
        if prospective:
            history = pd.DataFrame(labeled)
            fitted.fit(history[fields], history[target].to_numpy())
            unlabeled = pd.DataFrame(prospective)
            estimates = fitted.predict_proba(unlabeled[fields])[:, 1]
            scores = sorted(
                (
                    {
                        "record_id": row[entity],
                        "probability": round(float(score), 4),
                        "as_of": row[timestamp],
                        "provenance": "model",
                    }
                    for row, score in zip(prospective, estimates, strict=True)
                ),
                key=lambda row: -row["probability"],
            )[:200]
        return {
            "ready": True,
            "roc_auc": round(auc, 4),
            "training_rows": len(train),
            "holdout_rows": len(test),
            "cutoff": cutoff,
            "scores": scores,
            "inputs": fields,
            "sources": sorted({row["_import"] for row in records}),
            "notes": [
                "Probabilities are fitted from uploaded labels. Calibration is unverified.",
                "Recent unlabeled rows must be dated after the last historical labeled example.",
                "Use a consistent outcome horizon and pre-outcome features.",
            ],
        }
    finally:
        MODEL_SLOTS.release()


def segments(db: Session, workspace_id: str) -> dict:
    rows = company_rows(db, workspace_id)["customers"]
    required = (
        "customer_id",
        "industry",
        "country",
        "employee_count",
        "annual_revenue",
        "previous_purchases",
        "engagement",
    )
    complete = [
        {
            "customer_id": row["customer_id"],
            "industry": row["industry"],
            "country": row["country"],
            "employee_count": row["employee_count"],
            "annual_revenue_usd": row["annual_revenue"],
            "previous_purchases_usd": row["previous_purchases"],
            "engagement_score": row["engagement"],
        }
        for row in rows
        if all(row.get(key) is not None for key in required)
    ]
    if len(complete) < 20:
        return _unready(
            "Import at least 20 customers with industry, country, employee count, revenue, "
            "purchases and engagement to compute segments."
        )
    if not MODEL_SLOTS.acquire(blocking=False):
        return _unready("A model is already running. Try again shortly.")
    try:
        try:
            checked = validate_customers(pd.DataFrame(complete))
            result = segment_customers(checked.data)
        except ValueError:
            return _unready(
                "The customer rows do not contain enough variety to form distinct segments."
            )
        output = result.segments.rename(
            columns={
                "total_purchases_usd": "total_purchases",
                "avg_purchases_usd": "avg_purchases",
                "median_revenue_usd": "median_revenue",
            }
        )
        return {
            "ready": True,
            "segments": output.to_dict("records"),
            "count": result.k,
            "silhouette": result.silhouette,
            "customers_segmented": len(checked.data),
            "customers_omitted": len(rows) - len(checked.data),
            "provenance": "model",
        }
    finally:
        MODEL_SLOTS.release()
