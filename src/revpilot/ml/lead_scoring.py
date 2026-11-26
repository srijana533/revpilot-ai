"""Lead scoring: predict which open leads will convert, and explain each score.

Design decisions
----------------
* **Only mature leads are used for training.** A lead created last week that hasn't
  converted is not a "no" yet. Training uses leads older than the conversion window
  (90 days), labelled 1 if they converted within that window. Counting recent leads
  as negatives would teach the model that new leads are bad.
* **Time-based split.** The oldest 80% of mature leads train the model and the newest
  20% test it, the same way it will be used: trained on the past, scoring the future.
* **Logistic regression is served.** Its predictions decompose exactly into
  per-feature contributions, so sales can see *why* a lead scored 92. A gradient-
  boosting model is trained as a benchmark and its test AUC is reported, so the cost
  of choosing the explainable model is visible.
* **Two numbers per lead.** `conversion_probability` is the calibrated chance of
  converting. `score` (0-100) is the lead's percentile among historical leads, which
  is what sales teams expect from a lead score: 90 means "better than 90% of leads".
"""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from revpilot import __version__
from revpilot.data.tables import FunnelTables

logger = logging.getLogger(__name__)

CONVERSION_WINDOW_DAYS = 90
TEST_FRACTION = 0.2

CATEGORICAL = ["industry", "size_band", "region", "channel"]
LOG_NUMERIC = ["website_visits", "email_opens", "content_downloads", "annual_revenue_usd"]
BINARY = ["demo_requested", "trial_started"]
FEATURES = CATEGORICAL + LOG_NUMERIC + BINARY

FEATURE_LABELS = {
    "industry": "Industry",
    "size_band": "Company size",
    "region": "Region",
    "channel": "Acquisition channel",
    "website_visits": "Website visits",
    "email_opens": "Email opens",
    "content_downloads": "Content downloads",
    "annual_revenue_usd": "Company revenue",
    "demo_requested": "Demo requested",
    "trial_started": "Trial started",
}

GRADES = [(80, "A"), (60, "B"), (40, "C"), (0, "D")]


def grade(score: float) -> str:
    return next(letter for threshold, letter in GRADES if score >= threshold)


def lead_features(tables: FunnelTables) -> pd.DataFrame:
    """Join leads with firmographics. One row per lead, indexed by lead id."""
    companies = tables.companies.rename(columns={"id": "company_id"})
    frame = tables.leads.merge(
        companies[["company_id", "name", "industry", "size_band", "region", "annual_revenue_usd"]],
        on="company_id",
        how="left",
    )
    frame["created_on"] = pd.to_datetime(frame["created_on"])
    frame["converted_on"] = pd.to_datetime(frame["converted_on"])
    return frame.set_index("id")


def training_frame(features: pd.DataFrame, as_of: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """Mature leads and their label (converted within the window)."""
    cutoff = as_of - pd.Timedelta(days=CONVERSION_WINDOW_DAYS)
    mature = features[features["created_on"] <= cutoff].sort_values("created_on")
    days = (mature["converted_on"] - mature["created_on"]).dt.days
    label = (mature["converted"].astype(bool) & (days <= CONVERSION_WINDOW_DAYS)).astype(int)
    return mature, label


def _log1p(x: Any) -> Any:
    return np.log1p(np.asarray(x, dtype=float))


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            (
                "num",
                Pipeline(
                    [
                        ("log", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
                        ("scale", StandardScaler()),
                    ]
                ),
                LOG_NUMERIC,
            ),
            ("bin", FunctionTransformer(_as_float, feature_names_out="one-to-one"), BINARY),
        ],
        verbose_feature_names_out=False,
    )


def _as_float(x: Any) -> Any:
    return np.asarray(x, dtype=float)


@dataclass
class Explanation:
    feature: str
    label: str
    value: Any
    impact: float  # percentage points of conversion probability


class LeadScoringModel:
    """A fitted pipeline plus everything needed to score and explain new leads."""

    def __init__(
        self,
        pipeline: Pipeline,
        reference_probabilities: np.ndarray,
        metrics: dict[str, Any],
        trained_at: str,
    ) -> None:
        self.pipeline = pipeline
        self.reference_probabilities = np.sort(reference_probabilities)
        self.metrics = metrics
        self.trained_at = trained_at
        self.version = __version__

        pre: ColumnTransformer = pipeline.named_steps["pre"]
        clf: LogisticRegression = pipeline.named_steps["clf"]
        self._coef = clf.coef_.ravel()
        self._intercept = float(clf.intercept_[0])
        self._columns = list(pre.get_feature_names_out())
        self._column_source = [self._source_feature(c) for c in self._columns]
        self._baseline_x: np.ndarray = metrics.pop("_baseline_x")
        self.baseline_probability = float(_sigmoid(self._intercept + self._coef @ self._baseline_x))

    @staticmethod
    def _source_feature(column: str) -> str:
        for feature in FEATURES:
            if column == feature or column.startswith(feature + "_"):
                return feature
        raise ValueError(f"Unknown transformed column {column}")

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(frame[FEATURES])[:, 1]

    def percentile(self, probabilities: np.ndarray) -> np.ndarray:
        ranks = np.searchsorted(self.reference_probabilities, probabilities, side="right")
        return np.round(100 * ranks / len(self.reference_probabilities), 1)

    def explain(self, frame: pd.DataFrame, top: int = 5) -> list[list[Explanation]]:
        """Per-lead feature impacts in percentage points of probability.

        Each feature's log-odds contribution relative to the average lead,
        coef * (x - x_mean), is exact for logistic regression. The contributions are
        then scaled to probability points so they add up to
        (lead probability - average-lead probability).
        """
        X = self.pipeline.named_steps["pre"].transform(frame[FEATURES])
        contributions = (X - self._baseline_x) * self._coef
        explanations = []
        for row_idx, row in enumerate(contributions):
            by_feature: dict[str, float] = {}
            for value, feature in zip(row, self._column_source, strict=True):
                by_feature[feature] = by_feature.get(feature, 0.0) + float(value)
            total_logit = sum(by_feature.values())
            p = _sigmoid(self._intercept + self._coef @ X[row_idx])
            delta_points = 100 * (p - self.baseline_probability)
            if abs(total_logit) > 1e-9:
                scale = delta_points / total_logit
            else:  # derivative of the sigmoid at the baseline
                scale = 100 * self.baseline_probability * (1 - self.baseline_probability)
            items = [
                Explanation(
                    feature=f,
                    label=FEATURE_LABELS[f],
                    value=_plain(frame.iloc[row_idx][f]),
                    impact=round(c * scale, 2),
                )
                for f, c in by_feature.items()
            ]
            items.sort(key=lambda e: abs(e.impact), reverse=True)
            explanations.append(items[:top])
        return explanations

    def score(self, frame: pd.DataFrame, explain_top: int = 5) -> pd.DataFrame:
        """Probability, 0-100 score, grade and top reasons for each row."""
        probabilities = self.predict_proba(frame)
        scores = self.percentile(probabilities)
        result = pd.DataFrame(
            {
                "conversion_probability": np.round(probabilities, 4),
                "score": scores,
                "grade": [grade(s) for s in scores],
            },
            index=frame.index,
        )
        explanations = (
            self.explain(frame, top=explain_top) if explain_top else [[] for _ in range(len(frame))]
        )
        result["explanation"] = pd.Series(explanations, index=frame.index, dtype=object)
        return result

    def coefficients(self) -> pd.DataFrame:
        """Global feature importance: log-odds coefficient per transformed column."""
        return (
            pd.DataFrame({"column": self._columns, "coefficient": self._coef})
            .assign(abs=lambda d: d["coefficient"].abs())
            .sort_values("abs", ascending=False)
            .drop(columns="abs")
            .reset_index(drop=True)
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "LeadScoringModel":
        model = joblib.load(path)
        if not isinstance(model, LeadScoringModel):
            raise TypeError(f"{path} does not contain a LeadScoringModel")
        return model


def _sigmoid(x: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-x))


def _plain(value: Any) -> Any:
    """numpy scalar -> Python scalar, for JSON."""
    return value.item() if hasattr(value, "item") else value


def _lift_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    """Conversion rate per score decile (decile 10 = highest scores)."""
    order = np.argsort(p)
    deciles = np.array_split(order, bins)
    base = y.mean()
    rows = []
    for i, idx in enumerate(deciles, start=1):
        rate = float(y[idx].mean()) if len(idx) else 0.0
        rows.append(
            {
                "decile": i,
                "leads": len(idx),
                "conversion_rate": round(rate, 4),
                "lift": round(rate / base, 2) if base else 0.0,
            }
        )
    return rows


def train(tables: FunnelTables, seed: int = 42) -> LeadScoringModel:
    features = lead_features(tables)
    X, y = training_frame(features, tables.as_of)
    if len(X) < 200 or y.nunique() < 2:
        raise ValueError(
            f"Not enough mature leads to train (have {len(X)}, "
            "need at least 200 with both outcomes)"
        )

    # Split on a date, not a row count, so no single day lands in both sets.
    split_date = X["created_on"].iloc[int(len(X) * (1 - TEST_FRACTION))]
    is_train = (X["created_on"] < split_date).to_numpy()
    X_train, X_test = X[is_train], X[~is_train]
    y_train, y_test = y[is_train].to_numpy(), y[~is_train].to_numpy()

    pipeline = Pipeline(
        [("pre", _preprocessor()), ("clf", LogisticRegression(C=1.0, max_iter=2_000))]
    )
    pipeline.fit(X_train[FEATURES], y_train)
    p_test = pipeline.predict_proba(X_test[FEATURES])[:, 1]

    benchmark = Pipeline(
        [
            ("pre", _preprocessor()),
            (
                "clf",
                HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed),
            ),
        ]
    ).fit(X_train[FEATURES], y_train)
    p_bench = benchmark.predict_proba(X_test[FEATURES])[:, 1]

    top_decile = p_test >= np.quantile(p_test, 0.9)
    metrics: dict[str, Any] = {
        "model": "logistic_regression",
        "training_leads": len(X_train),
        "test_leads": len(X_test),
        "train_period": [
            str(X_train["created_on"].min().date()),
            str(X_train["created_on"].max().date()),
        ],
        "test_period": [
            str(X_test["created_on"].min().date()),
            str(X_test["created_on"].max().date()),
        ],
        "conversion_window_days": CONVERSION_WINDOW_DAYS,
        "test_base_rate": round(float(y_test.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_test, p_test)), 4),
        "pr_auc": round(float(average_precision_score(y_test, p_test)), 4),
        "brier_score": round(float(brier_score_loss(y_test, p_test)), 4),
        "top_decile_conversion_rate": round(float(y_test[top_decile].mean()), 4),
        "top_decile_lift": round(float(y_test[top_decile].mean() / y_test.mean()), 2),
        "benchmark_model": "hist_gradient_boosting",
        "benchmark_roc_auc": round(float(roc_auc_score(y_test, p_bench)), 4),
        "lift_by_decile": _lift_table(y_test, p_test),
    }

    # Refit on all mature leads so the served model uses the most recent history.
    pipeline.fit(X[FEATURES], y.to_numpy())
    transformed = pipeline.named_steps["pre"].transform(X[FEATURES])
    metrics["_baseline_x"] = transformed.mean(axis=0)
    reference = pipeline.predict_proba(X[FEATURES])[:, 1]

    model = LeadScoringModel(
        pipeline=pipeline,
        reference_probabilities=reference,
        metrics=metrics,
        trained_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    logger.info(
        "Trained lead scoring model: AUC %.3f (benchmark %.3f), top-decile lift %.2fx",
        metrics["roc_auc"],
        metrics["benchmark_roc_auc"],
        metrics["top_decile_lift"],
    )
    return model


def open_leads(tables: FunnelTables) -> pd.DataFrame:
    """Leads still in play: not converted and created within the conversion window."""
    features = lead_features(tables)
    cutoff = tables.as_of - pd.Timedelta(days=CONVERSION_WINDOW_DAYS)
    is_open = ~features["converted"].astype(bool) & (features["created_on"] > cutoff)
    return features[is_open]
