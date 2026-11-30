"""Explainable binary scoring models, shared by lead scoring and churn prediction.

A `FeatureSpec` declares the inputs; `train` fits an interpretable logistic regression
(with spline terms for non-linear numeric effects) and a gradient-boosting benchmark,
and validates them out-of-sample:

* `validation="time"`: train on older rows, test on the newest (data with dates).
* `validation="cv"`: 5-fold stratified cross-validation (snapshot data without dates).

Out-of-sample ("out-of-fold") probabilities are kept for every training row, so scores
shown for historical leads/customers were never produced by a model that saw them.

Each prediction decomposes exactly into per-feature contributions in log-odds space
(the model is additive), scaled to percentage points of probability for display.
"""

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    SplineTransformer,
    StandardScaler,
)

from revpilot import __version__

logger = logging.getLogger(__name__)

GRADES = [(80, "A"), (60, "B"), (40, "C"), (0, "D")]


def grade(score: float) -> str:
    return next(letter for threshold, letter in GRADES if score >= threshold)


@dataclass(frozen=True)
class FeatureSpec:
    categorical: tuple[str, ...] = ()
    log_numeric: tuple[str, ...] = ()  # log1p + standardise
    spline_numeric: tuple[str, ...] = ()  # log1p + cubic splines (non-linear effects)
    numeric: tuple[str, ...] = ()  # standardise only
    binary: tuple[str, ...] = ()
    labels: dict[str, str] = field(default_factory=dict)
    min_category_count: int = 20  # rarer categories are pooled as "infrequent"

    @property
    def features(self) -> list[str]:
        return [
            *self.categorical,
            *self.log_numeric,
            *self.spline_numeric,
            *self.numeric,
            *self.binary,
        ]

    def label(self, feature: str) -> str:
        return self.labels.get(feature, feature.replace("_", " ").capitalize())


def _log1p(x: Any) -> Any:
    return np.log1p(np.clip(np.asarray(x, dtype=float), 0, None))


def _as_float(x: Any) -> Any:
    return np.asarray(x, dtype=float)


def _preprocessor(spec: FeatureSpec) -> ColumnTransformer:
    parts: list[tuple[str, Any, list[str]]] = []
    if spec.categorical:
        encoder = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=spec.min_category_count,
            sparse_output=False,
        )
        parts.append(("cat", encoder, list(spec.categorical)))
    log = FunctionTransformer(_log1p, feature_names_out="one-to-one")
    if spec.log_numeric:
        parts.append(
            ("log", Pipeline([("log", log), ("scale", StandardScaler())]), list(spec.log_numeric))
        )
    if spec.spline_numeric:
        spline = Pipeline(
            [
                ("log", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
                ("spline", SplineTransformer(n_knots=5, degree=3, extrapolation="constant")),
            ]
        )
        parts.append(("spline", spline, list(spec.spline_numeric)))
    if spec.numeric:
        parts.append(("num", StandardScaler(), list(spec.numeric)))
    if spec.binary:
        parts.append(
            (
                "bin",
                FunctionTransformer(_as_float, feature_names_out="one-to-one"),
                list(spec.binary),
            )
        )
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def _sigmoid(x: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-x))


def _plain(value: Any) -> Any:
    if isinstance(value, float | np.floating):
        return round(float(value), 2)
    return value.item() if hasattr(value, "item") else value


@dataclass
class Reason:
    feature: str
    label: str
    value: Any
    impact: float  # percentage points of probability vs the average row

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "label": self.label,
            "value": self.value,
            "impact": self.impact,
        }


def _lift_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    order = np.argsort(p)
    base = y.mean()
    rows = []
    for i, idx in enumerate(np.array_split(order, bins), start=1):
        rate = float(y[idx].mean()) if len(idx) else 0.0
        rows.append(
            {
                "decile": i,
                "rows": len(idx),
                "rate": round(rate, 4),
                "avg_probability": round(float(p[idx].mean()), 4) if len(idx) else 0.0,
                "lift": round(rate / base, 2) if base else 0.0,
            }
        )
    return rows


def _gains_curve(y: np.ndarray, p: np.ndarray, points: int = 20) -> list[dict[str, float]]:
    """Share of positives captured when acting on the top x% of rows by score."""
    order = np.argsort(-p)
    captured = np.cumsum(y[order]) / max(y.sum(), 1)
    out = [{"share_contacted": 0.0, "share_captured": 0.0}]
    for k in range(1, points + 1):
        n = round(len(y) * k / points)
        out.append(
            {
                "share_contacted": round(k / points, 3),
                "share_captured": round(float(captured[n - 1]), 4),
            }
        )
    return out


def _metrics(y: np.ndarray, p: np.ndarray, p_bench: np.ndarray) -> dict[str, Any]:
    top = p >= np.quantile(p, 0.9)
    return {
        "base_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier_score": round(float(brier_score_loss(y, p)), 4),
        "top_decile_rate": round(float(y[top].mean()), 4),
        "top_decile_lift": round(float(y[top].mean() / y.mean()), 2) if y.mean() else 0.0,
        "benchmark_model": "gradient_boosting",
        "benchmark_roc_auc": round(float(roc_auc_score(y, p_bench)), 4),
        "lift_by_decile": _lift_table(y, p),
        "gains": _gains_curve(y, p),
        "calibration": [
            {"predicted": r["avg_probability"], "actual": r["rate"]} for r in _lift_table(y, p)
        ],
    }


class ScoringModel:
    """Fitted pipeline + reference distribution + explanation machinery."""

    def __init__(
        self,
        spec: FeatureSpec,
        pipeline: Pipeline,
        reference_probabilities: np.ndarray,
        metrics: dict[str, Any],
        baseline_x: np.ndarray,
        categories: dict[str, list[str]],
        numeric_ranges: dict[str, tuple[float, float]],
        task: str,
    ) -> None:
        self.spec = spec
        self.pipeline = pipeline
        self.reference_probabilities = np.sort(reference_probabilities)
        self.metrics = metrics
        self.categories = categories
        self.numeric_ranges = numeric_ranges
        self.task = task
        self.trained_at = datetime.now(UTC).isoformat(timespec="seconds")
        self.version = __version__

        pre: ColumnTransformer = pipeline.named_steps["pre"]
        clf: LogisticRegression = pipeline.named_steps["clf"]
        self._coef = clf.coef_.ravel()
        self._intercept = float(clf.intercept_[0])
        columns = list(pre.get_feature_names_out())
        self._columns = columns
        self._source = [self._source_feature(c) for c in columns]
        self._baseline_x = baseline_x
        self.baseline_probability = float(_sigmoid(self._intercept + self._coef @ baseline_x))

    def _source_feature(self, column: str) -> str:
        # Longest match first, so "tenure" doesn't swallow "tenure_months_sp_0".
        for feature in sorted(self.spec.features, key=len, reverse=True):
            if column == feature or column.startswith(feature + "_"):
                return feature
        raise ValueError(f"Unknown transformed column {column}")

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(frame[self.spec.features])[:, 1]

    def percentile(self, probabilities: np.ndarray) -> np.ndarray:
        ranks = np.searchsorted(self.reference_probabilities, probabilities, side="right")
        return np.round(100 * ranks / len(self.reference_probabilities), 1)

    def explain(
        self, frame: pd.DataFrame, top: int = 5, probabilities: np.ndarray | None = None
    ) -> list[list[Reason]]:
        """Per-row feature impacts that add up to (row probability - baseline), in points.

        `probabilities` lets callers explain out-of-fold scores: the log-odds split comes
        from the final model, scaled to the displayed probability.
        """
        X = self.pipeline.named_steps["pre"].transform(frame[self.spec.features])
        contributions = (X - self._baseline_x) * self._coef
        own = _sigmoid(self._intercept + X @ self._coef)
        shown = own if probabilities is None else probabilities
        explanations = []
        for i, row in enumerate(contributions):
            by_feature: dict[str, float] = {}
            for value, feature in zip(row, self._source, strict=True):
                by_feature[feature] = by_feature.get(feature, 0.0) + float(value)
            total = sum(by_feature.values())
            delta = 100 * (shown[i] - self.baseline_probability)
            if abs(total) > 1e-9:
                scale = delta / total
            else:
                scale = 100 * self.baseline_probability * (1 - self.baseline_probability)
            reasons = [
                Reason(f, self.spec.label(f), _plain(frame.iloc[i][f]), round(c * scale, 2))
                for f, c in by_feature.items()
            ]
            reasons.sort(key=lambda r: abs(r.impact), reverse=True)
            explanations.append(reasons[:top])
        return explanations

    def score(self, frame: pd.DataFrame, top: int = 5) -> pd.DataFrame:
        p = self.predict_proba(frame)
        scores = self.percentile(p)
        return pd.DataFrame(
            {
                "probability": np.round(p, 5),
                "score": scores,
                "grade": [grade(s) for s in scores],
                "reasons": [[r.as_dict() for r in rs] for rs in self.explain(frame, top, p)],
            },
            index=frame.index,
        )

    def counterfactual(self, frame: pd.DataFrame, changes: dict[str, Any]) -> np.ndarray:
        """Probability if `changes` were applied (associational what-if, not causal)."""
        altered = frame.copy()
        for column, value in changes.items():
            altered[column] = value
        return self.predict_proba(altered)

    def coefficients(self, top: int = 15) -> list[dict[str, Any]]:
        frame = pd.DataFrame({"column": self._columns, "coefficient": self._coef})
        frame["feature"] = [self.spec.label(s) for s in self._source]
        frame = frame.reindex(frame["coefficient"].abs().sort_values(ascending=False).index)
        return [
            {str(k): v for k, v in row.items()}
            for row in frame.head(top).round(4).to_dict("records")
        ]

    def input_schema(self) -> list[dict[str, Any]]:
        """Form fields for scoring new rows, derived from the training data."""
        fields: list[dict[str, Any]] = []
        for f in self.spec.categorical:
            fields.append(
                {
                    "name": f,
                    "label": self.spec.label(f),
                    "type": "category",
                    "options": self.categories[f],
                }
            )
        for f in (*self.spec.log_numeric, *self.spec.spline_numeric, *self.spec.numeric):
            lo, hi = self.numeric_ranges[f]
            fields.append(
                {"name": f, "label": self.spec.label(f), "type": "number", "min": lo, "max": hi}
            )
        for f in self.spec.binary:
            fields.append({"name": f, "label": self.spec.label(f), "type": "boolean"})
        return fields

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "ScoringModel":
        model = joblib.load(path)
        if not isinstance(model, ScoringModel):
            raise TypeError(f"{path} does not contain a ScoringModel")
        return model


@dataclass
class TrainingResult:
    model: ScoringModel
    oof_probabilities: pd.Series  # out-of-sample probability per training row
    test_mask: pd.Series  # rows used for the reported metrics


def _logistic(spec: FeatureSpec) -> Pipeline:
    return Pipeline(
        [("pre", _preprocessor(spec)), ("clf", LogisticRegression(C=1.0, max_iter=5_000))]
    )


def _benchmark(spec: FeatureSpec, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("pre", _preprocessor(spec)),
            (
                "clf",
                HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed),
            ),
        ]
    )


def train(
    frame: pd.DataFrame,
    y: pd.Series,
    spec: FeatureSpec,
    *,
    task: str,
    validation: Literal["time", "cv"],
    time_column: str | None = None,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> TrainingResult:
    if len(frame) < 200 or y.nunique() < 2:
        raise ValueError(
            f"Not enough rows to train (have {len(frame)}, need 200 with both outcomes)"
        )
    X = frame[spec.features]
    y_arr = y.to_numpy().astype(int)
    oof = np.full(len(frame), np.nan)
    bench = np.full(len(frame), np.nan)

    if validation == "time":
        if time_column is None:
            raise ValueError("time validation needs time_column")
        times = pd.to_datetime(frame[time_column])
        # Split on a date so no single day lands in both sets.
        split_date = times.sort_values().iloc[int(len(frame) * (1 - test_fraction))]
        test = (times >= split_date).to_numpy()
        lr = _logistic(spec).fit(X[~test], y_arr[~test])
        oof[test] = lr.predict_proba(X[test])[:, 1]
        bench[test] = (
            _benchmark(spec, seed).fit(X[~test], y_arr[~test]).predict_proba(X[test])[:, 1]
        )
        # Older rows: scored by a cross-fitted model over the training part only.
        folds = StratifiedKFold(5, shuffle=True, random_state=seed)
        train_idx = np.flatnonzero(~test)
        for fit_i, pred_i in folds.split(train_idx, y_arr[train_idx]):
            fit_rows, pred_rows = train_idx[fit_i], train_idx[pred_i]
            model = _logistic(spec).fit(X.iloc[fit_rows], y_arr[fit_rows])
            oof[pred_rows] = model.predict_proba(X.iloc[pred_rows])[:, 1]
        periods = {
            "train_period": [str(times[~test].min().date()), str(times[~test].max().date())],
            "test_period": [str(times[test].min().date()), str(times[test].max().date())],
        }
    else:
        test = np.ones(len(frame), dtype=bool)
        folds = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fit_i, pred_i in folds.split(X, y_arr):
            oof[pred_i] = (
                _logistic(spec).fit(X.iloc[fit_i], y_arr[fit_i]).predict_proba(X.iloc[pred_i])[:, 1]
            )
            bench[pred_i] = (
                _benchmark(spec, seed)
                .fit(X.iloc[fit_i], y_arr[fit_i])
                .predict_proba(X.iloc[pred_i])[:, 1]
            )
        periods = {}

    metrics = _metrics(y_arr[test], oof[test], bench[test])
    metrics.update(
        {
            "model": "logistic_regression",
            "validation": "time-based holdout"
            if validation == "time"
            else "5-fold stratified cross-validation",
            "rows": len(frame),
            "test_rows": int(test.sum()),
            **periods,
        }
    )

    # Final model on all rows, used for new predictions and explanations.
    final = _logistic(spec).fit(X, y_arr)
    transformed = final.named_steps["pre"].transform(X)
    categories = {c: sorted(map(str, frame[c].value_counts().index[:60])) for c in spec.categorical}
    ranges = {
        c: (float(frame[c].min()), float(frame[c].quantile(0.995)))
        for c in (*spec.log_numeric, *spec.spline_numeric, *spec.numeric)
    }
    model = ScoringModel(
        spec=spec,
        pipeline=final,
        reference_probabilities=final.predict_proba(X)[:, 1],
        metrics=metrics,
        baseline_x=transformed.mean(axis=0),
        categories=categories,
        numeric_ranges=ranges,
        task=task,
    )
    logger.info(
        "Trained %s model on %s rows: AUC %.3f (benchmark %.3f), %s",
        task,
        len(frame),
        metrics["roc_auc"],
        metrics["benchmark_roc_auc"],
        metrics["validation"],
    )
    return TrainingResult(
        model, pd.Series(oof, index=frame.index), pd.Series(test, index=frame.index)
    )
