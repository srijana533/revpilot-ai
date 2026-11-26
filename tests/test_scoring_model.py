"""Tests for the generic ScoringModel in ml/scoring.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from revpilot.ml.scoring import FeatureSpec, ScoringModel, TrainingResult, grade
from revpilot.ml.scoring import train as scoring_train


def _synthetic_frame(n: int = 400, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Small synthetic frame for testing the scoring model."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "cat_col": rng.choice(["A", "B", "C"], size=n),
            "num_col": rng.uniform(0, 100, size=n),
        }
    )
    # Outcome correlated with features
    logit = (frame["cat_col"] == "A").astype(float) + frame["num_col"] / 100
    prob = 1 / (1 + np.exp(-logit + 1))
    y = pd.Series((rng.uniform(size=n) < prob).astype(int), name="target")
    return frame, y


SPEC = FeatureSpec(
    categorical=("cat_col",),
    numeric=("num_col",),
)


@pytest.fixture(scope="module")
def trained_result() -> TrainingResult:
    frame, y = _synthetic_frame()
    return scoring_train(frame, y, SPEC, task="test", validation="cv")


def test_score_returns_valid_range(trained_result: TrainingResult) -> None:
    frame, _ = _synthetic_frame(100, seed=99)
    scored = trained_result.model.score(frame)
    assert scored["probability"].between(0, 1).all()
    assert scored["score"].between(0, 100).all()
    assert set(scored["grade"]).issubset({"A", "B", "C", "D"})


def test_explanation_additivity(trained_result: TrainingResult) -> None:
    frame, _ = _synthetic_frame(50, seed=7)
    model = trained_result.model
    probs = model.predict_proba(frame)
    explanations = model.explain(frame, top=100)
    for p, reasons in zip(probs, explanations, strict=True):
        total = sum(r.impact for r in reasons)
        expected = 100 * (p - model.baseline_probability)
        assert total == pytest.approx(expected, abs=0.1)


def test_save_load_roundtrip(trained_result: TrainingResult, tmp_path: Path) -> None:
    path = tmp_path / "test_model.joblib"
    trained_result.model.save(path)
    loaded = ScoringModel.load(path)
    frame, _ = _synthetic_frame(50, seed=5)
    orig_preds = trained_result.model.predict_proba(frame)
    loaded_preds = loaded.predict_proba(frame)
    assert np.allclose(orig_preds, loaded_preds)


@pytest.mark.parametrize(
    ("score", "expected"),
    [(80.0, "A"), (60.0, "B"), (40.0, "C"), (0.0, "D"), (100.0, "A"), (59.9, "C")],
)
def test_grade_thresholds(score: float, expected: str) -> None:
    assert grade(score) == expected


def test_metrics_contain_roc_auc(trained_result: TrainingResult) -> None:
    assert "roc_auc" in trained_result.model.metrics
    assert trained_result.model.metrics["roc_auc"] > 0.5
