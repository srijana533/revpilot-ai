from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from revpilot.data.tables import FunnelTables
from revpilot.ml.lead_scoring import (
    CONVERSION_WINDOW_DAYS,
    LeadScoringModel,
    grade,
    lead_features,
    open_leads,
    train,
    training_frame,
)


def test_training_uses_only_mature_leads(small_dataset: FunnelTables) -> None:
    features = lead_features(small_dataset)
    X, y = training_frame(features, small_dataset.as_of)
    cutoff = small_dataset.as_of - pd.Timedelta(days=CONVERSION_WINDOW_DAYS)
    assert X["created_on"].max() <= cutoff
    assert X["created_on"].is_monotonic_increasing
    # Conversions after the window count as negatives.
    days = (X["converted_on"] - X["created_on"]).dt.days
    assert not y[days > CONVERSION_WINDOW_DAYS].any()


def test_model_beats_random_and_ranks_leads(trained_model: LeadScoringModel) -> None:
    m = trained_model.metrics
    assert m["roc_auc"] > 0.70
    assert m["top_decile_lift"] > 2
    rates = [row["conversion_rate"] for row in m["lift_by_decile"]]
    assert rates[-1] > rates[0]
    assert m["test_period"][0] > m["train_period"][1]  # no time leakage


def test_scores_and_grades(trained_model: LeadScoringModel, small_dataset: FunnelTables) -> None:
    leads = open_leads(small_dataset)
    scored = trained_model.score(leads)
    assert scored["score"].between(0, 100).all()
    assert scored["conversion_probability"].between(0, 1).all()
    # Score is monotonic in (unrounded) probability.
    p = np.sort(trained_model.predict_proba(leads))
    assert np.all(np.diff(trained_model.percentile(p)) >= 0)
    assert set(scored["grade"]) <= {"A", "B", "C", "D"}


@pytest.mark.parametrize(
    ("score", "expected"), [(95, "A"), (80, "A"), (79.9, "B"), (45, "C"), (3, "D")]
)
def test_grade_thresholds(score: float, expected: str) -> None:
    assert grade(score) == expected


def test_explanations_add_up_to_probability_change(
    trained_model: LeadScoringModel, small_dataset: FunnelTables
) -> None:
    leads = open_leads(small_dataset).head(25)
    probabilities = trained_model.predict_proba(leads)
    explanations = trained_model.explain(leads, top=100)
    for p, reasons in zip(probabilities, explanations, strict=True):
        total = sum(r.impact for r in reasons)
        expected = 100 * (p - trained_model.baseline_probability)
        assert total == pytest.approx(expected, abs=0.1)


def test_trial_is_a_top_positive_reason(
    trained_model: LeadScoringModel, small_dataset: FunnelTables
) -> None:
    leads = open_leads(small_dataset)
    with_trial = leads[leads["trial_started"]].head(10)
    for reasons in trained_model.explain(with_trial, top=3):
        trial = [r for r in reasons if r.feature == "trial_started"]
        assert trial and trial[0].impact > 0


def test_save_and_load(
    trained_model: LeadScoringModel, small_dataset: FunnelTables, tmp_path: Path
) -> None:
    path = tmp_path / "model.joblib"
    trained_model.save(path)
    loaded = LeadScoringModel.load(path)
    leads = open_leads(small_dataset)
    assert np.allclose(loaded.predict_proba(leads), trained_model.predict_proba(leads))


def test_training_refuses_tiny_datasets(small_dataset: FunnelTables) -> None:
    tiny = FunnelTables(
        small_dataset.companies.head(50),
        small_dataset.leads.head(50),
        small_dataset.subscriptions.iloc[0:0],
        small_dataset.marketing_spend,
    )
    with pytest.raises(ValueError, match="Not enough mature leads"):
        train(tiny)


def test_open_leads_endpoint(scoring_client: TestClient) -> None:
    response = scoring_client.get("/api/v1/leads/open", params={"limit": 20})
    assert response.status_code == 200
    leads = response.json()["leads"]
    assert 0 < len(leads) <= 20
    scores = [lead["score"] for lead in leads]
    assert scores == sorted(scores, reverse=True)
    assert leads[0]["reasons"] and leads[0]["lead_id"] is not None


def test_score_endpoint_for_new_leads(scoring_client: TestClient) -> None:
    hot = {
        "company_name": "Hot Co",
        "industry": "Software",
        "employee_count": 120,
        "annual_revenue_usd": 30_000_000,
        "region": "NA",
        "channel": "Referral",
        "website_visits": 25,
        "email_opens": 12,
        "content_downloads": 4,
        "demo_requested": True,
        "trial_started": True,
    }
    cold = {
        **hot,
        "company_name": "Cold Co",
        "industry": "Manufacturing",
        "employee_count": 3,
        "channel": "Paid Social",
        "website_visits": 0,
        "email_opens": 0,
        "content_downloads": 0,
        "demo_requested": False,
        "trial_started": False,
    }
    response = scoring_client.post("/api/v1/leads/score", json={"leads": [hot, cold]})
    assert response.status_code == 200, response.text
    hot_scored, cold_scored = response.json()["leads"]
    assert hot_scored["size_band"] == "51-200"
    assert hot_scored["score"] > 90 > 30 > cold_scored["score"]
    assert hot_scored["grade"] == "A"


def test_score_endpoint_validates_input(scoring_client: TestClient) -> None:
    response = scoring_client.post(
        "/api/v1/leads/score",
        json={
            "leads": [
                {
                    "industry": "Software",
                    "employee_count": 0,
                    "annual_revenue_usd": 1,
                    "region": "Mars",
                    "channel": "Billboards",
                }
            ]
        },
    )
    assert response.status_code == 422


def test_model_info_and_retrain(scoring_client: TestClient, app, test_settings) -> None:  # type: ignore[no-untyped-def]
    info = scoring_client.get("/api/v1/leads/model").json()
    assert info["metrics"]["roc_auc"] > 0.7
    assert info["top_coefficients"]

    from revpilot.api.deps import lead_model_dep

    app.dependency_overrides.pop(lead_model_dep, None)
    response = scoring_client.post("/api/v1/leads/model/retrain")
    assert response.status_code == 200
    assert test_settings.model_path("leads", "demo").exists()
    assert scoring_client.get("/api/v1/leads/open", params={"limit": 1}).status_code == 200


def test_missing_model_gives_helpful_error(client: TestClient, seeded_engine) -> None:  # type: ignore[no-untyped-def]
    response = client.get("/api/v1/leads/open")
    assert response.status_code == 503
    assert "revpilot-train" in response.json()["detail"]
