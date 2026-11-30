"""Lead and churn models trained through services.models, served by /api/v1/scoring."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, func, select
from tests.realdata import make_telco

from revpilot.config import Settings
from revpilot.db.models import EntityScore, TelcoCustomer
from revpilot.ml.scoring import ScoringModel
from revpilot.services.models import retention_actions, risk_band


@pytest.fixture
def scoring_api(app, scored_engine: Engine):  # type: ignore[no-untyped-def]
    with TestClient(app) as client:
        yield client


def test_models_saved_and_scores_stored(scored_engine: Engine, test_settings: Settings) -> None:
    assert test_settings.model_path("leads", "xeducation").exists()
    assert test_settings.model_path("churn", "telco").exists()
    with scored_engine.connect() as conn:
        churn_rows = conn.execute(
            select(func.count()).select_from(EntityScore).where(EntityScore.module == "churn")
        ).scalar_one()
        current = conn.execute(
            select(func.count()).select_from(TelcoCustomer).where(TelcoCustomer.churned.is_(False))
        ).scalar_one()
    assert churn_rows == current  # only customers who can still be saved


def test_models_learn_the_planted_signal(test_settings: Settings, scored_engine: Engine) -> None:
    churn = ScoringModel.load(test_settings.model_path("churn", "telco"))
    leads = ScoringModel.load(test_settings.model_path("leads", "xeducation"))
    assert churn.metrics["roc_auc"] > 0.7 and leads.metrics["roc_auc"] > 0.65
    assert churn.metrics["validation"] == "5-fold stratified cross-validation"


@pytest.mark.parametrize(("p", "band"), [(0.9, "H"), (0.5, "H"), (0.3, "M"), (0.1, "L")])
def test_risk_bands(p: float, band: str) -> None:
    assert risk_band(p) == band


def test_retention_action_lowers_risk_for_month_to_month(
    test_settings: Settings, scored_engine: Engine
) -> None:
    model = ScoringModel.load(test_settings.model_path("churn", "telco"))
    frame = make_telco(50, seed=9)
    frame = frame[frame["contract"] == "Month-to-month"].copy()
    actions = retention_actions(model, frame, model.predict_proba(frame))
    assert all(
        a["risk_after"] <= p + 1e-9
        for a, p in zip(actions, model.predict_proba(frame), strict=True)
    )
    assert any(a["action"] == "Offer a discounted 1-year contract" for a in actions)


def test_model_and_entities_endpoints(scoring_api: TestClient) -> None:
    info = scoring_api.get("/api/v1/scoring/churn/model").json()
    assert info["dataset"] == "telco" and info["input_schema"]
    page = scoring_api.get(
        "/api/v1/scoring/churn/entities", params={"grades": ["H"], "limit": 5}
    ).json()
    assert all(i["grade"] == "H" for i in page["items"])
    probs = [i["probability"] for i in page["items"]]
    assert probs == sorted(probs, reverse=True)
    assert "action" in page["items"][0]["attributes"]
    drivers = scoring_api.get("/api/v1/scoring/churn/drivers").json()["drivers"]
    assert drivers and drivers[0]["revenue_at_risk"] >= drivers[-1]["revenue_at_risk"]


def test_score_new_rows(scoring_api: TestClient) -> None:
    schema = scoring_api.get("/api/v1/scoring/churn/model").json()["input_schema"]
    row = {f["name"]: (f["options"][0] if f["type"] == "category" else 12) for f in schema}
    row["contract"] = "Month-to-month"
    out = scoring_api.post("/api/v1/scoring/churn/score", json={"rows": [row]}).json()["results"][0]
    assert 0 <= out["probability"] <= 1 and out["grade"] in "HML"
    assert "risk_after" in out["recommended_action"]

    lead_schema = scoring_api.get("/api/v1/scoring/leads/model").json()["input_schema"]
    lead = {f["name"]: (f["options"][0] if f["type"] == "category" else 2) for f in lead_schema}
    res = scoring_api.post("/api/v1/scoring/leads/score", json={"rows": [lead]}).json()["results"][
        0
    ]
    assert res["grade"] in "ABCD"
    assert res["reasons"] and {"label", "value", "impact"} <= set(res["reasons"][0])


def test_score_validation(scoring_api: TestClient) -> None:
    assert (
        scoring_api.post(
            "/api/v1/scoring/churn/score", json={"rows": [{"contract": "One year"}]}
        ).status_code
        == 422
    )
    assert scoring_api.post("/api/v1/scoring/churn/score", json={"rows": []}).status_code == 422


def test_missing_model_is_503(client: TestClient) -> None:
    response = client.get("/api/v1/scoring/leads/model")
    assert response.status_code == 503
    assert "revpilot-ingest" in response.json()["detail"]
