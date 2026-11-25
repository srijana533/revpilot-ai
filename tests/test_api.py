from fastapi.testclient import TestClient
from sqlalchemy import Engine

from revpilot.data.seed import seed_database
from revpilot.data.synthetic import SyntheticDataset


def test_health_reports_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"


def test_overview_on_empty_database(client: TestClient) -> None:
    response = client.get("/api/v1/overview")
    assert response.status_code == 200
    body = response.json()
    assert body["leads"] == 0
    assert body["first_lead_on"] is None


def test_overview_matches_seeded_data(
    client: TestClient, engine: Engine, small_dataset: SyntheticDataset
) -> None:
    seed_database(engine, small_dataset)
    body = client.get("/api/v1/overview").json()

    ds = small_dataset
    assert body["companies"] == len(ds.companies)
    assert body["leads"] == len(ds.leads)
    assert body["converted_leads"] == int(ds.leads["converted"].sum())
    assert body["active_subscriptions"] == int(ds.subscriptions["churned_on"].isna().sum())
    assert abs(body["total_marketing_spend_usd"] - ds.marketing_spend["spend_usd"].sum()) < 1
