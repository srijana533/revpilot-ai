import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from revpilot.data.tables import FunnelTables
from revpilot.ml.features import customer_table, engagement_score
from revpilot.ml.segmentation import (
    SEGMENT_PLAYBOOK,
    ValidationError,
    segment_customers,
    validate_customers,
)


@pytest.fixture(scope="module")
def customers(small_dataset: FunnelTables) -> pd.DataFrame:
    return customer_table(small_dataset)


def test_customer_table_has_upload_format(
    customers: pd.DataFrame, small_dataset: FunnelTables
) -> None:
    assert len(customers) == len(small_dataset.companies)
    buyers = set(small_dataset.subscriptions["company_id"])
    has_purchases = customers.loc[customers["previous_purchases_usd"] > 0, "customer_id"]
    assert set(has_purchases) == buyers
    assert customers["engagement_score"].between(0, 100).all()


def test_engagement_score_rewards_trials(small_dataset: FunnelTables) -> None:
    leads = small_dataset.leads
    scores = engagement_score(leads)
    assert scores[leads["trial_started"]].mean() > scores[~leads["trial_started"]].mean() + 20


def test_validation_accepts_aliases_and_levels() -> None:
    raw = pd.DataFrame(
        {
            "Company": [f"C{i}" for i in range(30)],
            "Customer Industry": ["Software"] * 30,
            "Company Size": [10] * 30,
            "Revenue": [1e6] * 30,
            "Location": ["India"] * 30,
            "Previous Purchases": [100] * 30,
            "Engagement Level": ["High", "medium", "LOW"] * 10,
        }
    )
    report = validate_customers(raw)
    assert report.dropped_rows == 0
    assert set(report.data["engagement_score"]) == {20.0, 50.0, 80.0}
    assert report.data["company_name"].iloc[0] == "C0"


def test_validation_reports_bad_rows_without_failing(customers: pd.DataFrame) -> None:
    raw = customers.head(50).astype(object).copy()
    raw.loc[3, "employee_count"] = "lots"
    raw.loc[7, "annual_revenue_usd"] = -5
    raw.loc[9, "engagement_score"] = 150
    report = validate_customers(raw)
    assert report.dropped_rows == 3
    assert len(report.data) == 47
    joined = " ".join(report.warnings)
    assert "Row 5: employee_count is not a number" in joined  # row 3 + header + 1-based
    assert "annual_revenue_usd is negative" in joined
    assert "between 0 and 100" in joined


def test_validation_rejects_missing_columns(customers: pd.DataFrame) -> None:
    with pytest.raises(ValidationError, match="previous_purchases_usd"):
        validate_customers(customers.drop(columns=["previous_purchases_usd"]))


def test_validation_rejects_too_few_rows(customers: pd.DataFrame) -> None:
    with pytest.raises(ValidationError, match="at least 20"):
        validate_customers(customers.head(5))


def test_segmentation_finds_named_business_segments(customers: pd.DataFrame) -> None:
    result = segment_customers(validate_customers(customers).data)
    assert 3 <= result.k <= 6
    assert result.k == max(result.silhouette_by_k, key=result.silhouette_by_k.get)
    names = set(result.segments["segment"])
    assert "High-value customers" in names
    assert any(n.startswith("Likely to convert") for n in names)
    assert result.segments["segment"].is_unique
    assert result.segments["customers"].sum() == len(customers)
    assert np.isclose(result.segments["share"].sum(), 1)
    # High-value customers hold most of the revenue.
    top = result.segments.set_index("segment").loc["High-value customers"]
    assert top["purchase_share"] > 0.5


def test_segmentation_is_deterministic(customers: pd.DataFrame) -> None:
    data = validate_customers(customers).data
    first = segment_customers(data, k=4).assignments["segment"]
    second = segment_customers(data, k=4).assignments["segment"]
    assert first.equals(second)


def test_segmentation_keeps_a_rare_cluster_in_the_evaluation_sample(
    customers: pd.DataFrame,
) -> None:
    data = validate_customers(customers).data.iloc[[0] * 2_500].reset_index(drop=True)
    sampled = set(np.random.default_rng(42).choice(len(data), size=2_000, replace=False))
    outlier = next(index for index in data.index if index not in sampled)
    data.loc[outlier, "previous_purchases_usd"] = 1_000_000_000

    result = segment_customers(data, k=2)

    assert sorted(result.segments["customers"]) == [1, 2_499]
    assert len(result.assignments) == len(data)


@pytest.mark.parametrize("k", [3, 5, 7, 8])
def test_every_segment_has_a_playbook_and_unique_name(customers: pd.DataFrame, k: int) -> None:
    result = segment_customers(validate_customers(customers).data, k=k)
    assert result.segments["segment"].is_unique
    assert (
        result.segments["recommended_action"].isin([v[1] for v in SEGMENT_PLAYBOOK.values()]).all()
    )


def test_upload_endpoint(client: TestClient, customers: pd.DataFrame) -> None:
    csv = customers.to_csv(index=False).encode()
    response = client.post(
        "/api/v1/segmentation/upload",
        files={"file": ("customers.csv", io.BytesIO(csv), "text/csv")},
        params={"k": 4},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["k"] == 4
    assert body["rows_used"] == len(customers)
    assert len(body["assignments"]) == len(customers)
    assert {"segment", "customer_id"} <= set(body["assignments"][0])


def test_upload_endpoint_returns_readable_errors(client: TestClient) -> None:
    csv = b"name,revenue\nAcme,100\n"
    response = client.post(
        "/api/v1/segmentation/upload", files={"file": ("bad.csv", io.BytesIO(csv), "text/csv")}
    )
    assert response.status_code == 422
    assert "Missing required column" in response.json()["detail"]["errors"][0]


def test_database_segmentation_and_sample(scoring_client: TestClient) -> None:
    response = scoring_client.post("/api/v1/segmentation/database")
    assert response.status_code == 200
    assert response.json()["source"] == "database"

    sample = scoring_client.get("/api/v1/segmentation/sample.csv")
    assert sample.status_code == 200
    assert sample.headers["content-type"].startswith("text/csv")
    assert sample.text.startswith("customer_id,company_name,industry")


def test_endpoints_explain_empty_database(client: TestClient) -> None:
    response = client.post("/api/v1/segmentation/database")
    assert response.status_code == 409
    assert "revpilot-seed" in response.json()["detail"]
