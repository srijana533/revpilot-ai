from datetime import date

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from revpilot.analytics.metrics import DashboardFilters, channel_benchmarks, compute_dashboard
from revpilot.data.tables import FunnelTables


def tiny_tables() -> FunnelTables:
    """Hand-built two-month dataset with numbers that are easy to check by hand.

    January: 4 leads (2 Paid Search, 2 Referral), 2 convert in January. Spend 1,000.
    February: 2 leads, none convert. The Paid Search customer churns in February.
    """
    companies = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6], "name": list("ABCDEF")})
    leads = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "company_id": [1, 2, 3, 4, 5, 6],
            "channel": [
                "Paid Search",
                "Paid Search",
                "Referral",
                "Referral",
                "Paid Search",
                "Referral",
            ],
            "created_on": [date(2025, 1, d) for d in (2, 5, 8, 9)]
            + [date(2025, 2, 3), date(2025, 2, 4)],
            "converted": [True, False, True, False, False, False],
            "converted_on": [date(2025, 1, 10), None, date(2025, 1, 20), None, None, None],
        }
    )
    subscriptions = pd.DataFrame(
        {
            "id": [1, 2],
            "company_id": [1, 3],
            "lead_id": [1, 3],
            "plan": ["Growth", "Starter"],
            "mrr_usd": [1_000.0, 200.0],
            "started_on": [date(2025, 1, 10), date(2025, 1, 20)],
            "churned_on": [date(2025, 2, 15), None],
        }
    )
    spend = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "month": [date(2025, 1, 1), date(2025, 1, 1), date(2025, 2, 1), date(2025, 2, 1)],
            "channel": ["Paid Search", "Referral", "Paid Search", "Referral"],
            "spend_usd": [800.0, 200.0, 500.0, 100.0],
        }
    )
    return FunnelTables(companies, leads, subscriptions, spend)


def test_kpis_match_hand_calculation() -> None:
    filters = DashboardFilters(start=pd.Timestamp("2025-01-01"), end=pd.Timestamp("2025-02-28"))
    k = compute_dashboard(tiny_tables(), filters)["kpis"]
    assert k["leads"] == 6
    assert k["new_customers"] == 2
    assert k["marketing_spend_usd"] == 1_600
    assert k["cac_usd"] == 800
    assert k["conversion_rate"] == pytest.approx(2 / 6, abs=1e-4)
    # Jan: 0 active at start (skipped). Feb: 2 active at start, 1 churned -> 50%.
    assert k["monthly_churn_rate"] == 0.5
    assert k["active_customers"] == 1
    assert k["mrr_usd"] == 200
    assert k["arpa_usd"] == 200
    assert k["ltv_usd"] == pytest.approx(200 * 0.8 / 0.5)  # 320
    assert k["ltv_to_cac"] == pytest.approx(320 / 800)
    assert k["roi"] == pytest.approx((2 * 320 - 1_600) / 1_600, abs=1e-4)
    assert k["revenue_growth"] is None  # no MRR before the period
    assert k["payback_months"] == pytest.approx(800 / 160, abs=0.1)


def test_monthly_series() -> None:
    filters = DashboardFilters(start=pd.Timestamp("2025-01-01"), end=pd.Timestamp("2025-02-28"))
    jan, feb = compute_dashboard(tiny_tables(), filters)["monthly"]
    assert (jan["new_customers"], jan["mrr_usd"], jan["cac_usd"]) == (2, 1_200, 500)
    assert (feb["churned_customers"], feb["mrr_usd"], feb["churn_rate"]) == (1, 200, 0.5)
    assert feb["cac_usd"] is None  # spend but no new customers


def test_channel_filter_and_breakdown() -> None:
    filters = DashboardFilters(
        start=pd.Timestamp("2025-01-01"), end=pd.Timestamp("2025-02-28"), channels=("Referral",)
    )
    result = compute_dashboard(tiny_tables(), filters)
    assert result["kpis"]["new_customers"] == 1
    assert result["kpis"]["cac_usd"] == 300
    # Referral had no churn, so LTV falls back to the overall churn rate instead of infinity.
    assert result["kpis"]["ltv_usd"] == pytest.approx(200 * 0.8 / 0.5)
    assert [row["channel"] for row in result["by_channel"]] == ["Referral"]


def test_realistic_unit_economics(small_dataset: FunnelTables) -> None:
    rows = {r["channel"]: r for r in channel_benchmarks(small_dataset)}
    assert rows["Referral"]["cac_usd"] < rows["Events"]["cac_usd"]
    for row in rows.values():
        assert 0.3 < row["ltv_to_cac"] < 60


def test_dashboard_endpoint_defaults_to_last_12_months(scoring_client: TestClient) -> None:
    body = scoring_client.get("/api/v1/metrics/dashboard").json()
    assert len(body["monthly"]) == 12
    assert body["filters"]["end"] == "2025-12-31"
    assert len(body["by_channel"]) == 6


def test_dashboard_endpoint_filters(scoring_client: TestClient) -> None:
    response = scoring_client.get(
        "/api/v1/metrics/dashboard",
        params={
            "start": "2025-04",
            "end": "2025-06",
            "channels": ["Referral", "Events"],
            "gross_margin": 0.7,
        },
    )
    body = response.json()
    assert len(body["monthly"]) == 3
    assert body["filters"]["channels"] == ["Referral", "Events"]
    assert body["filters"]["gross_margin"] == 0.7


@pytest.mark.parametrize(
    "params",
    [{"start": "2025-13"}, {"start": "2025-06", "end": "2025-01"}, {"channels": ["TV"]}],
)
def test_dashboard_endpoint_rejects_bad_filters(scoring_client: TestClient, params: dict) -> None:  # type: ignore[type-arg]
    assert scoring_client.get("/api/v1/metrics/dashboard", params=params).status_code == 422
