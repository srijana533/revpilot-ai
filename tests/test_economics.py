"""Channel economics against hand-calculated values (see tests/realdata.py)."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from revpilot.services.analytics import (
    AnalyticsError,
    channel_economics,
    churn_stats,
    revenue_overview,
    wilson,
)
from revpilot.services.assumptions import set_assumptions


def _by_channel(econ: dict) -> dict[str, dict]:
    return {c["channel"]: c for c in econ["channels"]}


def test_window_starts_at_reliable_funnel_month(olist_engine: Engine) -> None:
    econ = channel_economics(olist_engine, "olist")
    assert econ["window"] == {"start": "2018-01-01", "end": "2018-01-01", "months": 1}
    assert econ["totals"]["leads"] == 150  # the Dec 2017 lead is excluded


def test_churn_and_arpa_follow_definitions(olist_engine: Engine) -> None:
    s = churn_stats(olist_engine, "olist")
    # Known churn months Feb, Mar, Apr: 5 sellers lost in Mar; exposure 15 + 15 + 10.
    assert s["monthly_churn_rate"] == pytest.approx(5 / 40)
    assert s["arpa"] == pytest.approx(1000)


def test_unit_economics_match_hand_calculation(olist_engine: Engine) -> None:
    econ = channel_economics(olist_engine, "olist")
    paid, organic = _by_channel(econ)["paid_search"], _by_channel(econ)["organic_search"]

    assert (paid["leads"], paid["conversions"], paid["paying_accounts"]) == (100, 20, 10)
    assert paid["revenue"] == 60_000  # 10 sellers x 6 months x 1,000
    assert organic["revenue"] == 10_000
    assert paid["spend_source"] == "assumption"
    assert paid["spend"] == 100 * 150  # default cost per lead for paid_search
    assert paid["cac"] == 750
    # Monthly value 1,000 x 10% take rate, lifetime 1 / 0.125 = 8 months -> LTV 800.
    assert paid["ltv"] == 800
    # Few conversions per channel, so the overall activation (15 / 25) is used.
    assert paid["activation_source"] == "overall"
    assert paid["value_per_conversion"] == 480
    assert paid["ltv_to_cac"] == pytest.approx(480 / 750, abs=0.01)
    assert paid["roi"] == pytest.approx((20 * 480 - 15_000) / 15_000, abs=1e-4)
    assert paid["breakeven_cpl"] == pytest.approx(480 * 0.2)
    assert organic["cac"] == 600 and organic["breakeven_cpl"] == pytest.approx(48)


def test_assumptions_drive_estimates(olist_engine: Engine) -> None:
    set_assumptions(olist_engine, "olist", {"take_rate": 0.2, "cpl:paid_search": 50})
    paid = _by_channel(channel_economics(olist_engine, "olist"))["paid_search"]
    assert paid["ltv"] == 1600 and paid["spend"] == 5_000 and paid["cac"] == 250
    # Actuals don't move with assumptions.
    assert paid["conversions"] == 20 and paid["revenue"] == 60_000


def test_provenance_separates_actuals_from_estimates(olist_engine: Engine) -> None:
    econ = channel_economics(olist_engine, "olist")
    p = econ["provenance"]
    assert p["leads"] == p["conversions"] == p["revenue"] == "actual"
    assert p["spend"] == "assumption" and p["cac"] == "estimate" and p["ltv"] == "estimate"
    assert any("cost-per-lead" in n for n in econ["notes"])


def test_recorded_spend_is_used_when_present(demo_engine: Engine) -> None:
    econ = channel_economics(demo_engine, "demo")
    assert econ["context"]["spend_source"] == "recorded"
    assert econ["provenance"]["cac"] == "actual"
    assert all(c["cpl_assumption_key"] is None for c in econ["channels"])
    referral = _by_channel(econ)["Referral"]
    events = _by_channel(econ)["Events"]
    assert referral["cac"] < events["cac"]  # pattern built into the generator


def test_wilson_interval() -> None:
    low, high = wilson(20, 100)
    assert low < 0.2 < high and low > 0.13 and high < 0.29
    assert wilson(0, 0) == (0.0, 0.0)


def test_revenue_overview(olist_engine: Engine) -> None:
    o = revenue_overview(olist_engine, "olist")
    assert len(o["monthly"]) == 6
    assert o["kpis"]["revenue_total"] == 70_000
    assert o["kpis"]["captured_revenue_total"] == pytest.approx(7_000)
    assert o["provenance"]["captured_revenue_total"] == "estimate"


def test_unknown_or_unloaded_dataset_errors(engine: Engine) -> None:
    with pytest.raises(AnalyticsError, match="Unknown dataset"):
        channel_economics(engine, "nope")
    with pytest.raises(AnalyticsError, match="not loaded"):
        channel_economics(engine, "olist")


def test_performance_endpoint(app, olist_engine: Engine) -> None:  # type: ignore[no-untyped-def]
    with TestClient(app) as client:
        body = client.get("/api/v1/marketing/performance", params={"dataset": "olist"}).json()
        assert body["currency"] == "BRL" and len(body["channels"]) == 2
        bad = client.get("/api/v1/marketing/performance", params={"dataset": "telco"})
        assert bad.status_code == 422
        overview = client.get("/api/v1/metrics/overview", params={"dataset": "olist"})
        assert overview.status_code == 200
        assert overview.json()["kpis"]["revenue_total"] == 70_000
        assert overview.json()["operations"]["states"] == []  # no order-level sales in this fixture
