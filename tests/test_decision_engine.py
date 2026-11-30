"""Budget optimizer, what-if planner and action centre."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from revpilot.services.analytics import AnalyticsError
from revpilot.services.decisions import action_centre, allocate, budget_optimizer, what_if

# --- allocate() -------------------------------------------------------------------


@pytest.mark.parametrize("budget", [1_000.0, 9_999.99, 33_333.33])
@pytest.mark.parametrize(
    ("eff", "cap"),
    [
        ([3, 2, 1], [1e9, 1e9, 1e9]),
        ([5, 4, 3, 2], [100, 100, 100, 100]),
        ([1, 1], [10, 10]),
        ([2], [50]),
    ],
)
def test_allocation_adds_up_exactly(eff: list[float], cap: list[float], budget: float) -> None:
    alloc, above = allocate(eff, cap, budget, 0.5)
    assert round(sum(alloc) * 100) == round(budget * 100)
    assert all(a >= 0 for a in alloc) and all(x >= 0 for x in above)


def test_allocation_fills_best_channel_first_within_caps() -> None:
    alloc, above = allocate([3, 2, 1], [400, 400, 400], 1_000, 0.5)
    assert alloc == [400, 400, 200]
    assert above == [0, 0, 0]


def test_allocation_respects_share_cap_and_flags_overflow() -> None:
    alloc, above = allocate([3, 2], [100, 100], 1_000, 0.5)
    assert alloc == [500, 500]  # share cap 50% each, beyond proven scale
    assert above == [400, 400]


def test_allocation_edge_cases() -> None:
    assert allocate([], [], 100, 0.5) == ([], [])
    assert allocate([1], [1e9], 100, 0.5)[0] == [100.0]  # one channel takes everything


# --- budget_optimizer ---------------------------------------------------------------


def test_optimizer_on_hand_built_data(olist_engine: Engine) -> None:
    r = budget_optimizer(olist_engine, "olist", 10_000)
    assert round(sum(c["budget"] for c in r["channels"]), 2) == 10_000
    assert all(c["budget"] <= 5_000 + 0.01 for c in r["channels"])
    # Current mix follows historical spend shares: 15,000 vs 3,000.
    current = {c["channel"]: c["current_mix_budget"] for c in r["channels"]}
    assert current["paid_search"] == pytest.approx(10_000 * 15 / 18, abs=0.01)
    # Both channels lose money at default assumptions, and the result says so.
    assert r["profitable_capacity"] == 0
    assert any("No channel pays back" in w for w in r["warnings"])
    assert r["is_projection"] is True
    for c in r["channels"]:
        p = c["projection"]
        assert p["conversions_low"] <= p["conversions"] <= p["conversions_high"]


def test_optimizer_prefers_better_channels(demo_engine: Engine) -> None:
    r = budget_optimizer(demo_engine, "demo", 60_000)
    by = {c["channel"]: c for c in r["channels"]}
    assert by["Referral"]["value_per_spend"] > by["Events"]["value_per_spend"]
    assert r["optimized"]["value"] >= r["current_mix"]["value"]
    assert r["uplift_vs_current_mix"] is not None and r["uplift_vs_current_mix"] >= 0


def test_optimizer_excludes_channels(olist_engine: Engine) -> None:
    r = budget_optimizer(olist_engine, "olist", 5_000, exclude=["organic_search"])
    assert [c["channel"] for c in r["channels"]] == ["paid_search"]
    assert r["excluded"][0]["reason"] == "Excluded by you"
    with pytest.raises(AnalyticsError):
        budget_optimizer(olist_engine, "olist", 5_000, exclude=["organic_search", "paid_search"])


def test_budget_endpoint_validates(app, olist_engine: Engine) -> None:  # type: ignore[no-untyped-def]
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/v1/decisions/budget", json={"dataset": "olist", "monthly_budget": 0}
            ).status_code
            == 422
        )
        ok = client.post(
            "/api/v1/decisions/budget", json={"dataset": "olist", "monthly_budget": 2_000}
        )
        assert ok.status_code == 200 and ok.json()["currency"] == "BRL"


# --- what_if -------------------------------------------------------------------------------


def test_what_if_without_changes_matches_baseline(demo_engine: Engine) -> None:
    r = what_if(demo_engine, "demo")
    assert r["baseline"] == r["scenario"]
    assert len(r["baseline"]) == 12


def test_what_if_churn_reduction_increases_revenue(demo_engine: Engine) -> None:
    r = what_if(demo_engine, "demo", churn_reduction=0.5, months=6)
    assert r["summary"]["scenario_revenue"] > r["summary"]["baseline_revenue"]
    assert r["inputs"]["scenario"]["monthly_churn_rate"] == pytest.approx(
        r["inputs"]["baseline"]["monthly_churn_rate"] * 0.5, abs=1e-4
    )


def test_what_if_with_budget_uses_optimizer(demo_engine: Engine) -> None:
    r = what_if(demo_engine, "demo", monthly_budget=50_000)
    assert "optimizer" in r["inputs"]["scenario"]["budget_note"]
    with pytest.raises(AnalyticsError):
        what_if(demo_engine, "demo", churn_reduction=2)


# --- action centre -------------------------------------------------------------------------------


def test_action_centre_sections(scored_engine: Engine) -> None:
    result = action_centre(scored_engine, limit=20)
    churn, leads = result["sections"]["churn"], result["sections"]["leads"]
    values = [i["expected_net_value"] for i in churn["items"]]
    assert values == sorted(values, reverse=True)
    assert all(
        i["action_type"] == ("save" if i["expected_net_value"] > 0 else "monitor")
        for i in churn["items"]
    )
    assert churn["summary"]["worth_contacting"] <= churn["total_customers"]
    probs = [i["probability"] for i in leads["items"]]
    assert probs == sorted(probs, reverse=True)
    assert leads["currency"] == "INR" and churn["currency"] == "USD"
    assert action_centre(scored_engine, "leads")["sections"].keys() == {"leads"}
