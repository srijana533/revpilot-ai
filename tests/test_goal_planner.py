"""Growth Goal Planner and planning currencies.

Numbers are checked by hand against the hand-built Olist funnel (tests/realdata.py):
paid_search 100 leads / 20 conversions (20%), cost per lead 150; organic_search 50 leads /
5 conversions (10%), cost per lead 60; value per conversion 480 for both; one month of
history; average 14.2 days to convert (2-week lag).

With a 10,000 budget and the 50% share cap each channel gets 5,000:
leads = 5,000/150 + 5,000/60 = 116.67, customers = 33.33 x 0.2 + 83.33 x 0.1 = 15.0.
"""

from datetime import date

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import Engine

from revpilot.ai.analyst import build_tools
from revpilot.ai.marketing import GrowthGoal, build_evidence, goal_plan
from revpilot.api.deps import llm_client_dep
from revpilot.services.analytics import AnalyticsError
from revpilot.services.currency import FX, CurrencyError, rates_table, reference_rate
from revpilot.services.planner import GoalRequest, plan_goal
from tests.factories import FakeLLM, marketing_plan

BASE = {
    "dataset": "olist",
    "budget": 10_000,
    "target_customers": 30,
    "horizon_weeks": 10,
    "start_date": "2026-12-01",
}


def plan(engine: Engine, **changes: object) -> dict:
    return plan_goal(engine, GoalRequest(**{**BASE, **changes}))


# --- Currency ------------------------------------------------------------------------


def test_fx_conversion_and_labels() -> None:
    same = FX.build("BRL", None)
    assert same.rate == 1 and not same.converts
    assert same.describe()["provenance"] == "actual"

    ref = FX.build("BRL", "INR")
    assert ref.rate == pytest.approx(93.0 / 5.4984)
    assert ref.is_reference and ref.describe()["provenance"] == "assumption"
    assert ref.to_source(ref.to_plan(100.0)) == pytest.approx(100.0)

    custom = FX.build("brl", "inr", 16.0)
    assert custom.rate == 16 and not custom.is_reference
    assert custom.describe()["rate_source"] == "entered by you"
    assert custom.describe()["label"] == "1 BRL = 16.0000 INR"

    with pytest.raises(CurrencyError):
        FX.build("BRL", "XYZ")
    assert reference_rate("USD", "USD") == 1.0
    table = rates_table("INR")
    assert {c["code"]: c["rate"] for c in table["currencies"]}["INR"] == 1.0


def test_rates_endpoint(client: TestClient) -> None:
    body = client.get("/api/v1/currency/rates", params={"base": "BRL"}).json()
    assert body["base"] == "BRL" and body["provenance"] == "assumption"
    assert client.get("/api/v1/currency/rates", params={"base": "XYZ"}).status_code == 422


# --- Core calculations ---------------------------------------------------------------


def test_goal_math_matches_hand_calculation(olist_engine: Engine) -> None:
    r = plan(olist_engine)
    budgets = {c["channel"]: c["budget"] for c in r["channels"]}
    assert budgets == {"paid_search": 5_000, "organic_search": 5_000}

    real = {s["scenario"]: s for s in r["scenarios"]}["realistic"]
    assert real["leads"] == pytest.approx(116.7, abs=0.05)
    assert real["customers"] == pytest.approx(15.0, abs=0.05)
    assert real["revenue"] == pytest.approx(15 * 480, abs=1)
    assert real["cac"] == pytest.approx(10_000 / 15, abs=0.5)

    g = r["goal_math"]
    assert g["conversion_rate"] == pytest.approx(15 / 116.667, abs=1e-4)
    assert g["required_leads"] == pytest.approx(30 / (15 / 116.667), abs=0.1)  # 233.3
    assert g["max_affordable_cpl"] == pytest.approx(10_000 / 233.33, abs=0.01)
    assert g["max_affordable_cac"] == pytest.approx(10_000 / 30, abs=0.01)
    assert g["required_customers_per_week"] == 3.0

    t = r["timeline"]
    assert t["sales_cycle_days"] == pytest.approx(14.2, abs=0.05)
    assert t["sales_cycle_source"] == "actual"
    assert t["lag_weeks"] == 2 and t["lead_generation_weeks"] == 8

    # Below the target, the plan says so and offers the levers.
    assert r["verdict"]["status"] == "not_feasible"
    assert r["verdict"]["attainment"] == pytest.approx(0.5, abs=0.01)
    # Realistic budget needed: customers grow at 0.0015 per unit spent -> 20,000.
    assert real["budget_needed"] == pytest.approx(20_000, rel=1e-3)
    assert {lever["lever"] for lever in r["levers"]} >= {"budget", "target", "conversion"}
    assert r["is_projection"] is True


def test_scenarios_move_conversion_and_cost_together(olist_engine: Engine) -> None:
    s = {x["scenario"]: x for x in plan(olist_engine)["scenarios"]}
    assert s["conservative"]["customers"] == pytest.approx(15 * 0.8 / 1.2, abs=0.05)
    assert s["optimistic"]["customers"] == pytest.approx(15 * 1.2 / 0.8, abs=0.05)
    assert (
        s["conservative"]["budget_needed"]
        > s["realistic"]["budget_needed"]
        > s["optimistic"]["budget_needed"]
    )
    flat = {
        x["scenario"]: x["customers"] for x in plan(olist_engine, scenario_spread=0)["scenarios"]
    }
    assert len(set(flat.values())) == 1


@pytest.mark.parametrize(
    ("target", "status"), [(5, "feasible"), (12, "stretch"), (30, "not_feasible")]
)
def test_verdicts(olist_engine: Engine, target: int, status: str) -> None:
    # realistic 15, conservative 10, so 12 is reachable but not in the conservative case.
    assert plan(olist_engine, target_customers=target)["verdict"]["status"] == status


def test_feasible_goal_suggests_a_reserve(olist_engine: Engine) -> None:
    r = plan(olist_engine, target_customers=5)
    reserve = next(x for x in r["levers"] if x["lever"] == "reserve")
    real = {s["scenario"]: s for s in r["scenarios"]}["realistic"]
    assert reserve["value"] == pytest.approx(10_000 - real["budget_needed"], abs=1)


def test_planning_in_another_currency_converts_consistently(olist_engine: Engine) -> None:
    native = plan(olist_engine)
    inr = plan(olist_engine, budget=160_000, currency="INR", fx_rate=16.0)
    assert inr["currency"] == "INR" and inr["fx"]["converted"]
    n = {s["scenario"]: s for s in native["scenarios"]}["realistic"]
    i = {s["scenario"]: s for s in inr["scenarios"]}["realistic"]
    assert i["customers"] == pytest.approx(n["customers"], abs=0.01)
    assert i["revenue"] == pytest.approx(n["revenue"] * 16, rel=1e-6)
    assert inr["goal_math"]["planned_cpl"] == pytest.approx(
        native["goal_math"]["planned_cpl"] * 16,
        abs=0.1,  # outputs are rounded to cents
    )
    assert any(a["name"] == "Exchange rate" for a in inr["assumptions"])
    assert any(r["risk"] == "Costs converted from another market" for r in inr["risks"])
    # The reference rate is used when no rate is given.
    ref = plan(olist_engine, budget=160_000, currency="INR")
    assert ref["fx"]["rate"] == pytest.approx(reference_rate("BRL", "INR"), rel=1e-5)


def test_user_inputs_override_the_benchmark(olist_engine: Engine) -> None:
    r = plan(olist_engine, conversion_rate=0.2, revenue_per_customer=1_000)
    real = {s["scenario"]: s for s in r["scenarios"]}["realistic"]
    assert r["goal_math"]["conversion_rate"] == pytest.approx(0.2, abs=1e-4)
    assert real["customers"] == pytest.approx(116.67 * 0.2, abs=0.05)
    assert real["revenue"] == pytest.approx(116.667 * 0.2 * 1_000, abs=1)
    provenance = {a["name"]: a["provenance"] for a in r["assumptions"]}
    assert provenance["Conversion rate (lead to customer)"] == "input"
    assert provenance["Revenue per customer"] == "input"

    cheaper = plan(olist_engine, cpl_overrides={"organic_search": 30})
    leads = {c["channel"]: c["leads"] for c in cheaper["channels"]}
    assert leads["organic_search"] == pytest.approx(5_000 / 30, abs=0.1)
    with pytest.raises(AnalyticsError):
        plan(olist_engine, cpl_overrides={"billboards": 10})


def test_weekly_targets_add_up(olist_engine: Engine) -> None:
    r = plan(olist_engine)
    weeks = r["weekly"]
    assert len(weeks) == 10
    assert sum(w["spend"] for w in weeks) == pytest.approx(10_000, abs=0.1)
    assert all(w["spend"] == 0 for w in weeks[8:])  # last 2 weeks only close leads
    assert weeks[0]["target_customers"] == 0 and weeks[2]["target_customers"] > 0
    assert weeks[-1]["cumulative_target_customers"] == pytest.approx(30, abs=0.2)
    assert weeks[-1]["cumulative_projected_customers"] == pytest.approx(15, abs=0.2)
    assert weeks[0]["week_start"] == "2026-12-01" and weeks[1]["week_start"] == "2026-12-08"


def test_roadmap_phases_follow_the_deadline(olist_engine: Engine) -> None:
    r = plan(olist_engine)  # 70 days
    phases = {p["phase"]: p for p in r["roadmap"]}
    assert list(phases) == ["Days 1-30", "Days 31-60", "Days 61-90"]
    assert all(p["status"] == "in_plan" for p in phases.values())
    assert any("Deadline" in m for m in phases["Days 61-90"]["milestones"])
    assert any("Stop buying new leads after week 8" in a for a in phases["Days 31-60"]["actions"])

    short = plan(olist_engine, horizon_weeks=4)
    assert [p["status"] for p in short["roadmap"]] == [
        "in_plan",
        "after_deadline",
        "after_deadline",
    ]
    long = plan(olist_engine, horizon_weeks=20)
    assert long["roadmap"][-1]["phase"] == "Days 91-140"
    # 13 weeks = 91 days: the extra day belongs to the last phase, not a phase of its own.
    quarter = plan(olist_engine, horizon_weeks=13)
    assert [p["phase"] for p in quarter["roadmap"]] == ["Days 1-30", "Days 31-60", "Days 61-91"]
    assert quarter["roadmap"][0]["milestones"][0].startswith("By day 28:")


def test_reference_rate_sent_back_by_the_ui_stays_labelled_as_reference() -> None:
    rounded = round(reference_rate("BRL", "INR"), 6)
    assert FX.build("BRL", "INR", rounded).describe()["rate_source"].startswith("European")


def test_sales_cycle_longer_than_deadline_blocks_the_goal(olist_engine: Engine) -> None:
    r = plan(olist_engine, horizon_weeks=3, sales_cycle_days=30)
    assert r["verdict"]["status"] == "not_feasible"
    assert "longer than the" in r["verdict"]["headline"]
    assert all(s["customers"] == 0 for s in r["scenarios"])
    assert r["levers"][0]["lever"] == "deadline"


def test_scale_limits_and_risks(olist_engine: Engine) -> None:
    # Proven scale: 2x (100 + 50 leads a month) over 8 weeks -> about 92 customers.
    r = plan(olist_engine, budget=1_000_000, target_customers=200)
    assert r["goal_math"]["proven_scale_customers"] == pytest.approx(92.3, abs=0.5)
    assert r["verdict"]["status"] == "stretch"  # budget is enough, volume isn't proven
    risks = {x["risk"] for x in r["risks"]}
    assert "Beyond proven channel scale" in risks
    assert "Customers cost more than they are worth" in risks  # CAC above 480
    assert any(x["lever"] == "deadline" for x in r["levers"])
    assert [x["level"] for x in r["risks"]] == sorted(
        (x["level"] for x in r["risks"]), key=["high", "medium", "low"].index
    )


def test_deadline_and_validation() -> None:
    req = GoalRequest(
        dataset="olist",
        budget=1,
        target_customers=1,
        start_date=date(2026, 12, 1),
        deadline=date(2027, 3, 2),
    )
    assert req.weeks == 13
    with pytest.raises(ValidationError):
        GoalRequest(dataset="olist", budget=1, target_customers=1)  # no deadline
    with pytest.raises(ValidationError):
        GoalRequest(dataset="telco", budget=1, target_customers=1, horizon_weeks=4)
    with pytest.raises(ValidationError):
        GoalRequest(**{**BASE, "deadline": "2026-12-05", "horizon_weeks": None})  # < 2 weeks
    with pytest.raises(ValidationError):
        GoalRequest(**{**BASE, "cpl_overrides": {"paid_search": 0}})


def test_excluding_every_channel_is_an_error(olist_engine: Engine) -> None:
    with pytest.raises(AnalyticsError):
        plan(olist_engine, exclude=["paid_search", "organic_search"])


def test_undated_dataset_has_no_scale_limits(scored_engine: Engine) -> None:
    r = plan_goal(
        scored_engine,
        GoalRequest(dataset="xeducation", budget=500_000, target_customers=500, horizon_weeks=13),
    )
    assert r["currency"] == "INR" and not r["fx"]["converted"]
    assert r["timeline"]["sales_cycle_source"] == "assumption"
    assert r["goal_math"]["proven_scale_customers"] is None
    risks = {x["risk"] for x in r["risks"]}
    assert {"Sales cycle unknown", "Channel limits unknown"} <= risks
    assert round(sum(c["budget"] for c in r["channels"]), 2) == 500_000


# --- API ------------------------------------------------------------------------------


def test_goal_endpoint(app: FastAPI, olist_engine: Engine) -> None:
    with TestClient(app) as client:
        ok = client.post("/api/v1/planner/goal", json=BASE)
        assert ok.status_code == 200, ok.text
        assert ok.json()["verdict"]["status"] == "not_feasible"
        assert client.post("/api/v1/planner/goal", json={**BASE, "budget": 0}).status_code == 422
        bad_cur = client.post("/api/v1/planner/goal", json={**BASE, "currency": "XYZ"})
        assert bad_cur.status_code == 422 and "Unsupported currency" in bad_cur.json()["detail"]
        missing = {k: v for k, v in BASE.items() if k != "horizon_weeks"}
        assert client.post("/api/v1/planner/goal", json=missing).status_code == 422
        # Existing endpoints are unchanged.
        budget = client.post(
            "/api/v1/decisions/budget", json={"dataset": "olist", "monthly_budget": 10_000}
        )
        assert budget.status_code == 200


# --- Integration with the AI modules --------------------------------------------------


def test_analyst_tool_runs_the_planner(olist_engine: Engine) -> None:
    specs, funcs = build_tools(olist_engine)
    assert "plan_growth_goal" in {s.name for s in specs}
    out = funcs["plan_growth_goal"](
        dataset="olist", budget=160_000, target_customers=30, weeks=10, currency="INR", fx_rate=16
    )
    assert out["currency"] == "INR" and out["fx"]["converted"]
    assert out["verdict"]["status"] in {"feasible", "stretch", "not_feasible"}
    assert out["channels"] and all("why" in c for c in out["channels"])
    assert {s["label"] for s in out["scenarios"]} == {"Conservative", "Realistic", "Optimistic"}


def test_goal_facts_are_added_to_the_marketing_evidence(olist_engine: Engine) -> None:
    goal = goal_plan(
        olist_engine,
        "olist",
        GrowthGoal(target_customers=30, horizon_weeks=10, total_budget=10_000),
    )
    facts, allocation, _ = build_evidence(olist_engine, "olist", 5_000, goal)
    texts = [f["text"] for f in facts.items]
    assert texts[0].startswith("Growth goal: 30 new customers in 10 weeks")
    assert facts.items[0]["kind"] == "input"
    assert any(t.startswith("Goal verdict: Not feasible") for t in texts)
    assert any("Budget needed for the target" in t for t in texts)
    assert allocation["monthly_budget"] == 5_000  # the optimizer still sets the split
    without, _, _ = build_evidence(olist_engine, "olist", 5_000)
    assert len(without.items) < len(facts.items)


def test_marketing_plan_with_goal_stores_the_goal(app: FastAPI, olist_engine: Engine) -> None:
    llm = FakeLLM(outputs=[marketing_plan(channel="paid_search", evidence=["F1"])])
    app.dependency_overrides[llm_client_dep] = lambda: llm
    request = {
        "dataset": "olist",
        "product_description": "A marketplace that lets small shops sell on big e-commerce sites.",
        "target_audience": "Small retailers",
        "monthly_budget": 5_000,
        "growth_goal": {"target_customers": 30, "horizon_weeks": 10, "total_budget": 10_000},
    }
    with TestClient(app) as client:
        body = client.post("/api/v1/marketing/plans", json=request).json()
        assert body["output"]["goal"]["verdict"]["status"] == "not_feasible"
        assert "Growth goal: 30 new customers" in str(llm.calls[0]["prompt"])
        # Same request again: served from cache, no second AI call.
        assert client.post("/api/v1/marketing/plans", json=request).json()["cached"] is True
        assert len(llm.calls) == 1
        # Without a goal the output has no goal section.
        plain = client.post("/api/v1/marketing/evidence", json={**request, "growth_goal": None})
        assert not plain.json()["facts"][0]["text"].startswith("Growth goal")
