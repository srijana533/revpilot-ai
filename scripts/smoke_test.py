"""Post-deploy smoke test: call every non-AI endpoint of a running API and check the answers.

Usage:
    python scripts/smoke_test.py                                   # local
    python scripts/smoke_test.py --base-url https://revpilot-api.onrender.com

AI generation endpoints are not called (they cost money); only their status is checked.
Exits with code 1 if any check fails.
"""

import argparse
import sys
import time
from collections.abc import Callable
from typing import Any

import httpx

LEAD = {
    "company_name": "Smoke Test Inc",
    "industry": "Software",
    "employee_count": 120,
    "annual_revenue_usd": 30_000_000,
    "region": "NA",
    "channel": "Referral",
    "website_visits": 20,
    "email_opens": 10,
    "content_downloads": 3,
    "demo_requested": True,
    "trial_started": True,
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=120)

    checks: list[tuple[str, Callable[[], Any]]] = [
        ("health", lambda: _expect(client.get("/health"), lambda b: b["database"] == "ok")),
        ("overview", lambda: _expect(client.get("/api/v1/overview"), lambda b: b["leads"] > 0)),
        (
            "segmentation (database)",
            lambda: _expect(client.post("/api/v1/segmentation/database"), lambda b: b["k"] >= 2),
        ),
        (
            "segmentation sample CSV",
            lambda: client.get("/api/v1/segmentation/sample.csv").raise_for_status(),
        ),
        (
            "lead model",
            lambda: _expect(
                client.get("/api/v1/leads/model"), lambda b: b["metrics"]["roc_auc"] > 0.6
            ),
        ),
        (
            "open leads",
            lambda: _expect(
                client.get("/api/v1/leads/open", params={"limit": 5}), lambda b: b["leads"]
            ),
        ),
        (
            "score a lead",
            lambda: _expect(
                client.post("/api/v1/leads/score", json={"leads": [LEAD]}),
                lambda b: b["leads"][0]["grade"] in "AB",
            ),
        ),
        (
            "dashboard",
            lambda: _expect(
                client.get("/api/v1/metrics/dashboard"), lambda b: b["kpis"]["cac_usd"] > 0
            ),
        ),
        (
            "AI status",
            lambda: _expect(client.get("/api/v1/ai/status"), lambda b: "configured" in b),
        ),
        ("AI report history", lambda: client.get("/api/v1/ai/reports").raise_for_status()),
    ]
    checks += decision_checks(client)

    failures = 0
    for name, check in checks:
        started = time.perf_counter()
        try:
            check()
            print(f"PASS  {name} ({(time.perf_counter() - started) * 1000:.0f} ms)")
        except Exception as exc:  # report every failure, keep going
            failures += 1
            print(f"FAIL  {name}: {exc}")
    print(f"\n{len(checks) - failures}/{len(checks)} checks passed")
    return 1 if failures else 0


def decision_checks(client: httpx.Client) -> list[tuple[str, Callable[[], Any]]]:
    """Decision features, for whichever datasets are loaded (real data first)."""
    loaded = {d["key"] for d in client.get("/api/v1/datasets").json()}
    funnel = "olist" if "olist" in loaded else "demo"
    budget = {"dataset": funnel, "monthly_budget": 20_000}
    product = {
        **budget,
        "product_description": "A smoke-test product for small businesses.",
        "target_audience": "Small businesses",
    }
    checks: list[tuple[str, Callable[[], Any]]] = [
        (
            f"channel economics ({funnel})",
            lambda: _expect(
                client.get("/api/v1/marketing/performance", params={"dataset": funnel}),
                lambda b: b["channels"] and "provenance" in b,
            ),
        ),
        (
            f"budget optimizer ({funnel})",
            lambda: _expect(
                client.post("/api/v1/decisions/budget", json=budget),
                lambda b: abs(sum(c["budget"] for c in b["channels"]) - 20_000) < 0.01,
            ),
        ),
        (
            f"what-if ({funnel})",
            lambda: _expect(
                client.post(
                    "/api/v1/decisions/what-if", json={"dataset": funnel, "churn_reduction": 0.2}
                ),
                lambda b: b["summary"]["scenario_revenue"] > b["summary"]["baseline_revenue"],
            ),
        ),
        (
            f"forecast ({funnel})",
            lambda: _expect(
                client.get("/api/v1/forecast", params={"dataset": funnel}),
                lambda b: all(r["p10"] <= r["p50"] <= r["p90"] for r in b["forecast"]),
            ),
        ),
        (
            f"growth goal planner ({funnel}, planned in INR)",
            lambda: _expect(
                client.post(
                    "/api/v1/planner/goal",
                    json={
                        "dataset": funnel,
                        "budget": 500_000,
                        "target_customers": 50,
                        "horizon_weeks": 13,
                        "currency": "INR",
                    },
                ),
                lambda b: (
                    b["verdict"]["status"] in {"feasible", "stretch", "not_feasible"}
                    and b["fx"]["planning_currency"] == "INR"
                    and len(b["scenarios"]) == 3
                    and abs(sum(c["budget"] for c in b["channels"]) - 500_000) < 0.01
                ),
            ),
        ),
        (
            "currency rates",
            lambda: _expect(
                client.get("/api/v1/currency/rates", params={"base": "INR"}),
                lambda b: len(b["currencies"]) >= 3,
            ),
        ),
        ("action centre", lambda: client.get("/api/v1/decisions/actions").raise_for_status()),
        (
            "marketing evidence (no AI call)",
            lambda: _expect(
                client.post("/api/v1/marketing/evidence", json=product), lambda b: b["facts"]
            ),
        ),
    ]
    for module, dataset in (("churn", "telco"), ("leads", "xeducation")):
        if dataset in loaded:
            checks.append(
                (
                    f"{module} model ({dataset})",
                    lambda m=module: _expect(
                        client.get(f"/api/v1/scoring/{m}/model"),
                        lambda b: b["metrics"]["roc_auc"] > 0.7,
                    ),
                )
            )
    return checks


def _expect(response: httpx.Response, condition: Callable[[Any], Any]) -> None:
    response.raise_for_status()
    body = response.json()
    if not condition(body):
        raise AssertionError(f"unexpected response: {str(body)[:200]}")


if __name__ == "__main__":
    sys.exit(main())
