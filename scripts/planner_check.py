"""Run the Growth Goal Planner on the loaded real datasets and print the key numbers.

python scripts/planner_check.py
"""

import json
import sys
from datetime import date

from sqlalchemy import create_engine

from revpilot.config import get_settings
from revpilot.services.planner import GoalRequest, plan_goal

CASES = [
    # The north-star question: INR 5 lakh, 500 customers, about 3 months.
    {"dataset": "xeducation", "budget": 500_000, "target_customers": 500, "horizon_weeks": 13},
    {
        "dataset": "olist",
        "budget": 500_000,
        "target_customers": 500,
        "horizon_weeks": 13,
        "currency": "INR",
    },
    {"dataset": "olist", "budget": 100_000, "target_customers": 50, "horizon_weeks": 13},
    {"dataset": "demo", "budget": 300_000, "target_customers": 40, "horizon_weeks": 26},
]


def main() -> int:
    engine = create_engine(get_settings().database_url)
    for case in CASES:
        r = plan_goal(engine, GoalRequest(**case, start_date=date(2026, 12, 1)))
        print("=" * 100)
        print(json.dumps(case))
        print(r["verdict"]["status"], "|", r["verdict"]["headline"])
        for reason in r["verdict"]["reasons"]:
            print("  -", reason)
        print("fx:", r["fx"]["label"], "| timeline:", r["timeline"])
        g = r["goal_math"]
        print(
            "goal:",
            {
                k: g[k]
                for k in (
                    "conversion_rate",
                    "required_leads",
                    "required_leads_per_week",
                    "max_affordable_cpl",
                    "planned_cpl",
                    "planned_cac",
                    "lead_volume_multiple",
                    "proven_scale_customers",
                    "revenue_per_customer",
                )
            },
        )
        for s in r["scenarios"]:
            print(
                f"  {s['label']:<13} customers {s['customers']:>9,.1f}  leads {s['leads']:>9,.0f}  "
                f"CAC {s['cac'] or 0:>10,.0f}  needed {s['budget_needed'] or 0:>12,.0f}"
            )
        for c in r["channels"]:
            print(
                f"  {c['role']:<10} {c['channel']:<18} {c['budget']:>11,.0f} {c['share']:>6.1%} "
                f"cust {c['customers']:>7.1f}  {c['why']}"
            )
        for lever in r["levers"]:
            print("  lever:", lever["text"])
        for risk in r["risks"]:
            print(f"  risk[{risk['level']}]: {risk['risk']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
