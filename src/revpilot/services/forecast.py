"""Revenue forecast using Monte Carlo on actual monthly data."""

from datetime import date, timedelta
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.engine import Engine

from revpilot.config import Settings
from revpilot.db.models import GTMMonthly


def revenue_forecast(
    engine: Engine,
    settings: Settings,
    dataset: str,
    months: int = 6,
) -> dict[str, Any]:
    """Monte Carlo revenue forecast. Returns P10/P50/P90 per future month."""
    # Query last 12 months of gtm_monthly
    stmt = (
        select(GTMMonthly.month, GTMMonthly.revenue)
        .where(GTMMonthly.dataset == dataset)
        .order_by(GTMMonthly.month.desc())
        .limit(12)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).all()

    if not rows:
        return {"error": "No monthly data found for this dataset"}

    # Reverse to chronological order
    rows = list(reversed(rows))

    if len(rows) < 6:
        return {"error": "Need at least 6 months of history"}

    historical = [
        {
            "month": r.month.isoformat() if hasattr(r.month, "isoformat") else str(r.month),
            "revenue": float(r.revenue),
        }
        for r in rows
    ]

    revenues = np.array([float(r.revenue) for r in rows], dtype=float)
    # Avoid log(0)
    revenues_safe = np.where(revenues > 0, revenues, 1.0)
    log_rev = np.log(revenues_safe)
    n = len(log_rev)

    # Fit linear trend on log(revenue)
    t = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(t, log_rev, 1)

    # Residuals from trend
    trend = intercept + slope * t
    residuals = log_rev - trend

    # Monthly seasonal adjustment: deviation from trend for each calendar month
    months_arr = [
        int(str(r.month)[:7].split("-")[1]) if hasattr(r.month, "isoformat") else 1
        for r in rows
    ]
    seasonal: dict[int, list[float]] = {}
    for i, m in enumerate(months_arr):
        seasonal.setdefault(m, []).append(float(residuals[i]))
    seasonal_adj = {m: np.mean(v) for m, v in seasonal.items()}

    # Run 500 Monte Carlo simulations
    n_sims = 500
    rng = np.random.default_rng(42)
    last_t = n - 1
    last_month_dt = rows[-1].month if hasattr(rows[-1].month, "isoformat") else date.fromisoformat(str(rows[-1].month))

    forecast = []
    for step in range(1, months + 1):
        t_future = last_t + step
        future_date = (last_month_dt.replace(day=1) + timedelta(days=32 * step)).replace(day=1)
        future_calendar_month = future_date.month
        adj = seasonal_adj.get(future_calendar_month, 0.0)

        base_log = intercept + slope * t_future + adj
        # Sample residuals with replacement
        sampled_residuals = rng.choice(residuals, size=n_sims, replace=True)
        sim_log = base_log + sampled_residuals
        sim_rev = np.exp(sim_log)

        p10 = float(np.percentile(sim_rev, 10))
        p50 = float(np.percentile(sim_rev, 50))
        p90 = float(np.percentile(sim_rev, 90))

        forecast.append(
            {
                "month": future_date.isoformat(),
                "p10": round(max(p10, 0), 2),
                "p50": round(max(p50, 0), 2),
                "p90": round(max(p90, 0), 2),
                "is_estimate": True,
            }
        )

    return {
        "dataset": dataset,
        "historical": historical,
        "forecast": forecast,
        "method": (
            f"Linear trend fitted on log(revenue) over {n} months; "
            f"500 Monte Carlo simulations sampling from historical residuals."
        ),
    }
