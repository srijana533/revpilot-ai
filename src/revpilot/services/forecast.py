"""Revenue forecast with honest uncertainty and a rolling backtest.

Method: damped drift on log revenue. The forecast starts from the latest month and grows
by the average month-over-month growth of the last 6 months, with the growth fading by
DAMPING each month (growth spurts don't last forever). Uncertainty comes from 1,000
bootstrap simulations: each resamples the recent growth rates (uncertain drift) and adds a
resampled monthly shock every month, so the P10-P90 band widens with the horizon.

Why not a straight trend line: both real and demo revenue start with a ramp-up phase, so
a fitted trend overshoots badly. In rolling backtests (7 origins, 3 months ahead) the trend
line had 63% error on Olist and missed its own 80% band 17 times out of 21; damped drift
had 17% error with 20 of 21 months inside the band.

Seasonality is not modelled: no dataset has two full comparable years.

Backtest: the method is refitted at several past cut-off points and scored on the 3 months
that followed each (MAPE and how often actuals fell inside the P10-P90 band).
"""

from datetime import date
from typing import Any

import numpy as np
from sqlalchemy.engine import Engine

from revpilot.services.analytics import AnalyticsError, dataset_info, monthly_series

MIN_HISTORY = 9
GROWTH_WINDOW = 6
DAMPING = 0.7
SIMULATIONS = 1_000
BACKTEST_HORIZON = 3
BACKTEST_ORIGINS = 7


def _add_months(start: date, n: int) -> date:
    year, month = divmod(start.year * 12 + start.month - 1 + n, 12)
    return date(year, month + 1, 1)


def simulate(revenue: np.ndarray, horizon: int, seed: int = 42) -> np.ndarray:
    """(SIMULATIONS x horizon) simulated future revenue from a monthly history."""
    y = np.log(np.clip(revenue, 1.0, None))
    growth = np.diff(y)[-GROWTH_WINDOW:]
    shocks = growth - growth.mean()
    rng = np.random.default_rng(seed)
    drift = rng.choice(growth, size=(SIMULATIONS, len(growth))).mean(axis=1)
    damping = DAMPING ** np.arange(1, horizon + 1)
    steps = drift[:, None] * damping[None, :] + rng.choice(shocks, size=(SIMULATIONS, horizon))
    return np.exp(y[-1] + np.cumsum(steps, axis=1))


def backtest(revenue: np.ndarray) -> dict[str, Any]:
    errors: list[float] = []
    inside = total = 0
    origins = range(
        max(MIN_HISTORY, len(revenue) - BACKTEST_ORIGINS - BACKTEST_HORIZON + 1),
        len(revenue) - BACKTEST_HORIZON + 1,
    )
    for origin in origins:
        actual = revenue[origin : origin + BACKTEST_HORIZON]
        p10, p50, p90 = np.percentile(simulate(revenue[:origin], len(actual)), [10, 50, 90], axis=0)
        errors += list(np.abs(p50 - actual) / np.clip(actual, 1.0, None))
        inside += int(np.sum((actual >= p10) & (actual <= p90)))
        total += len(actual)
    return {
        "origins": len(origins),
        "horizon_months": BACKTEST_HORIZON,
        "mape": round(float(np.mean(errors)), 4) if errors else None,
        "months_inside_band": inside,
        "months_tested": total,
        "coverage": round(inside / total, 3) if total else None,
    }


def revenue_forecast(engine: Engine, dataset: str, months: int = 6) -> dict[str, Any]:
    if not 1 <= months <= 24:
        raise AnalyticsError("months must be between 1 and 24")
    info = dataset_info(engine, dataset)
    history = monthly_series(engine, dataset)
    if len(history) < MIN_HISTORY:
        raise AnalyticsError(f"Need at least {MIN_HISTORY} months of revenue history")

    revenue = np.array([r["revenue"] for r in history], dtype=float)
    p10, p50, p90 = np.percentile(simulate(revenue, months), [10, 50, 90], axis=0)
    last = date.fromisoformat(history[-1]["month"])
    growth = np.diff(np.log(np.clip(revenue, 1.0, None)))[-GROWTH_WINDOW:]
    return {
        "dataset": dataset,
        "currency": info["currency"],
        "revenue_label": info["labels"].get("revenue", "Revenue"),
        "historical": [{"month": r["month"], "revenue": r["revenue"]} for r in history],
        "forecast": [
            {
                "month": _add_months(last, i + 1).isoformat(),
                "p10": round(float(p10[i]), 2),
                "p50": round(float(p50[i]), 2),
                "p90": round(float(p90[i]), 2),
            }
            for i in range(months)
        ],
        "recent_monthly_growth": round(float(np.exp(growth.mean()) - 1), 4),
        "backtest": backtest(revenue),
        "is_projection": True,
        "method": (
            f"Damped drift: recent {GROWTH_WINDOW}-month average growth, fading by "
            f"{1 - DAMPING:.0%} a month, with {SIMULATIONS:,} bootstrap simulations for the "
            "P10-P90 range. No seasonality."
        ),
    }
