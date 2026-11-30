import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from revpilot.services.analytics import AnalyticsError
from revpilot.services.forecast import backtest, revenue_forecast, simulate


def test_forecast_bands_are_ordered_and_widen(demo_engine: Engine) -> None:
    f = revenue_forecast(demo_engine, "demo", 6)
    assert len(f["forecast"]) == 6
    for row in f["forecast"]:
        assert row["p10"] <= row["p50"] <= row["p90"]
    widths = [r["p90"] - r["p10"] for r in f["forecast"]]
    assert widths[-1] > widths[0]
    assert f["is_projection"] is True
    assert f["backtest"]["months_tested"] > 0


def test_flat_history_forecasts_flat() -> None:
    sims = simulate(np.full(12, 1000.0) * (1 + 0.01 * np.sin(np.arange(12))), 3)
    assert np.median(sims[:, -1]) == pytest.approx(1000, rel=0.05)


def test_backtest_scores_a_steady_series_well() -> None:
    series = 1000 * 1.03 ** np.arange(20)
    result = backtest(series)
    assert result["mape"] < 0.05


def test_too_little_history(olist_engine: Engine) -> None:
    with pytest.raises(AnalyticsError, match="at least 9 months"):
        revenue_forecast(olist_engine, "olist", 3)


def test_forecast_endpoint_errors_are_422(app, olist_engine: Engine) -> None:  # type: ignore[no-untyped-def]
    with TestClient(app) as client:
        assert client.get("/api/v1/forecast", params={"dataset": "olist"}).status_code == 422
        assert (
            client.get("/api/v1/forecast", params={"dataset": "olist", "months": 99}).status_code
            == 422
        )
