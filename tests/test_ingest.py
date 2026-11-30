"""Tests for the ingest pipeline."""

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import Engine, func, select

from revpilot.db.models import GTMLead
from revpilot.ingest.canonical import build_monthly, finish_leads

# --- Canonical builders -------------------------------------------------------


def _make_account_months(n: int = 12) -> pd.DataFrame:
    """Small synthetic account-months frame."""
    months = pd.date_range("2023-01-01", periods=n, freq="MS").date
    return pd.DataFrame(
        {
            "account_id": ["acct1"] * n + ["acct2"] * n,
            "month": list(months) * 2,
            "revenue": [1000.0] * n + [500.0] * n,
            "orders": [5] * n + [3] * n,
        }
    )


def test_finish_leads_requires_all_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        finish_leads(pd.DataFrame({"external_id": ["1"], "channel": ["web"]}))


def test_finish_leads_duplicate_ids() -> None:
    base = {
        "external_id": ["1", "1"],
        "channel": ["web", "web"],
        "created_on": ["2023-01-01", "2023-02-01"],
        "converted": [False, False],
        "converted_on": [None, None],
        "account_id": [None, None],
        "segment": [None, None],
        "lead_type": [None, None],
        "owner_id": [None, None],
    }
    with pytest.raises(ValueError, match="Duplicate"):
        finish_leads(pd.DataFrame(base))


def test_finish_leads_valid() -> None:
    base = {
        "external_id": ["1", "2"],
        "channel": ["web", "email"],
        "created_on": ["2023-01-01", "2023-02-01"],
        "converted": [True, False],
        "converted_on": ["2023-02-01", None],
        "account_id": ["acct1", None],
        "segment": ["tech", None],
        "lead_type": ["inbound", None],
        "owner_id": [None, None],
    }
    out = finish_leads(pd.DataFrame(base))
    assert "created_month" in out.columns
    assert out["converted"].dtype == bool


def test_build_monthly_shape() -> None:
    am = _make_account_months(12)
    months = pd.period_range("2023-01", "2023-12", freq="M")
    result = build_monthly(am, months)
    assert len(result) == 12
    assert "revenue" in result.columns
    assert "active_accounts" in result.columns
    assert "churned_accounts" in result.columns


def test_build_monthly_new_accounts() -> None:
    am = _make_account_months(6)
    months = pd.period_range("2023-01", "2023-06", freq="M")
    result = build_monthly(am, months)
    # Both accounts start in month 1
    assert int(result.iloc[0]["new_accounts"]) == 2


# --- Dataset loaders ----------------------------------------------------------


def test_olist_loader(tmp_path: Path) -> None:
    """Olist loader raises FileNotFoundError when files are absent."""
    with pytest.raises(FileNotFoundError):
        from revpilot.ingest.olist import load

        load(tmp_path)


def test_xeducation_loader(tmp_path: Path) -> None:
    """X Education loader raises FileNotFoundError when file is absent."""
    with pytest.raises(FileNotFoundError):
        from revpilot.ingest.xeducation import load

        load(tmp_path)


def test_telco_loader(tmp_path: Path) -> None:
    """Telco loader raises FileNotFoundError when file is absent."""
    with pytest.raises(FileNotFoundError):
        from revpilot.ingest.telco import load

        load(tmp_path)


# --- ingest_all with SQLite ---------------------------------------------------


def test_ingest_all_demo_no_real_files(engine: Engine, test_settings, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """ingest_all loads demo without raw files and skips real datasets gracefully."""
    from revpilot.ingest.load import ingest_all

    # An empty raw-data folder, so the test never depends on files in ./data/raw.
    empty = test_settings.model_copy(update={"raw_data_dir": tmp_path / "no_raw"})
    results = ingest_all(engine, empty, ["demo", "olist"], download=False)
    assert results["demo"] == "loaded"
    assert results.get("olist", "").startswith("failed")

    # Demo dataset should be in DB
    with engine.connect() as conn:
        count = conn.execute(select(func.count()).select_from(GTMLead)).scalar_one()
    assert count > 0
