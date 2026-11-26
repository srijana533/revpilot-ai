from datetime import date

import pandas as pd
import pytest

from revpilot.data.synthetic import CHANNELS, generate
from revpilot.data.tables import FunnelTables


def test_same_seed_gives_identical_data() -> None:
    first = generate(n_leads=300, months=6, seed=7)
    second = generate(n_leads=300, months=6, seed=7)
    for name, frame in first.tables().items():
        pd.testing.assert_frame_equal(frame, second.tables()[name])


def test_different_seeds_differ() -> None:
    first = generate(n_leads=300, months=6, seed=1)
    second = generate(n_leads=300, months=6, seed=2)
    assert not first.leads.equals(second.leads)


def test_row_counts_and_keys(small_dataset: FunnelTables) -> None:
    ds = small_dataset
    assert len(ds.companies) == len(ds.leads) == 2_000
    assert ds.companies["id"].is_unique
    assert ds.leads["company_id"].isin(ds.companies["id"]).all()
    assert ds.subscriptions["lead_id"].is_unique
    assert set(ds.subscriptions["lead_id"]) == set(ds.leads.loc[ds.leads["converted"], "id"])
    assert len(ds.marketing_spend) == 12 * len(CHANNELS)


def test_dates_are_consistent(small_dataset: FunnelTables) -> None:
    ds = small_dataset
    end = date(2025, 12, 31)
    assert ds.leads["created_on"].max() <= end

    won = ds.leads[ds.leads["converted"]]
    assert (won["converted_on"] >= won["created_on"]).all()
    assert (won["converted_on"] <= end).all()
    assert ds.leads.loc[~ds.leads["converted"], "converted_on"].isna().all()

    churned = ds.subscriptions.dropna(subset=["churned_on"])
    assert (churned["churned_on"] >= churned["started_on"]).all()
    assert (churned["churned_on"] <= end).all()


def test_conversion_rate_is_realistic(small_dataset: FunnelTables) -> None:
    rate = small_dataset.leads["converted"].mean()
    assert 0.08 <= rate <= 0.30


def test_engagement_signals_predict_conversion(small_dataset: FunnelTables) -> None:
    """The patterns later modules rely on must exist in the data."""
    leads = small_dataset.leads
    by_demo = leads.groupby("demo_requested")["converted"].mean()
    assert by_demo[True] > 2 * by_demo[False]


def test_referral_beats_paid_social(small_dataset: FunnelTables) -> None:
    rates = small_dataset.leads.groupby("channel")["converted"].mean()
    assert rates["Referral"] > rates["Paid Social"]


def test_spend_is_non_negative(small_dataset: FunnelTables) -> None:
    assert (small_dataset.marketing_spend["spend_usd"] >= 0).all()


@pytest.mark.parametrize("kwargs", [{"n_leads": 0}, {"months": 0}])
def test_rejects_invalid_arguments(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        generate(**kwargs)
