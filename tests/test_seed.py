import pytest
from sqlalchemy import Engine, func, select

from revpilot.data.seed import seed_database
from revpilot.data.synthetic import SyntheticDataset
from revpilot.db.models import Company, Lead, MarketingSpend, Subscription


def _count(engine: Engine, model: type) -> int:
    with engine.connect() as conn:
        return conn.execute(select(func.count()).select_from(model)).scalar_one()


def test_seed_inserts_every_table(engine: Engine, small_dataset: SyntheticDataset) -> None:
    seed_database(engine, small_dataset)
    assert _count(engine, Company) == len(small_dataset.companies)
    assert _count(engine, Lead) == len(small_dataset.leads)
    assert _count(engine, Subscription) == len(small_dataset.subscriptions)
    assert _count(engine, MarketingSpend) == len(small_dataset.marketing_spend)


def test_seed_refuses_to_overwrite_without_reset(
    engine: Engine, small_dataset: SyntheticDataset
) -> None:
    seed_database(engine, small_dataset)
    with pytest.raises(RuntimeError, match="--reset"):
        seed_database(engine, small_dataset)


def test_seed_with_reset_replaces_rows(engine: Engine, small_dataset: SyntheticDataset) -> None:
    seed_database(engine, small_dataset)
    seed_database(engine, small_dataset, reset=True)
    assert _count(engine, Company) == len(small_dataset.companies)
