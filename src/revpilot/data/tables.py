"""In-memory representation of the funnel tables, shared by every analytics module."""

from dataclasses import dataclass

import pandas as pd
from sqlalchemy import Connection, Engine, select

from revpilot.db.models import Company, Lead, MarketingSpend, Subscription

DATE_COLUMNS = {
    "leads": ["created_on", "converted_on"],
    "subscriptions": ["started_on", "churned_on"],
    "marketing_spend": ["month"],
}


@dataclass(frozen=True)
class FunnelTables:
    companies: pd.DataFrame
    leads: pd.DataFrame
    subscriptions: pd.DataFrame
    marketing_spend: pd.DataFrame

    def tables(self) -> dict[str, pd.DataFrame]:
        """Tables in foreign-key order (parents first)."""
        return {
            "companies": self.companies,
            "leads": self.leads,
            "subscriptions": self.subscriptions,
            "marketing_spend": self.marketing_spend,
        }

    def with_timestamps(self) -> "FunnelTables":
        """Copy with date columns as pandas timestamps (NaT for missing), for analysis."""
        converted = {}
        for name, frame in self.tables().items():
            frame = frame.copy()
            for column in DATE_COLUMNS.get(name, []):
                frame[column] = pd.to_datetime(frame[column])
            converted[name] = frame
        return FunnelTables(**converted)

    @property
    def as_of(self) -> pd.Timestamp:
        """The "today" of the dataset: the latest date with recorded activity."""
        leads = pd.to_datetime(self.leads["created_on"])
        if leads.empty:
            raise ValueError("No leads in the dataset")
        return pd.Timestamp(leads.max())


def load_tables(bind: Engine | Connection) -> FunnelTables:
    """Read all funnel tables from the database."""
    frames = {}
    for name, model in (
        ("companies", Company),
        ("leads", Lead),
        ("subscriptions", Subscription),
        ("marketing_spend", MarketingSpend),
    ):
        frames[name] = pd.read_sql(select(model.__table__), bind)
    return FunnelTables(**frames)
