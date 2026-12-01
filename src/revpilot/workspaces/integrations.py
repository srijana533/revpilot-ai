"""Provider registry and adapter contract for future OAuth-backed sync workers."""

from dataclasses import dataclass
from typing import Protocol


class ConnectorError(RuntimeError):
    """A provider reported a connection, authorization, or rate-limit error."""


@dataclass(frozen=True)
class Connector:
    key: str
    name: str
    category: str
    datasets: tuple[str, ...]


class ProviderAdapter(Protocol):
    connector: Connector

    def authorize_url(self, state: str, pkce_challenge: str) -> str: ...
    def exchange(self, code: str, pkce_verifier: str) -> dict: ...
    def refresh(self, refresh_token: str) -> dict: ...
    def fetch_page(
        self, access_token: str, cursor: str | None
    ) -> tuple[list[dict], str | None]: ...
    def disconnect(self, access_token: str) -> None: ...


CATALOG = (
    Connector("hubspot", "HubSpot", "CRM", ("leads", "customers")),
    Connector("stripe", "Stripe", "Payments", ("revenue", "subscriptions")),
    Connector("google_ads", "Google Ads", "Advertising", ("campaigns", "marketing_spend")),
    Connector("meta_ads", "Meta Ads", "Advertising", ("campaigns", "marketing_spend")),
    Connector("salesforce", "Salesforce", "CRM", ("leads", "customers")),
    Connector("google_analytics", "Google Analytics", "Analytics", ("product_usage",)),
)


def available_integrations() -> list[dict]:
    return [
        {
            "id": item.key,
            "name": item.name,
            "category": item.category,
            "datasets": item.datasets,
            "status": "awaiting_configuration",
            "last_successful_sync": None,
            "sync_history": [],
        }
        for item in CATALOG
    ]
