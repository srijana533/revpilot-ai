"""Feature engineering shared by segmentation and lead scoring."""

import numpy as np
import pandas as pd

from revpilot.data.tables import FunnelTables

DAYS_PER_MONTH = 30.44


def engagement_raw(leads: pd.DataFrame) -> pd.Series:
    """Weighted sum of engagement signals. Strong buying actions weigh most."""
    return (
        np.log1p(leads["website_visits"])
        + 0.7 * np.log1p(leads["email_opens"])
        + 0.5 * np.minimum(leads["content_downloads"], 5)
        + 1.5 * leads["demo_requested"].astype(float)
        + 2.0 * leads["trial_started"].astype(float)
    )


def engagement_score(leads: pd.DataFrame) -> pd.Series:
    """Engagement as a 0-100 percentile within this set of leads."""
    return (engagement_raw(leads).rank(pct=True) * 100).round(1)


def customer_table(tables: FunnelTables) -> pd.DataFrame:
    """One row per company in the upload format used by customer segmentation.

    `previous_purchases_usd` is revenue billed so far: MRR x months active (0 for
    prospects who never bought).
    """
    t = tables.with_timestamps()
    as_of = t.as_of

    subs = t.subscriptions.copy()
    end = subs["churned_on"].fillna(as_of)
    months_active = ((end - subs["started_on"]).dt.days / DAYS_PER_MONTH).clip(lower=1)
    subs["billed"] = (subs["mrr_usd"] * months_active).round(2)
    billed = subs.groupby("company_id")["billed"].sum()

    leads = t.leads.assign(engagement_score=engagement_score(t.leads))
    engagement = leads.groupby("company_id")["engagement_score"].max()

    companies = t.companies.set_index("id")
    table = pd.DataFrame(
        {
            "customer_id": companies.index,
            "company_name": companies["name"],
            "industry": companies["industry"],
            "employee_count": companies["employee_count"],
            "annual_revenue_usd": companies["annual_revenue_usd"],
            "country": companies["country"],
            "previous_purchases_usd": billed.reindex(companies.index, fill_value=0.0),
            "engagement_score": engagement.reindex(companies.index, fill_value=0.0),
        }
    )
    return table.reset_index(drop=True)
