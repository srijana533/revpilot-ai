"""Synthetic B2B SaaS funnel data with known, learnable patterns.

No public dataset combines firmographics, engagement, conversions, subscriptions and
marketing spend, so we simulate one. The simulation is deliberately structured so
later modules have real signal to find:

* Each lead has a hidden "buying intent". Intent drives the observable engagement
  signals (visits, email opens, downloads, demo requests, trials).
* Conversion probability depends on engagement, industry fit and company size, plus
  noise so no model can be perfect.
* Acquisition channels differ in lead quality and cost, so CAC and ROI vary by channel.
* Churn depends on plan and engagement, so LTV varies by segment.
* Lead volume grows month over month, so revenue growth is visible.

Everything is driven by one seed, so the same arguments always produce the same data.
"""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from faker import Faker


@dataclass(frozen=True)
class ChannelProfile:
    share: float  # fraction of all leads
    cost_per_lead: float  # USD
    intent_shift: float  # how much more (or less) motivated these leads are


CHANNELS: dict[str, ChannelProfile] = {
    "Paid Search": ChannelProfile(share=0.25, cost_per_lead=120, intent_shift=0.2),
    "Paid Social": ChannelProfile(share=0.20, cost_per_lead=70, intent_shift=-0.4),
    "Organic/SEO": ChannelProfile(share=0.20, cost_per_lead=35, intent_shift=0.0),
    "Outbound": ChannelProfile(share=0.15, cost_per_lead=150, intent_shift=-0.2),
    "Referral": ChannelProfile(share=0.08, cost_per_lead=40, intent_shift=0.8),
    "Events": ChannelProfile(share=0.12, cost_per_lead=250, intent_shift=0.4),
}


@dataclass(frozen=True)
class IndustryProfile:
    share: float
    fit: float  # effect on conversion log-odds for an AI productivity product
    revenue_per_employee: float  # USD


INDUSTRIES: dict[str, IndustryProfile] = {
    "Software": IndustryProfile(0.22, 0.6, 250_000),
    "Fintech": IndustryProfile(0.10, 0.4, 300_000),
    "Marketing Agency": IndustryProfile(0.12, 0.5, 150_000),
    "E-commerce": IndustryProfile(0.14, 0.2, 200_000),
    "Healthcare": IndustryProfile(0.11, -0.2, 180_000),
    "Education": IndustryProfile(0.09, -0.3, 90_000),
    "Manufacturing": IndustryProfile(0.12, -0.5, 220_000),
    "Logistics": IndustryProfile(0.10, -0.3, 160_000),
}

# (upper employee bound inclusive, label, effect on conversion log-odds)
# Mid-market converts best: micro companies lack budget, enterprises buy slowly.
SIZE_BANDS: list[tuple[int, str, float]] = [
    (10, "1-10", -0.6),
    (50, "11-50", 0.1),
    (200, "51-200", 0.4),
    (1000, "201-1000", 0.2),
    (10**9, "1000+", -0.3),
]

COUNTRIES: dict[str, tuple[str, float]] = {
    "United States": ("NA", 0.38),
    "Canada": ("NA", 0.06),
    "United Kingdom": ("EMEA", 0.11),
    "Germany": ("EMEA", 0.08),
    "France": ("EMEA", 0.05),
    "Netherlands": ("EMEA", 0.04),
    "India": ("APAC", 0.12),
    "Australia": ("APAC", 0.06),
    "Singapore": ("APAC", 0.04),
    "Brazil": ("LATAM", 0.06),
}

# Plan mix by size band: (Starter, Growth, Enterprise) probabilities.
PLAN_MIX: dict[str, tuple[float, float, float]] = {
    "1-10": (0.90, 0.10, 0.00),
    "11-50": (0.75, 0.25, 0.00),
    "51-200": (0.20, 0.70, 0.10),
    "201-1000": (0.00, 0.50, 0.50),
    "1000+": (0.00, 0.15, 0.85),
}
PLANS = ("Starter", "Growth", "Enterprise")
PLAN_BASE_MRR = {"Starter": 249.0, "Growth": 1_200.0, "Enterprise": 6_000.0}
PLAN_MONTHLY_CHURN = {"Starter": 0.045, "Growth": 0.022, "Enterprise": 0.010}

DAYS_PER_MONTH = 30.44


@dataclass(frozen=True)
class SyntheticDataset:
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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _weights(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr / arr.sum()


def _month_starts(end_date: date, months: int) -> list[date]:
    first_of_end = end_date.replace(day=1)
    starts = []
    for offset in range(months - 1, -1, -1):
        year, month = divmod(first_of_end.year * 12 + first_of_end.month - 1 - offset, 12)
        starts.append(date(year, month + 1, 1))
    return starts


def _days_in_month(start: date) -> int:
    next_month = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
    return (next_month - start).days


def generate(
    n_leads: int = 5_000,
    months: int = 24,
    end_date: date = date(2025, 12, 31),
    seed: int = 42,
    monthly_growth: float = 0.04,
) -> SyntheticDataset:
    """Generate one lead per company over `months` months ending on `end_date`."""
    if n_leads <= 0:
        raise ValueError("n_leads must be positive")
    if months <= 0:
        raise ValueError("months must be positive")

    rng = np.random.default_rng(seed)
    fake = Faker()
    fake.seed_instance(seed)

    # --- Companies -------------------------------------------------------------
    industry_names = list(INDUSTRIES)
    industry = rng.choice(
        industry_names, size=n_leads, p=_weights([INDUSTRIES[i].share for i in industry_names])
    )

    employees = np.clip(np.round(np.exp(rng.normal(np.log(60), 1.4, n_leads))), 1, 20_000).astype(
        int
    )
    band_bounds = np.array([bound for bound, _, _ in SIZE_BANDS])
    band_idx = np.searchsorted(band_bounds, employees, side="left")
    size_band = np.array([SIZE_BANDS[i][1] for i in band_idx])
    size_effect = np.array([SIZE_BANDS[i][2] for i in band_idx])

    rev_per_emp = np.array([INDUSTRIES[i].revenue_per_employee for i in industry])
    revenue = np.round(employees * rev_per_emp * rng.lognormal(0, 0.35, n_leads), -3)

    country_names = list(COUNTRIES)
    country = rng.choice(
        country_names, size=n_leads, p=_weights([COUNTRIES[c][1] for c in country_names])
    )
    region = np.array([COUNTRIES[c][0] for c in country])

    # --- Lead timing and channel -----------------------------------------------
    month_starts = _month_starts(end_date, months)
    month_weights = _weights([1 + monthly_growth * m for m in range(months)])
    month_idx = rng.choice(months, size=n_leads, p=month_weights)
    created_on = np.array(
        [
            month_starts[m] + timedelta(days=int(rng.integers(0, _days_in_month(month_starts[m]))))
            for m in month_idx
        ]
    )
    # The last month is cut at end_date when end_date is mid-month.
    created_on = np.minimum(created_on, end_date)

    channel_names = list(CHANNELS)
    channel = rng.choice(
        channel_names, size=n_leads, p=_weights([CHANNELS[c].share for c in channel_names])
    )

    # --- Engagement driven by hidden intent ------------------------------------
    intent = rng.normal(0, 1, n_leads) + np.array([CHANNELS[c].intent_shift for c in channel])
    website_visits = rng.poisson(np.exp(1.2 + 0.45 * intent))
    email_opens = rng.poisson(np.exp(1.0 + 0.35 * intent))
    content_downloads = rng.poisson(np.exp(-0.7 + 0.5 * intent))
    demo_requested = rng.random(n_leads) < _sigmoid(-1.6 + 0.9 * intent)
    trial_started = rng.random(n_leads) < _sigmoid(-1.2 + 0.7 * intent + 0.9 * demo_requested)

    # --- Conversion ------------------------------------------------------------
    industry_fit = np.array([INDUSTRIES[i].fit for i in industry])
    logit = (
        -3.9
        + 0.30 * np.log1p(website_visits)
        + 0.20 * np.log1p(email_opens)
        + 0.25 * np.minimum(content_downloads, 5)
        + 1.1 * demo_requested
        + 1.3 * trial_started
        + industry_fit
        + size_effect
        + rng.normal(0, 0.6, n_leads)  # factors no model can observe
    )
    will_convert = rng.random(n_leads) < _sigmoid(logit)
    days_to_convert = np.ceil(rng.gamma(shape=2.0, scale=18.0, size=n_leads)).astype(int)
    converted_on_all = np.array(
        [d + timedelta(days=int(k)) for d, k in zip(created_on, days_to_convert, strict=True)]
    )
    # Leads whose decision would land after end_date are still open today.
    converted = will_convert & (converted_on_all <= end_date)

    ids = np.arange(1, n_leads + 1)
    companies = pd.DataFrame(
        {
            "id": ids,
            "name": [fake.company() for _ in range(n_leads)],
            "industry": industry,
            "employee_count": employees,
            "size_band": size_band,
            "annual_revenue_usd": revenue,
            "country": country,
            "region": region,
            "created_at": pd.to_datetime(created_on).tz_localize("UTC"),
        }
    )

    leads = pd.DataFrame(
        {
            "id": ids,
            "company_id": ids,
            "channel": channel,
            "created_on": created_on,
            "website_visits": website_visits,
            "email_opens": email_opens,
            "content_downloads": content_downloads,
            "demo_requested": demo_requested,
            "trial_started": trial_started,
            "converted": converted,
            "converted_on": [
                d if c else None for d, c in zip(converted_on_all, converted, strict=True)
            ],
        }
    )

    # --- Subscriptions and churn -----------------------------------------------
    won = np.flatnonzero(converted)
    plan = np.array([rng.choice(PLANS, p=PLAN_MIX[size_band[i]]) for i in won], dtype=object)
    mrr = np.round(np.array([PLAN_BASE_MRR[p] for p in plan]) * rng.lognormal(0, 0.3, len(won)), 2)
    hazard = np.array([PLAN_MONTHLY_CHURN[p] for p in plan]) * np.exp(-0.25 * intent[won])
    hazard = np.clip(hazard, 0.002, 0.5)
    months_to_churn = rng.geometric(hazard)
    started_on = converted_on_all[won]
    churn_date = np.array(
        [
            s + timedelta(days=int(m * DAYS_PER_MONTH))
            for s, m in zip(started_on, months_to_churn, strict=True)
        ]
    )
    churned_on = [c if c <= end_date else None for c in churn_date]

    subscriptions = pd.DataFrame(
        {
            "id": np.arange(1, len(won) + 1),
            "company_id": ids[won],
            "lead_id": ids[won],
            "plan": plan,
            "mrr_usd": mrr,
            "started_on": started_on,
            "churned_on": churned_on,
        }
    )

    # --- Marketing spend: lead volume x cost per lead, with month-to-month noise --
    lead_month = np.array([month_starts[m] for m in month_idx])
    volume = (
        pd.DataFrame({"month": lead_month, "channel": channel})
        .value_counts()
        .rename("leads")
        .reset_index()
    )
    grid = pd.MultiIndex.from_product([month_starts, channel_names], names=["month", "channel"])
    volume = volume.set_index(["month", "channel"]).reindex(grid, fill_value=0).reset_index()
    cpl = volume["channel"].map(lambda c: CHANNELS[c].cost_per_lead).to_numpy()
    noise = rng.lognormal(0, 0.15, len(volume))
    # Channels keep a small baseline spend even in months with no leads.
    volume["spend_usd"] = np.round(np.maximum(volume["leads"].to_numpy(), 1) * cpl * noise, 2)
    marketing_spend = volume.drop(columns="leads")
    marketing_spend.insert(0, "id", np.arange(1, len(marketing_spend) + 1))

    return SyntheticDataset(companies, leads, subscriptions, marketing_spend)
