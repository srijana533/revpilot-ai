"""Database schema.

The four tables model a B2B SaaS funnel:

    companies ──< leads ──< subscriptions
    marketing_spend (monthly budget per acquisition channel)

A company enters the funnel as a lead through one acquisition channel. Leads that
convert become paying subscriptions, which may later churn. Marketing spend per
channel and month lets us compute CAC, ROI and payback.

Types are kept portable (no Postgres-only types) so tests can run on SQLite.
"""

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    Numeric,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Explicit constraint names make Alembic migrations deterministic across databases.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

# Money stored as NUMERIC for exactness; returned to Python as float for pandas.
Money = Numeric(14, 2, asdecimal=False)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Company(Base):
    __tablename__ = "companies"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    industry: Mapped[str] = mapped_column(String(50), index=True)
    employee_count: Mapped[int] = mapped_column(Integer)
    size_band: Mapped[str] = mapped_column(String(20), index=True)
    annual_revenue_usd: Mapped[float] = mapped_column(Money)
    country: Mapped[str] = mapped_column(String(60))
    region: Mapped[str] = mapped_column(String(10), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    leads: Mapped[list["Lead"]] = relationship(back_populates="company")

    __table_args__ = (CheckConstraint("employee_count > 0", name="employee_count_positive"),)


class Lead(Base):
    __tablename__ = "leads"

    id: Mapped[int] = mapped_column(primary_key=True)
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    channel: Mapped[str] = mapped_column(String(30), index=True)
    created_on: Mapped[date] = mapped_column(Date, index=True)

    # Engagement signals collected before the buying decision.
    website_visits: Mapped[int] = mapped_column(Integer, default=0)
    email_opens: Mapped[int] = mapped_column(Integer, default=0)
    content_downloads: Mapped[int] = mapped_column(Integer, default=0)
    demo_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    trial_started: Mapped[bool] = mapped_column(Boolean, default=False)

    # Outcome. A lead with converted=False may still be open if it is recent.
    converted: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    converted_on: Mapped[date | None] = mapped_column(Date)

    company: Mapped[Company] = relationship(back_populates="leads")
    subscription: Mapped["Subscription | None"] = relationship(back_populates="lead")

    __table_args__ = (
        CheckConstraint(
            "(converted AND converted_on IS NOT NULL) OR (NOT converted AND converted_on IS NULL)",
            name="conversion_date_consistent",
        ),
    )


class Subscription(Base):
    __tablename__ = "subscriptions"

    id: Mapped[int] = mapped_column(primary_key=True)
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    lead_id: Mapped[int] = mapped_column(ForeignKey("leads.id", ondelete="CASCADE"), unique=True)
    plan: Mapped[str] = mapped_column(String(20), index=True)
    mrr_usd: Mapped[float] = mapped_column(Money)
    started_on: Mapped[date] = mapped_column(Date, index=True)
    churned_on: Mapped[date | None] = mapped_column(Date)

    lead: Mapped[Lead] = relationship(back_populates="subscription")

    __table_args__ = (
        CheckConstraint("mrr_usd >= 0", name="mrr_non_negative"),
        CheckConstraint("churned_on IS NULL OR churned_on >= started_on", name="churn_after_start"),
    )


class AIReport(Base):
    """Every generated AI report, for history, caching and cost tracking."""

    __tablename__ = "ai_reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(30), index=True)  # market_research | gtm_strategy
    title: Mapped[str] = mapped_column(String(200))
    cache_key: Mapped[str] = mapped_column(String(64), index=True)  # sha256 of kind+input+model
    input: Mapped[dict[str, Any]] = mapped_column(JSON)
    output: Mapped[dict[str, Any]] = mapped_column(JSON)
    sources: Mapped[list[dict[str, str]]] = mapped_column(JSON, default=list)
    warnings: Mapped[list[str]] = mapped_column(JSON, default=list)
    model: Mapped[str] = mapped_column(String(60))
    grounded: Mapped[bool] = mapped_column(Boolean, default=False)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )


# --- Dataset registry and canonical GTM tables ---------------------------------
#
# Every analytics module reads canonical tables keyed by `dataset`, so the same code
# serves real data (Olist) and the synthetic demo. Heavy aggregation happens once at
# ingest into the *_monthly summary tables; requests only run small SQL queries.


class DatasetRecord(Base):
    """One row per loaded dataset, with provenance and data-quality notes."""

    __tablename__ = "datasets"

    key: Mapped[str] = mapped_column(String(30), primary_key=True)
    modules: Mapped[list[str]] = mapped_column(JSON)  # funnel | leads | churn
    kind: Mapped[str] = mapped_column(String(10))  # real | synthetic
    title: Mapped[str] = mapped_column(String(200))
    source_url: Mapped[str] = mapped_column(String(300))
    license: Mapped[str] = mapped_column(String(100))
    currency: Mapped[str] = mapped_column(String(3))
    rows: Mapped[dict[str, int]] = mapped_column(JSON, default=dict)
    quality_notes: Mapped[list[str]] = mapped_column(JSON, default=list)
    periods: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    loaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class GTMLead(Base):
    """A lead entering the sales funnel (Olist MQL or demo lead)."""

    __tablename__ = "gtm_leads"

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset: Mapped[str] = mapped_column(String(30), index=True)
    external_id: Mapped[str] = mapped_column(String(64))
    channel: Mapped[str] = mapped_column(String(40), index=True)
    created_on: Mapped[date] = mapped_column(Date)
    created_month: Mapped[date] = mapped_column(Date, index=True)
    converted: Mapped[bool] = mapped_column(Boolean, default=False)
    converted_on: Mapped[date | None] = mapped_column(Date)
    converted_month: Mapped[date | None] = mapped_column(Date, index=True)
    days_to_convert: Mapped[int | None] = mapped_column(Integer)
    account_id: Mapped[str | None] = mapped_column(String(64), index=True)
    # Olist only knows these for won deals, so they describe customers, not leads.
    segment: Mapped[str | None] = mapped_column(String(60))
    lead_type: Mapped[str | None] = mapped_column(String(40))
    owner_id: Mapped[str | None] = mapped_column(String(64))

    __table_args__ = (UniqueConstraint("dataset", "external_id", name="dataset_external_id"),)


class GTMAccountMonth(Base):
    """Revenue per paying account per month (Olist seller GMV or demo MRR)."""

    __tablename__ = "gtm_account_months"

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset: Mapped[str] = mapped_column(String(30), index=True)
    account_id: Mapped[str] = mapped_column(String(64), index=True)
    month: Mapped[date] = mapped_column(Date, index=True)
    revenue: Mapped[float] = mapped_column(Money)
    orders: Mapped[int] = mapped_column(Integer, default=0)

    __table_args__ = (
        UniqueConstraint("dataset", "account_id", "month", name="dataset_account_month"),
    )


class GTMMonthly(Base):
    """Precomputed monthly summary per dataset (the dashboard's main source)."""

    __tablename__ = "gtm_monthly"

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset: Mapped[str] = mapped_column(String(30), index=True)
    month: Mapped[date] = mapped_column(Date)
    revenue: Mapped[float] = mapped_column(Money, default=0)
    orders: Mapped[int] = mapped_column(Integer, default=0)
    active_accounts: Mapped[int] = mapped_column(Integer, default=0)
    new_accounts: Mapped[int] = mapped_column(Integer, default=0)
    # None for the last months, where inactivity can't be confirmed yet.
    churned_accounts: Mapped[int | None] = mapped_column(Integer)
    buyers: Mapped[int | None] = mapped_column(Integer)
    avg_review_score: Mapped[float | None] = mapped_column(Numeric(4, 2, asdecimal=False))
    late_delivery_rate: Mapped[float | None] = mapped_column(Numeric(5, 4, asdecimal=False))

    __table_args__ = (UniqueConstraint("dataset", "month", name="dataset_month"),)


class GTMSegmentMonthly(Base):
    """Revenue per segment (Olist product category / demo industry) per month."""

    __tablename__ = "gtm_segment_monthly"

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset: Mapped[str] = mapped_column(String(30), index=True)
    month: Mapped[date] = mapped_column(Date)
    segment: Mapped[str] = mapped_column(String(60))
    revenue: Mapped[float] = mapped_column(Money)
    orders: Mapped[int] = mapped_column(Integer)

    __table_args__ = (
        UniqueConstraint("dataset", "month", "segment", name="dataset_month_segment"),
    )


class GTMSpend(Base):
    """Recorded marketing spend per channel and month (only the synthetic demo has it).

    Real datasets have no spend; their spend is estimated from editable assumptions at
    query time and is never stored here.
    """

    __tablename__ = "gtm_spend"

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset: Mapped[str] = mapped_column(String(30), index=True)
    month: Mapped[date] = mapped_column(Date)
    channel: Mapped[str] = mapped_column(String(40))
    spend: Mapped[float] = mapped_column(Money)

    __table_args__ = (
        UniqueConstraint("dataset", "month", "channel", name="dataset_month_channel"),
    )


class OlistSale(Base):
    """Olist order items (fact table): one row per item sold on the marketplace."""

    __tablename__ = "olist_sales"

    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[str] = mapped_column(String(32), index=True)
    order_item_id: Mapped[int] = mapped_column(Integer)
    seller_id: Mapped[str] = mapped_column(String(32), index=True)
    customer_unique_id: Mapped[str] = mapped_column(String(32))
    customer_state: Mapped[str] = mapped_column(String(2))
    seller_state: Mapped[str] = mapped_column(String(2))
    category: Mapped[str] = mapped_column(String(60))
    status: Mapped[str] = mapped_column(String(20))
    purchased_on: Mapped[date] = mapped_column(Date)
    month: Mapped[date] = mapped_column(Date, index=True)
    price: Mapped[float] = mapped_column(Money)
    freight: Mapped[float] = mapped_column(Money)
    review_score: Mapped[int | None] = mapped_column(Integer)
    delivered_late: Mapped[bool | None] = mapped_column(Boolean)


class XEducationLead(Base):
    """X Education leads (lead scoring). Leaky sales-recorded columns are not stored."""

    __tablename__ = "xed_leads"

    id: Mapped[int] = mapped_column(primary_key=True)
    prospect_id: Mapped[str] = mapped_column(String(40), unique=True)
    lead_number: Mapped[int] = mapped_column(Integer)
    lead_origin: Mapped[str] = mapped_column(String(40))
    lead_source: Mapped[str] = mapped_column(String(40))
    do_not_email: Mapped[bool] = mapped_column(Boolean)
    total_visits: Mapped[float] = mapped_column(Numeric(8, 2, asdecimal=False))
    time_on_site_seconds: Mapped[float] = mapped_column(Numeric(10, 2, asdecimal=False))
    page_views_per_visit: Mapped[float] = mapped_column(Numeric(8, 2, asdecimal=False))
    specialization: Mapped[str] = mapped_column(String(60))
    occupation: Mapped[str] = mapped_column(String(40))
    city: Mapped[str] = mapped_column(String(40))
    free_copy: Mapped[bool] = mapped_column(Boolean)
    converted: Mapped[bool] = mapped_column(Boolean)


class TelcoCustomer(Base):
    """IBM Telco customers (churn)."""

    __tablename__ = "telco_customers"

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[str] = mapped_column(String(20), unique=True)
    gender: Mapped[str] = mapped_column(String(10))
    senior_citizen: Mapped[bool] = mapped_column(Boolean)
    partner: Mapped[str] = mapped_column(String(3))
    dependents: Mapped[str] = mapped_column(String(3))
    tenure_months: Mapped[int] = mapped_column(Integer)
    phone_service: Mapped[str] = mapped_column(String(3))
    multiple_lines: Mapped[str] = mapped_column(String(20))
    internet_service: Mapped[str] = mapped_column(String(20))
    online_security: Mapped[str] = mapped_column(String(20))
    online_backup: Mapped[str] = mapped_column(String(20))
    device_protection: Mapped[str] = mapped_column(String(20))
    tech_support: Mapped[str] = mapped_column(String(20))
    streaming_tv: Mapped[str] = mapped_column(String(20))
    streaming_movies: Mapped[str] = mapped_column(String(20))
    contract: Mapped[str] = mapped_column(String(20))
    paperless_billing: Mapped[str] = mapped_column(String(3))
    payment_method: Mapped[str] = mapped_column(String(40))
    monthly_charges: Mapped[float] = mapped_column(Money)
    total_charges: Mapped[float] = mapped_column(Money)
    churned: Mapped[bool] = mapped_column(Boolean, index=True)


class EntityScore(Base):
    """Precomputed model output per lead or customer, so lists are plain SQL queries."""

    __tablename__ = "entity_scores"

    id: Mapped[int] = mapped_column(primary_key=True)
    module: Mapped[str] = mapped_column(String(10))  # leads | churn
    dataset: Mapped[str] = mapped_column(String(30))
    entity_id: Mapped[str] = mapped_column(String(64))
    label: Mapped[str] = mapped_column(String(200))
    probability: Mapped[float] = mapped_column(Numeric(6, 5, asdecimal=False))
    score: Mapped[float] = mapped_column(Numeric(5, 1, asdecimal=False))
    grade: Mapped[str] = mapped_column(String(1))
    reasons: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    attributes: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    monthly_value: Mapped[float | None] = mapped_column(Money)
    # Known outcome for backtest rows (scored out-of-sample); None for open entities.
    outcome: Mapped[bool | None] = mapped_column(Boolean)
    split: Mapped[str] = mapped_column(String(10))  # backtest | open

    __table_args__ = (
        UniqueConstraint("module", "dataset", "entity_id", name="module_dataset_entity"),
    )


class Assumption(Base):
    """User overrides of estimation assumptions; defaults live in code."""

    __tablename__ = "assumptions"

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset: Mapped[str] = mapped_column(String(30))
    key: Mapped[str] = mapped_column(String(60))
    value: Mapped[float] = mapped_column(Numeric(14, 4, asdecimal=False))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (UniqueConstraint("dataset", "key", name="dataset_key"),)


class MarketingSpend(Base):
    __tablename__ = "marketing_spend"

    id: Mapped[int] = mapped_column(primary_key=True)
    month: Mapped[date] = mapped_column(Date, index=True)  # first day of the month
    channel: Mapped[str] = mapped_column(String(30), index=True)
    spend_usd: Mapped[float] = mapped_column(Money)

    __table_args__ = (
        UniqueConstraint("month", "channel", name="month_channel"),
        CheckConstraint("spend_usd >= 0", name="spend_non_negative"),
    )
