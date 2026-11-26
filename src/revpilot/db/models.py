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
