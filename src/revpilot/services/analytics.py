"""SQL-based GTM analytics — uses SQLAlchemy core queries, never loads full tables."""

from datetime import date
from typing import Any

from sqlalchemy import and_, case, func, select, text
from sqlalchemy.engine import Engine

from revpilot.db.models import EntityScore, GTMLead, GTMMonthly, GTMSegmentMonthly
from revpilot.services.assumptions import get_assumptions


def _channel_cpl(assumptions: dict[str, float], channel: str) -> float:
    """Return CPL assumption for the channel, falling back to 300."""
    key = f"cpl_{channel.lower().replace(' ', '_').replace('/', '_').replace('-', '_')}"
    return assumptions.get(key, 300.0)


def funnel_summary(
    engine: Engine,
    dataset: str,
    start: date,
    end: date,
    channel: str | None = None,
) -> list[dict[str, Any]]:
    """List of {month, channel, leads, conversions, conversion_rate}."""
    stmt = (
        select(
            GTMLead.created_month.label("month"),
            GTMLead.channel.label("channel"),
            func.count(GTMLead.id).label("leads"),
            func.sum(case((GTMLead.converted.is_(True), 1), else_=0)).label("conversions"),
        )
        .where(
            GTMLead.dataset == dataset,
            GTMLead.created_month >= start,
            GTMLead.created_month <= end,
        )
        .group_by(GTMLead.created_month, GTMLead.channel)
        .order_by(GTMLead.created_month, GTMLead.channel)
    )
    if channel:
        stmt = stmt.where(GTMLead.channel == channel)

    with engine.connect() as conn:
        rows = conn.execute(stmt).all()

    result = []
    for row in rows:
        leads = int(row.leads)
        conversions = int(row.conversions)
        result.append(
            {
                "month": row.month.isoformat() if hasattr(row.month, "isoformat") else str(row.month),
                "channel": row.channel,
                "leads": leads,
                "conversions": conversions,
                "conversion_rate": round(conversions / leads, 4) if leads else 0.0,
            }
        )
    return result


def revenue_summary(
    engine: Engine,
    dataset: str,
    start: date,
    end: date,
) -> list[dict[str, Any]]:
    """List of {month, revenue, active_accounts, new_accounts, churned_accounts, orders}."""
    stmt = (
        select(
            GTMMonthly.month,
            GTMMonthly.revenue,
            GTMMonthly.active_accounts,
            GTMMonthly.new_accounts,
            GTMMonthly.churned_accounts,
            GTMMonthly.orders,
        )
        .where(
            GTMMonthly.dataset == dataset,
            GTMMonthly.month >= start,
            GTMMonthly.month <= end,
        )
        .order_by(GTMMonthly.month)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).all()

    return [
        {
            "month": row.month.isoformat() if hasattr(row.month, "isoformat") else str(row.month),
            "revenue": float(row.revenue),
            "active_accounts": int(row.active_accounts),
            "new_accounts": int(row.new_accounts),
            "churned_accounts": int(row.churned_accounts) if row.churned_accounts is not None else None,
            "orders": int(row.orders),
        }
        for row in rows
    ]


def channel_performance(
    engine: Engine,
    dataset: str,
    start: date,
    end: date,
    channel: str | None = None,
) -> list[dict[str, Any]]:
    """Per-channel metrics including estimated spend, CAC and LTV."""
    assumptions = get_assumptions(engine, dataset)

    lead_stmt = (
        select(
            GTMLead.channel.label("channel"),
            func.count(GTMLead.id).label("leads"),
            func.sum(case((GTMLead.converted.is_(True), 1), else_=0)).label("conversions"),
        )
        .where(
            GTMLead.dataset == dataset,
            GTMLead.created_month >= start,
            GTMLead.created_month <= end,
        )
        .group_by(GTMLead.channel)
    )
    if channel:
        lead_stmt = lead_stmt.where(GTMLead.channel == channel)

    # Revenue per account for LTV (from GTMMonthly)
    rev_stmt = (
        select(
            func.sum(GTMMonthly.revenue).label("total_revenue"),
            func.sum(GTMMonthly.active_accounts).label("total_active"),
            func.count(GTMMonthly.id).label("month_count"),
        )
        .where(
            GTMMonthly.dataset == dataset,
            GTMMonthly.month >= start,
            GTMMonthly.month <= end,
        )
    )

    with engine.connect() as conn:
        lead_rows = conn.execute(lead_stmt).all()
        rev_row = conn.execute(rev_stmt).one()

    total_revenue = float(rev_row.total_revenue or 0)
    total_active = int(rev_row.total_active or 0)
    month_count = int(rev_row.month_count or 1)
    avg_active = total_active / month_count if month_count else 0
    avg_rev_per_account = total_revenue / avg_active if avg_active else 0
    base_ltv = avg_rev_per_account * 12

    # Churn rate from EntityScore for telco
    churn_rate = None
    if dataset == "telco":
        churn_stmt = select(func.avg(EntityScore.probability)).where(
            EntityScore.module == "churn",
            EntityScore.dataset == dataset,
        )
        with engine.connect() as conn:
            churn_rate = conn.execute(churn_stmt).scalar_one_or_none()

    result = []
    for row in lead_rows:
        leads = int(row.leads)
        conversions = int(row.conversions)
        conversion_rate = round(conversions / leads, 4) if leads else 0.0
        cpl = _channel_cpl(assumptions, row.channel)
        estimated_spend = round(leads * cpl, 2)
        estimated_cac = round(estimated_spend / max(conversions, 1), 2)

        if dataset == "telco" and churn_rate:
            monthly_plan = assumptions.get("monthly_plan_value_usd", 65.0)
            estimated_ltv = round(monthly_plan / max(float(churn_rate), 0.001), 2)
        else:
            estimated_ltv = round(base_ltv, 2)

        result.append(
            {
                "channel": row.channel,
                "leads": leads,
                "conversions": conversions,
                "conversion_rate": conversion_rate,
                "estimated_spend": estimated_spend,
                "estimated_cac": estimated_cac,
                "estimated_ltv": estimated_ltv,
                "is_estimate": True,
            }
        )
    result.sort(key=lambda r: r["leads"], reverse=True)
    return result


def segment_performance(
    engine: Engine,
    dataset: str,
    start: date,
    end: date,
) -> list[dict[str, Any]]:
    """List of {segment, month, revenue, orders}."""
    stmt = (
        select(
            GTMSegmentMonthly.segment,
            GTMSegmentMonthly.month,
            GTMSegmentMonthly.revenue,
            GTMSegmentMonthly.orders,
        )
        .where(
            GTMSegmentMonthly.dataset == dataset,
            GTMSegmentMonthly.month >= start,
            GTMSegmentMonthly.month <= end,
        )
        .order_by(GTMSegmentMonthly.month, GTMSegmentMonthly.segment)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).all()

    return [
        {
            "segment": row.segment,
            "month": row.month.isoformat() if hasattr(row.month, "isoformat") else str(row.month),
            "revenue": float(row.revenue),
            "orders": int(row.orders),
        }
        for row in rows
    ]


def kpis(
    engine: Engine,
    dataset: str,
    start: date,
    end: date,
) -> dict[str, Any]:
    """Single summary KPI dict for the period."""
    assumptions = get_assumptions(engine, dataset)

    rev_stmt = (
        select(
            func.sum(GTMMonthly.revenue).label("total_revenue"),
            func.avg(GTMMonthly.active_accounts).label("avg_active"),
            func.sum(GTMMonthly.churned_accounts).label("total_churned"),
            func.sum(GTMMonthly.new_accounts).label("total_new"),
            GTMMonthly.month,
        )
        .where(
            GTMMonthly.dataset == dataset,
            GTMMonthly.month >= start,
            GTMMonthly.month <= end,
        )
        .group_by(GTMMonthly.month)
        .order_by(GTMMonthly.month)
    )

    lead_stmt = (
        select(
            func.count(GTMLead.id).label("total_leads"),
            func.sum(case((GTMLead.converted.is_(True), 1), else_=0)).label("total_conversions"),
        )
        .where(
            GTMLead.dataset == dataset,
            GTMLead.created_month >= start,
            GTMLead.created_month <= end,
        )
    )

    with engine.connect() as conn:
        monthly_rows = conn.execute(rev_stmt).all()
        lead_row = conn.execute(lead_stmt).one()

    total_leads = int(lead_row.total_leads or 0)
    total_conversions = int(lead_row.total_conversions or 0)
    conversion_rate = round(total_conversions / total_leads, 4) if total_leads else 0.0

    if not monthly_rows:
        return {
            "total_revenue": 0.0,
            "active_accounts": 0,
            "estimated_cac": None,
            "estimated_ltv": None,
            "ltv_cac_ratio": None,
            "payback_months": None,
            "conversion_rate": conversion_rate,
            "estimated_churn_rate": None,
            "revenue_growth": None,
            "is_estimate": True,
        }

    total_revenue = float(sum(r.total_revenue or 0 for r in monthly_rows))
    avg_active = float(sum(r.avg_active or 0 for r in monthly_rows) / len(monthly_rows))
    total_new = int(sum(r.total_new or 0 for r in monthly_rows))
    total_churned = int(sum(r.total_churned or 0 for r in monthly_rows if r.total_churned is not None))

    first_rev = float(monthly_rows[0].total_revenue or 0)
    last_rev = float(monthly_rows[-1].total_revenue or 0)
    revenue_growth = round((last_rev - first_rev) / max(first_rev, 1), 4)

    estimated_churn_rate = round(total_churned / max(avg_active * len(monthly_rows), 1), 4)

    # CAC: total estimated spend / conversions
    total_leads_all_channels = total_leads
    avg_cpl = sum(assumptions.get(k, 300.0) for k in assumptions if k.startswith("cpl_")) / max(
        sum(1 for k in assumptions if k.startswith("cpl_")), 1
    )
    estimated_total_spend = total_leads_all_channels * avg_cpl
    estimated_cac = round(estimated_total_spend / max(total_conversions, 1), 2)

    avg_rev_per_account = total_revenue / (avg_active * len(monthly_rows)) if avg_active else 0
    estimated_ltv = round(avg_rev_per_account * 12, 2)
    ltv_cac_ratio = round(estimated_ltv / estimated_cac, 2) if estimated_cac else None
    payback_months = round(estimated_cac / avg_rev_per_account, 1) if avg_rev_per_account else None

    return {
        "total_revenue": round(total_revenue, 2),
        "active_accounts": int(avg_active),
        "estimated_cac": estimated_cac,
        "estimated_ltv": estimated_ltv,
        "ltv_cac_ratio": ltv_cac_ratio,
        "payback_months": payback_months,
        "conversion_rate": conversion_rate,
        "estimated_churn_rate": estimated_churn_rate,
        "revenue_growth": revenue_growth,
        "is_estimate": True,
    }
