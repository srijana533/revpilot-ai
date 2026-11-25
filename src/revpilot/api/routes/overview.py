"""High-level dataset summary shown on the frontend home page."""

from datetime import date

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from revpilot.db.models import Company, Lead, MarketingSpend, Subscription
from revpilot.db.session import get_session

router = APIRouter(tags=["overview"])


class OverviewResponse(BaseModel):
    companies: int
    leads: int
    converted_leads: int
    active_subscriptions: int
    total_marketing_spend_usd: float
    first_lead_on: date | None
    last_lead_on: date | None


@router.get("/overview", response_model=OverviewResponse)
def overview(session: Session = Depends(get_session)) -> OverviewResponse:
    lead_stats = session.execute(
        select(
            func.count(Lead.id),
            func.count(Lead.id).filter(Lead.converted.is_(True)),
            func.min(Lead.created_on),
            func.max(Lead.created_on),
        )
    ).one()

    return OverviewResponse(
        companies=session.scalar(select(func.count(Company.id))) or 0,
        leads=lead_stats[0],
        converted_leads=lead_stats[1],
        active_subscriptions=session.scalar(
            select(func.count(Subscription.id)).where(Subscription.churned_on.is_(None))
        )
        or 0,
        total_marketing_spend_usd=session.scalar(select(func.sum(MarketingSpend.spend_usd))) or 0.0,
        first_lead_on=lead_stats[2],
        last_lead_on=lead_stats[3],
    )
