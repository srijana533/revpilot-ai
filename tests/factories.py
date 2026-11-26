"""Valid AI outputs and a fake LLM client, so AI features are tested without Gemini."""

from dataclasses import dataclass, field

from pydantic import BaseModel

from revpilot.ai.client import AIError, GenerationResult, Source
from revpilot.ai.schemas import (
    Campaign,
    ChannelPlan,
    Competitor,
    CompetitorPosition,
    CustomerSegment,
    GTMStrategy,
    MarketingStrategy,
    MarketResearchReport,
    OutreachTemplate,
    Persona,
    PriceTier,
    PricingStrategy,
    RoadmapTask,
    RoadmapWeek,
    TargetIndustry,
)


def research_report() -> MarketResearchReport:
    return MarketResearchReport(
        product_summary="An AI meeting assistant for remote teams.",
        market_overview="The AI productivity market is growing quickly \u2014 \u201cfast\u201d.",
        market_size_estimate="Unknown",
        competitors=[
            Competitor(
                name="Otter.ai",
                website="https://otter.ai",
                description="Meeting transcription.",
                target_customers="SMBs",
                pricing_model="Per seat per month",
                price_points="$16.99/user/month",
                positioning="Your AI meeting assistant",
                strengths=["Brand"],
                weaknesses=["Accuracy | noise"],
            )
        ],
        pricing_landscape="$10-30 per seat.",
        target_industries=[TargetIndustry(industry="Software", fit="High", rationale="Remote.")],
        customer_segments=[
            CustomerSegment(
                name="Remote startups",
                description="10-200 people.",
                pain_points=["Too many meetings"],
                buying_triggers=["Hiring spree"],
            )
        ],
        opportunities=["Integrations"],
        risks=["Platform risk"],
        key_takeaways=["Lead with integrations"],
    )


def strategy(budget: float = 10_000) -> GTMStrategy:
    return GTMStrategy(
        executive_summary="Launch to remote startups.",
        persona=Persona(
            name="Ops Olivia",
            job_title="Head of Operations",
            company_profile="Series A SaaS, 50 people",
            goals=["Fewer meetings"],
            pain_points=["Lost notes"],
            objections=["Security"],
            watering_holes=["LinkedIn"],
        ),
        competitor_positioning=[
            CompetitorPosition(
                competitor="Otter.ai",
                their_positioning="Transcription",
                our_differentiation="Action items",
                win_strategy="Demo the integrations",
            )
        ],
        pricing=PricingStrategy(
            recommended_model="Per seat",
            tiers=[
                PriceTier(
                    name="Team", price="$12 per user / month", target="Teams", includes=["All"]
                )
            ],
            rationale="Market rate.",
            trial_and_discounts="14-day trial",
        ),
        channels=[
            ChannelPlan(
                channel="Paid Search",
                rationale="Intent",
                monthly_budget_usd=budget * 0.6,
                expected_cac_usd=800,
                kpis=["CAC"],
            ),
            ChannelPlan(
                channel="Referral",
                rationale="Cheap",
                monthly_budget_usd=budget * 0.4,
                expected_cac_usd=None,
                kpis=["Referrals"],
            ),
        ],
        marketing=MarketingStrategy(
            positioning_statement="For remote teams...",
            core_message="Meetings that act.",
            content_pillars=["Async work"],
            campaigns=[Campaign(name="Launch", objective="Awareness", tactics=["Product Hunt"])],
        ),
        outreach_templates=[
            OutreachTemplate(
                channel="Email", name="Cold #1", subject="Quick idea", body="Hi {{first_name}}"
            )
        ],
        roadmap=[
            RoadmapWeek(
                week=w,
                theme=f"Week {w}",
                tasks=[
                    RoadmapTask(days="Days 1-3", task="Do it", owner="Founder", deliverable="Done")
                ],
            )
            for w in range(1, 5)
        ],
        success_metrics=["10 customers"],
        risks_and_mitigations=["Slow sales: add outbound"],
    )


@dataclass
class FakeLLM:
    model: str = "fake-model"
    outputs: list[BaseModel] = field(default_factory=list)
    error: AIError | None = None
    calls: list[dict[str, object]] = field(default_factory=list)

    def generate[T: BaseModel](
        self, *, system: str, prompt: str, schema: type[T], use_search: bool
    ) -> GenerationResult[T]:
        self.calls.append(
            {"system": system, "prompt": prompt, "schema": schema, "search": use_search}
        )
        if self.error:
            raise self.error
        data = next(o for o in self.outputs if isinstance(o, schema))
        return GenerationResult(
            data=data.model_copy(deep=True),
            model=self.model,
            grounded=use_search,
            sources=[Source(title="otter.ai", url="https://otter.ai/pricing")]
            if use_search
            else [],
            input_tokens=100,
            output_tokens=200,
            latency_ms=5,
        )
