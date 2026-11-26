"""Input and output schemas for the AI features.

Output models double as the JSON schema sent to Gemini, so field descriptions are
instructions to the model. Bounds (min/max) are enforced on inputs only; on outputs
they would make constrained decoding slower, so outputs are checked in code instead.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

# --- Market research ------------------------------------------------------------


class MarketResearchInput(BaseModel):
    product: str = Field(min_length=2, max_length=200, description="Product or company name")
    description: str = Field(default="", max_length=2_000)
    market: str = Field(default="Global", max_length=100, description="Region or market")

    @field_validator("product", "description", "market")
    @classmethod
    def strip(cls, value: str) -> str:
        return value.strip()


class Competitor(BaseModel):
    name: str
    website: str = Field(description="Homepage URL, or empty if unknown")
    description: str = Field(description="One sentence on what they sell")
    target_customers: str
    pricing_model: str = Field(description="e.g. per seat per month, usage-based, freemium")
    price_points: str = Field(description="Published prices with currency, or 'Not public'")
    positioning: str = Field(description="How they position themselves, in one sentence")
    strengths: list[str]
    weaknesses: list[str]


class TargetIndustry(BaseModel):
    industry: str
    fit: Literal["High", "Medium", "Low"]
    rationale: str


class CustomerSegment(BaseModel):
    name: str
    description: str
    pain_points: list[str]
    buying_triggers: list[str]


class MarketResearchReport(BaseModel):
    product_summary: str = Field(description="What the product does and for whom, 2-3 sentences")
    market_overview: str = Field(description="Market category, trends and dynamics, one paragraph")
    market_size_estimate: str = Field(
        description="Size estimate with source and year, or state that it is unknown"
    )
    competitors: list[Competitor] = Field(description="The 4-6 most relevant direct competitors")
    pricing_landscape: str = Field(description="Typical price ranges and pricing models")
    target_industries: list[TargetIndustry] = Field(description="4-6 industries ranked by fit")
    customer_segments: list[CustomerSegment] = Field(description="3-4 target segments")
    opportunities: list[str] = Field(description="Gaps competitors leave open")
    risks: list[str]
    key_takeaways: list[str] = Field(description="3-5 actionable conclusions")


# --- GTM strategy --------------------------------------------------------------


class StrategyInput(BaseModel):
    product_description: str = Field(min_length=20, max_length=3_000)
    target_audience: str = Field(min_length=3, max_length=1_000)
    price: float = Field(ge=0, le=1_000_000, description="Current or planned list price")
    pricing_unit: str = Field(default="per user / month", max_length=60)
    monthly_marketing_budget_usd: float = Field(gt=0, le=100_000_000)
    competitors: list[str] = Field(default_factory=list, max_length=10)
    goals: str = Field(default="", max_length=1_000)
    use_internal_benchmarks: bool = Field(
        default=True, description="Give the model this company's channel CAC/LTV history"
    )

    @field_validator("competitors")
    @classmethod
    def clean_competitors(cls, value: list[str]) -> list[str]:
        cleaned = [c.strip()[:100] for c in value if c.strip()]
        return list(dict.fromkeys(cleaned))


class Persona(BaseModel):
    name: str = Field(description="A memorable persona name, e.g. 'Ops Manager Olivia'")
    job_title: str
    company_profile: str = Field(description="Industry, size and stage of their company")
    goals: list[str]
    pain_points: list[str]
    objections: list[str] = Field(description="Likely reasons they would not buy")
    watering_holes: list[str] = Field(description="Where they look for information")


class CompetitorPosition(BaseModel):
    competitor: str
    their_positioning: str
    our_differentiation: str
    win_strategy: str = Field(description="How to win a deal against them")


class PriceTier(BaseModel):
    name: str
    price: str = Field(description="Price with currency and unit, e.g. '$12 per user / month'")
    target: str = Field(description="Who this tier is for")
    includes: list[str]


class PricingStrategy(BaseModel):
    recommended_model: str
    tiers: list[PriceTier] = Field(description="2-4 tiers")
    rationale: str
    trial_and_discounts: str


class ChannelPlan(BaseModel):
    channel: str
    rationale: str
    monthly_budget_usd: float = Field(description="Share of the monthly budget for this channel")
    expected_cac_usd: float | None = Field(description="Expected cost per new customer, if known")
    kpis: list[str]


class Campaign(BaseModel):
    name: str
    objective: str
    tactics: list[str]


class MarketingStrategy(BaseModel):
    positioning_statement: str = Field(
        description="For [target], [product] is the [category] that [benefit], unlike [alternative]"
    )
    core_message: str
    content_pillars: list[str]
    campaigns: list[Campaign]


class OutreachTemplate(BaseModel):
    channel: Literal["Email", "LinkedIn", "Call script"]
    name: str = Field(description="e.g. 'Cold email #1: pain-led'")
    subject: str = Field(description="Subject line for emails, otherwise empty")
    body: str = Field(description="Ready to send; use {{first_name}} and {{company}} placeholders")


class RoadmapTask(BaseModel):
    days: str = Field(description="Day range, e.g. 'Days 1-3'")
    task: str
    owner: str = Field(description="Role responsible, e.g. Founder, Marketing, Sales")
    deliverable: str


class RoadmapWeek(BaseModel):
    week: int
    theme: str
    tasks: list[RoadmapTask]


class GTMStrategy(BaseModel):
    executive_summary: str
    persona: Persona
    competitor_positioning: list[CompetitorPosition]
    pricing: PricingStrategy
    channels: list[ChannelPlan] = Field(
        description="Acquisition channels; budgets must add up to the monthly budget"
    )
    marketing: MarketingStrategy
    outreach_templates: list[OutreachTemplate] = Field(
        description="At least two emails, one LinkedIn message and one call script"
    )
    roadmap: list[RoadmapWeek] = Field(description="Exactly 4 weeks covering days 1-30")
    success_metrics: list[str]
    risks_and_mitigations: list[str]


# --- AI Marketing Strategy module ----------------------------------------------


class MarketingAnalysisInput(BaseModel):
    dataset: str
    product_description: str = Field(max_length=2000)
    target_audience: str
    monthly_budget: float
    goals: str = ""
    time_horizon: Literal["30", "60", "90"] = "30"


class ChannelRecommendation(BaseModel):
    channel: str
    rationale: str = Field(description="Must reference actual dataset metric if available")
    monthly_budget_usd: float
    expected_cac_usd: float | None = None
    is_cac_estimate: bool
    kpis: list[str]


class ContentIdea(BaseModel):
    title: str
    format: Literal["blog", "video", "case_study", "email", "social", "webinar", "ad"]
    audience_segment: str
    objective: str
    rationale: str


class CampaignRecommendation(BaseModel):
    name: str
    channel: str
    objective: str
    duration_days: int
    budget_usd: float
    tactics: list[str]
    success_metrics: list[str]
    expected_outcome: str
    is_outcome_estimate: bool


class ExecutionPlanWeek(BaseModel):
    week: int
    days: str
    focus: str
    tasks: list[RoadmapTask]


class MarketingStrategyOutput(BaseModel):
    executive_summary: str
    data_insights_used: list[str]
    channel_recommendations: list[ChannelRecommendation]
    content_ideas: list[ContentIdea]
    campaigns: list[CampaignRecommendation]
    conversion_improvement_tactics: list[str]
    retention_tactics: list[str]
    competitor_opportunities: list[str]
    execution_plan: list[ExecutionPlanWeek]
    success_metrics: list[str]
    assumptions_and_caveats: list[str]
