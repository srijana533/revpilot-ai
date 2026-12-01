"""Public request schemas for account and workspace operations."""

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

from revpilot.services.currency import SUPPORTED

INDUSTRIES = ("SaaS", "E-commerce", "FinTech", "EdTech", "Healthcare", "Marketing Agency", "Other")
STAGES = (
    "Idea / Pre-launch",
    "Early-stage startup",
    "Growth-stage company",
    "Established business",
)
Role = Literal["admin", "member"]
Money = Annotated[float, Field(ge=0, le=1e12, allow_inf_nan=False)]
Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Label = Annotated[str, Field(min_length=1, max_length=100)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(max_length=254)
    password: str = Field(min_length=1, max_length=128, repr=False)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, email: str) -> str:
        email = email.strip().lower()
        if not re.fullmatch(r"[^@\s]{1,64}@[^@\s.]+(?:\.[^@\s.]+)+", email):
            raise ValueError("Enter a valid email address.")
        return email


class Registration(Login):
    password: str = Field(min_length=12, max_length=128, repr=False)


class CompanyProfile(StrictModel):
    name: str = Field(min_length=2, max_length=120)
    website: HttpUrl | None = None
    industry: str | None = None
    country: str | None = Field(None, max_length=80)
    currency: str = "USD"
    stage: str | None = None
    business_model: str | None = Field(None, max_length=120)
    description: str | None = Field(None, max_length=2000)

    @field_validator("currency")
    @classmethod
    def supported_currency(cls, currency: str) -> str:
        if currency.upper() not in SUPPORTED:
            raise ValueError("Choose a supported currency.")
        return currency.upper()

    @field_validator("industry")
    @classmethod
    def valid_industry(cls, value: str | None) -> str | None:
        if value and value not in INDUSTRIES:
            raise ValueError("Choose an industry from the list.")
        return value

    @field_validator("stage")
    @classmethod
    def valid_stage(cls, value: str | None) -> str | None:
        if value and value not in STAGES:
            raise ValueError("Choose a company stage from the list.")
        return value


class BusinessDetails(StrictModel):
    target_audience: str | None = Field(None, max_length=800)
    ideal_customer: str | None = Field(None, max_length=800)
    selling_price: Money | None = None
    arpa: Money | None = None
    customers: int | None = Field(None, ge=0, le=10**9)
    monthly_revenue: Money | None = None
    marketing_budget: Money | None = None
    channels: list[Label] = Field(default_factory=list, max_length=30)
    conversion_rate: Fraction | None = None
    cac: Money | None = None
    growth_target: str | None = Field(None, max_length=800)
    target_customers: int | None = Field(None, ge=1, le=10**9)
    challenges: str | None = Field(None, max_length=1200)


class PlanningAssumptions(StrictModel):
    conversion_rate: Fraction | None = None
    cpl: Money | None = None
    gross_margin: Fraction | None = None


class Progress(StrictModel):
    step: int = Field(ge=1, le=5)


class InviteRequest(StrictModel):
    role: Role


class InviteClaim(StrictModel):
    token: str = Field(min_length=43, max_length=43, repr=False)


class PlanRequest(StrictModel):
    budget: Annotated[float, Field(gt=0, le=1e12, allow_inf_nan=False)]
    target_customers: int = Field(ge=1, le=10**9)
    horizon_months: int = Field(default=1, ge=1, le=24)
    conversion_rate: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)] | None = None
    cpl: Annotated[float, Field(gt=0, le=1e12, allow_inf_nan=False)] | None = None


class CompanyQuestion(StrictModel):
    question: str = Field(min_length=3, max_length=800)
    use_gemini: bool = False
