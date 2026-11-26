"""Lead scoring endpoints."""

import logging
from typing import Any, Literal, get_args

import pandas as pd
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from revpilot.api.deps import ai_rate_limit_dep, lead_model_dep, settings_dep, tables_dep
from revpilot.config import Settings
from revpilot.data.synthetic import CHANNELS, INDUSTRIES, SIZE_BANDS
from revpilot.data.tables import FunnelTables
from revpilot.ml.lead_scoring import LeadScoringModel, open_leads, train

router = APIRouter(prefix="/leads", tags=["lead scoring"])
logger = logging.getLogger(__name__)

Channel = Literal["Paid Search", "Paid Social", "Organic/SEO", "Outbound", "Referral", "Events"]
Region = Literal["NA", "EMEA", "APAC", "LATAM"]
assert set(get_args(Channel)) == set(CHANNELS), "Channel literal out of sync with CHANNELS"


class LeadInput(BaseModel):
    company_name: str = Field(default="", max_length=200)
    industry: str = Field(max_length=50, description=f"e.g. {', '.join(INDUSTRIES)}")
    employee_count: int = Field(ge=1, le=10_000_000)
    annual_revenue_usd: float = Field(ge=0)
    region: Region
    channel: Channel
    website_visits: int = Field(default=0, ge=0, le=100_000)
    email_opens: int = Field(default=0, ge=0, le=100_000)
    content_downloads: int = Field(default=0, ge=0, le=10_000)
    demo_requested: bool = False
    trial_started: bool = False


class Reason(BaseModel):
    feature: str
    label: str
    value: Any
    impact: float = Field(description="Effect on conversion probability, in percentage points")


class ScoredLead(BaseModel):
    lead_id: int | None = None
    company_name: str
    industry: str
    size_band: str
    channel: str
    created_on: str | None = None
    conversion_probability: float
    score: float
    grade: str
    reasons: list[Reason]


class ScoreRequest(BaseModel):
    leads: list[LeadInput] = Field(min_length=1, max_length=1_000)


class ScoreResponse(BaseModel):
    baseline_probability: float
    leads: list[ScoredLead]


class ModelInfo(BaseModel):
    version: str
    trained_at: str
    baseline_probability: float
    metrics: dict[str, Any]
    top_coefficients: list[dict[str, Any]]


def size_band(employees: int) -> str:
    return next(label for bound, label, _ in SIZE_BANDS if employees <= bound)


def _to_scored(frame: pd.DataFrame, model: LeadScoringModel) -> list[ScoredLead]:
    scores = model.score(frame)
    out = []
    for (idx, row), (_, s) in zip(frame.iterrows(), scores.iterrows(), strict=True):
        created = row.get("created_on")
        out.append(
            ScoredLead(
                lead_id=int(idx) if isinstance(idx, int) and "created_on" in frame else None,
                company_name=str(row.get("name") or row.get("company_name") or ""),
                industry=row["industry"],
                size_band=row["size_band"],
                channel=row["channel"],
                created_on=created.date().isoformat()
                if isinstance(created, pd.Timestamp)
                else None,
                conversion_probability=s["conversion_probability"],
                score=s["score"],
                grade=s["grade"],
                reasons=[Reason(**vars(e)) for e in s["explanation"]],
            )
        )
    return out


@router.get("/model", response_model=ModelInfo)
def model_info(model: LeadScoringModel = Depends(lead_model_dep)) -> ModelInfo:
    return ModelInfo(
        version=model.version,
        trained_at=model.trained_at,
        baseline_probability=round(model.baseline_probability, 4),
        metrics=model.metrics,
        top_coefficients=model.coefficients().head(15).round(4).to_dict("records"),
    )


@router.post("/model/retrain", response_model=ModelInfo, dependencies=[Depends(ai_rate_limit_dep)])
def retrain(
    tables: FunnelTables = Depends(tables_dep), settings: Settings = Depends(settings_dep)
) -> ModelInfo:
    model = train(tables)
    model.save(settings.model_path("leads", "demo"))
    return model_info(model)


@router.get("/open", response_model=ScoreResponse)
def score_open_leads(
    limit: int = Query(default=100, ge=1, le=2_000),
    min_score: float = Query(default=0, ge=0, le=100),
    channel: str | None = None,
    tables: FunnelTables = Depends(tables_dep),
    model: LeadScoringModel = Depends(lead_model_dep),
) -> ScoreResponse:
    """Open pipeline (unconverted leads from the last 90 days), best first."""
    frame = open_leads(tables)
    if channel:
        frame = frame[frame["channel"] == channel]
    if frame.empty:
        return ScoreResponse(baseline_probability=model.baseline_probability, leads=[])
    probabilities = model.predict_proba(frame)
    frame = frame.assign(_p=probabilities).sort_values("_p", ascending=False)
    frame = frame[model.percentile(frame["_p"].to_numpy()) >= min_score].head(limit)
    return ScoreResponse(
        baseline_probability=round(model.baseline_probability, 4),
        leads=_to_scored(frame.drop(columns="_p"), model),
    )


@router.post("/score", response_model=ScoreResponse)
def score_leads(
    request: ScoreRequest, model: LeadScoringModel = Depends(lead_model_dep)
) -> ScoreResponse:
    frame = pd.DataFrame([lead.model_dump() for lead in request.leads])
    frame["size_band"] = frame["employee_count"].map(size_band)
    return ScoreResponse(
        baseline_probability=round(model.baseline_probability, 4),
        leads=_to_scored(frame, model),
    )
