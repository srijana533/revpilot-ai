"""AI Marketing Strategy & Optimization endpoints."""

from datetime import date
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from revpilot.ai.client import LLMClient
from revpilot.ai.export import marketing_blocks, to_markdown, to_pdf
from revpilot.ai.marketing import (
    MarketingPlanRequest,
    build_evidence,
    generate_marketing_plan,
    goal_plan,
)
from revpilot.api.deps import ai_rate_limit_dep, engine_dep, llm_client_dep, settings_dep
from revpilot.config import Settings
from revpilot.db.models import AIReport
from revpilot.db.session import get_session
from revpilot.services.analytics import channel_economics

router = APIRouter(prefix="/marketing", tags=["marketing"])

MONTH = r"^\d{4}-(0[1-9]|1[0-2])$"
KIND = "marketing_plan"


def _month(value: str | None) -> date | None:
    return date.fromisoformat(f"{value}-01") if value else None


@router.get("/performance")
def performance(
    dataset: str = Query(..., description="olist, xeducation or demo"),
    start: str | None = Query(default=None, pattern=MONTH),
    end: str | None = Query(default=None, pattern=MONTH),
    engine: Engine = Depends(engine_dep),
) -> dict[str, Any]:
    """Channel performance and unit economics, with provenance for every field."""
    return channel_economics(engine, dataset, _month(start), _month(end))


@router.post("/evidence")
def evidence(request: MarketingPlanRequest, engine: Engine = Depends(engine_dep)) -> dict[str, Any]:
    """The facts and allocation the AI would receive (no AI call); useful for review."""
    goal = goal_plan(engine, request.dataset, request.growth_goal) if request.growth_goal else None
    facts, plan, notes = build_evidence(engine, request.dataset, request.monthly_budget, goal)
    return {"facts": facts.items, "allocation": plan, "data_notes": notes}


def _report(r: AIReport, cached: bool = False) -> dict[str, Any]:
    return {
        "id": r.id,
        "title": r.title,
        "model": r.model,
        "grounded": r.grounded,
        "created_at": r.created_at.isoformat(),
        "input": r.input,
        "output": r.output,
        "sources": r.sources or [],
        "warnings": r.warnings or [],
        "input_tokens": r.input_tokens,
        "output_tokens": r.output_tokens,
        "latency_ms": r.latency_ms,
        "cached": cached,
    }


@router.post("/plans", dependencies=[Depends(ai_rate_limit_dep)])
def create_plan(
    request: MarketingPlanRequest,
    refresh: bool = Query(default=False, description="Ignore the cache and regenerate"),
    session: Session = Depends(get_session),
    engine: Engine = Depends(engine_dep),
    client: LLMClient = Depends(llm_client_dep),
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    report, cached = generate_marketing_plan(
        session, engine, client, request, settings, refresh=refresh
    )
    return _report(report, cached)


@router.get("/plans")
def list_plans(
    limit: int = Query(default=20, ge=1, le=100), session: Session = Depends(get_session)
) -> list[dict[str, Any]]:
    rows = session.scalars(
        select(AIReport)
        .where(AIReport.kind == KIND)
        .order_by(AIReport.created_at.desc())
        .limit(limit)
    )
    return [
        {"id": r.id, "title": r.title, "model": r.model, "created_at": r.created_at.isoformat()}
        for r in rows
    ]


def _get(session: Session, report_id: int) -> AIReport:
    report = session.get(AIReport, report_id)
    if report is None or report.kind != KIND:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Marketing plan not found")
    return report


@router.get("/plans/{report_id}")
def get_plan(report_id: int, session: Session = Depends(get_session)) -> dict[str, Any]:
    return _report(_get(session, report_id))


@router.get("/plans/{report_id}/export")
def export_plan(
    report_id: int,
    format: Literal["md", "pdf"] = "md",
    session: Session = Depends(get_session),
) -> Response:
    report = _get(session, report_id)
    meta = {
        "title": report.title,
        "model": report.model,
        "created_at": report.created_at,
        "sources": report.sources,
        "warnings": report.warnings,
    }
    blocks = marketing_blocks(report.output, meta)
    slug = "".join(ch if ch.isalnum() else "-" for ch in report.title.lower()).strip("-")[:50]
    headers = {
        "Content-Disposition": f'attachment; filename="revpilot-marketing-plan-{slug}.{format}"'
    }
    if format == "pdf":
        return Response(to_pdf(blocks), media_type="application/pdf", headers=headers)
    return Response(to_markdown(blocks), media_type="text/markdown; charset=utf-8", headers=headers)
