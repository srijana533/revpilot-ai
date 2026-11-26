"""AI market research and GTM strategy endpoints."""

from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from revpilot.ai.client import LLMClient
from revpilot.ai.export import research_blocks, strategy_blocks, to_markdown, to_pdf
from revpilot.ai.schemas import (
    GTMStrategy,
    MarketResearchInput,
    MarketResearchReport,
    StrategyInput,
)
from revpilot.ai.service import generate_market_research, generate_strategy
from revpilot.analytics.metrics import channel_benchmarks
from revpilot.api.deps import ai_rate_limit_dep, llm_client_dep, settings_dep
from revpilot.config import Settings
from revpilot.data.tables import load_tables
from revpilot.db.models import AIReport
from revpilot.db.session import get_session

router = APIRouter(prefix="/ai", tags=["ai"])

Kind = Literal["market_research", "gtm_strategy"]


class ReportSummary(BaseModel):
    id: int
    kind: str
    title: str
    model: str
    grounded: bool
    created_at: datetime


class ReportResponse(ReportSummary):
    input: dict[str, Any]
    output: dict[str, Any]
    sources: list[dict[str, str]]
    warnings: list[str]
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int
    cached: bool = False


class AIStatus(BaseModel):
    configured: bool
    model: str
    search_grounding: bool
    rate_limit_per_hour: int


def _response(report: AIReport, cached: bool = False) -> ReportResponse:
    return ReportResponse(
        id=report.id,
        kind=report.kind,
        title=report.title,
        model=report.model,
        grounded=report.grounded,
        created_at=report.created_at,
        input=report.input,
        output=report.output,
        sources=report.sources or [],
        warnings=report.warnings or [],
        input_tokens=report.input_tokens,
        output_tokens=report.output_tokens,
        latency_ms=report.latency_ms,
        cached=cached,
    )


@router.get("/status", response_model=AIStatus)
def ai_status(settings: Settings = Depends(settings_dep)) -> AIStatus:
    return AIStatus(
        configured=settings.gemini_api_key is not None,
        model=settings.gemini_model,
        search_grounding=settings.gemini_use_search,
        rate_limit_per_hour=settings.ai_rate_limit_per_hour,
    )


@router.post(
    "/market-research", response_model=ReportResponse, dependencies=[Depends(ai_rate_limit_dep)]
)
def market_research(
    request: MarketResearchInput,
    refresh: bool = Query(default=False, description="Ignore the cache and regenerate"),
    session: Session = Depends(get_session),
    client: LLMClient = Depends(llm_client_dep),
    settings: Settings = Depends(settings_dep),
) -> ReportResponse:
    report, cached = generate_market_research(
        session,
        client,
        request,
        use_search=settings.gemini_use_search,
        cache_hours=settings.ai_cache_hours,
        refresh=refresh,
    )
    return _response(report, cached)


@router.post("/strategy", response_model=ReportResponse, dependencies=[Depends(ai_rate_limit_dep)])
def gtm_strategy(
    request: StrategyInput,
    refresh: bool = Query(default=False),
    session: Session = Depends(get_session),
    client: LLMClient = Depends(llm_client_dep),
    settings: Settings = Depends(settings_dep),
) -> ReportResponse:
    benchmarks = None
    if request.use_internal_benchmarks:
        tables = load_tables(session.connection())
        if not tables.leads.empty:
            benchmarks = channel_benchmarks(tables, settings.gross_margin)
    report, cached = generate_strategy(
        session,
        client,
        request,
        benchmarks=benchmarks,
        # Strategy relies on the user's inputs and internal data; search adds cost
        # and latency for little benefit, so it stays off.
        use_search=False,
        cache_hours=settings.ai_cache_hours,
        refresh=refresh,
    )
    return _response(report, cached)


@router.get("/reports", response_model=list[ReportSummary])
def list_reports(
    kind: Kind | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_session),
) -> list[ReportSummary]:
    query = select(AIReport).order_by(AIReport.created_at.desc()).limit(limit)
    if kind:
        query = query.where(AIReport.kind == kind)
    return [
        ReportSummary(
            id=r.id,
            kind=r.kind,
            title=r.title,
            model=r.model,
            grounded=r.grounded,
            created_at=r.created_at,
        )
        for r in session.scalars(query)
    ]


def _get(session: Session, report_id: int) -> AIReport:
    report = session.get(AIReport, report_id)
    if report is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Report not found")
    return report


@router.get("/reports/{report_id}", response_model=ReportResponse)
def get_report(report_id: int, session: Session = Depends(get_session)) -> ReportResponse:
    return _response(_get(session, report_id))


@router.get("/reports/{report_id}/export")
def export_report(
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
    if report.kind == "market_research":
        blocks = research_blocks(MarketResearchReport.model_validate(report.output), meta)
    else:
        blocks = strategy_blocks(GTMStrategy.model_validate(report.output), meta)

    slug = "".join(ch if ch.isalnum() else "-" for ch in report.title.lower()).strip("-")[:50]
    filename = f"revpilot-{report.kind.replace('_', '-')}-{slug or report.id}.{format}"
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    if format == "pdf":
        return Response(to_pdf(blocks), media_type="application/pdf", headers=headers)
    return Response(to_markdown(blocks), media_type="text/markdown; charset=utf-8", headers=headers)
