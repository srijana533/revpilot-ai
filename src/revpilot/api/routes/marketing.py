"""Marketing performance and AI strategy endpoints."""

from datetime import date, timedelta
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from revpilot.ai.client import LLMClient
from revpilot.ai.schemas import MarketingAnalysisInput, MarketingStrategyOutput
from revpilot.ai.service import generate_marketing_strategy
from revpilot.api.deps import ai_rate_limit_dep, llm_client_dep, settings_dep
from revpilot.config import Settings
from revpilot.db.models import AIReport
from revpilot.db.session import get_engine, get_session
from revpilot.services.analytics import channel_performance

router = APIRouter(prefix="/marketing", tags=["marketing"])

MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"


def _last_12_dates() -> tuple[date, date]:
    end = date.today().replace(day=1)
    start = (end - timedelta(days=365)).replace(day=1)
    return start, end


@router.get("/performance")
def marketing_performance(
    dataset: str = Query(default="demo"),
    start: str | None = Query(default=None, pattern=MONTH_PATTERN),
    end: str | None = Query(default=None, pattern=MONTH_PATTERN),
    channel: str | None = None,
    settings: Settings = Depends(settings_dep),
) -> list[dict[str, Any]]:
    engine = get_engine()
    default_start, default_end = _last_12_dates()
    start_dt = date.fromisoformat(f"{start}-01") if start else default_start
    end_dt = date.fromisoformat(f"{end}-01") if end else default_end
    return channel_performance(engine, dataset, start_dt, end_dt, channel)


@router.post("/strategy", dependencies=[Depends(ai_rate_limit_dep)])
def create_strategy(
    request: MarketingAnalysisInput,
    session: Session = Depends(get_session),
    client: LLMClient = Depends(llm_client_dep),
    settings: Settings = Depends(settings_dep),
) -> dict[str, Any]:
    engine = get_engine()
    default_start, default_end = _last_12_dates()
    ch_data = channel_performance(engine, request.dataset, default_start, default_end)
    report, cached = generate_marketing_strategy(session, client, request, ch_data, settings)
    return {
        "id": report.id,
        "kind": report.kind,
        "title": report.title,
        "output": report.output,
        "cached": cached,
        "created_at": report.created_at.isoformat(),
    }


@router.get("/strategies")
def list_strategies(
    limit: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    rows = list(
        session.scalars(
            select(AIReport)
            .where(AIReport.kind == "marketing_strategy")
            .order_by(AIReport.created_at.desc())
            .limit(limit)
        )
    )
    return [
        {
            "id": r.id,
            "title": r.title,
            "model": r.model,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@router.get("/strategies/{report_id}")
def get_strategy(
    report_id: int,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    report = session.get(AIReport, report_id)
    if report is None or report.kind != "marketing_strategy":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Marketing strategy not found")
    return {
        "id": report.id,
        "title": report.title,
        "model": report.model,
        "input": report.input,
        "output": report.output,
        "created_at": report.created_at.isoformat(),
    }


@router.get("/strategies/{report_id}/export")
def export_strategy(
    report_id: int,
    format: Literal["md", "pdf"] = "md",
    session: Session = Depends(get_session),
) -> Response:
    report = session.get(AIReport, report_id)
    if report is None or report.kind != "marketing_strategy":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Marketing strategy not found")

    output = report.output
    slug = "".join(ch if ch.isalnum() else "-" for ch in report.title.lower()).strip("-")[:50]
    filename = f"revpilot-marketing-strategy-{slug or report.id}.{format}"
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}

    if format == "md":
        lines = [f"# {report.title}\n"]
        if "executive_summary" in output:
            lines.append(f"## Executive Summary\n{output['executive_summary']}\n")
        if "data_insights_used" in output:
            lines.append("## Data Insights\n" + "\n".join(f"- {i}" for i in output["data_insights_used"]) + "\n")
        if "channel_recommendations" in output:
            lines.append("## Channel Recommendations\n")
            for ch in output["channel_recommendations"]:
                lines.append(f"### {ch.get('channel', 'Channel')}\n{ch.get('rationale', '')}\n")
        if "execution_plan" in output:
            lines.append("## Execution Plan\n")
            for week in output["execution_plan"]:
                lines.append(f"### Week {week.get('week', '')} ({week.get('days', '')})\n{week.get('focus', '')}\n")
        content = "\n".join(lines)
        return Response(content.encode(), media_type="text/markdown; charset=utf-8", headers=headers)

    # PDF fallback: return markdown
    content = f"# {report.title}\n\n(PDF export requires fpdf2)"
    return Response(content.encode(), media_type="text/plain; charset=utf-8", headers=headers)
