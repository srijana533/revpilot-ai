"""Company analytics, planning and evidence endpoints."""

import re
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select

from revpilot.api.deps import RateLimiter, ai_rate_limit_dep, llm_client_dep, settings_dep
from revpilot.config import Settings
from revpilot.workspaces.analytics import company_context, company_forecast, growth_plan
from revpilot.workspaces.integrations import available_integrations
from revpilot.workspaces.intelligence import answer_company
from revpilot.workspaces.models import AnalystRequest, WorkspaceStrategy
from revpilot.workspaces.predictions import predict, segments
from revpilot.workspaces.schemas import CompanyQuestion, PlanRequest
from revpilot.workspaces.security import Db, Manager, Tenant
from revpilot.workspaces.strategy import StrategyInput, StrategyKind, company_strategy

router = APIRouter(tags=["company intelligence"])
Config = Annotated[Settings, Depends(settings_dep)]
_model_limit = RateLimiter(window_seconds=3600)


@router.get("/workspaces/{workspace_id}/analytics")
def analytics(access: Tenant, db: Db) -> dict:
    return company_context(db, access.workspace)


@router.post("/workspaces/{workspace_id}/plan")
def plan(data: PlanRequest, access: Tenant, db: Db) -> dict:
    return growth_plan(company_context(db, access.workspace), data)


@router.get("/workspaces/{workspace_id}/forecast")
def forecast(access: Tenant, db: Db) -> dict:
    return company_forecast(company_context(db, access.workspace))


@router.get("/workspaces/{workspace_id}/integrations")
def integrations(access: Tenant) -> list[dict]:
    return available_integrations()


@router.post("/workspaces/{workspace_id}/analyst")
def ask(data: CompanyQuestion, access: Tenant, db: Db, request: Request, settings: Config) -> dict:
    ai_rate_limit_dep(request, settings)
    context = company_context(db, access.workspace)
    question = data.question.casefold()
    if re.search(r"priorit|contact|which|most likely|highest risk", question):
        if "lead" in question:
            _model_limit.check(access.user.id, 12)
            context["predictions"] = {"leads": predict(db, access.workspace.id, "leads")}
        elif "churn" in question or "at risk" in question:
            _model_limit.check(access.user.id, 12)
            context["predictions"] = {"churn": predict(db, access.workspace.id, "churn")}
    # Release the read transaction before an external call or long computation.
    workspace_id, user_id = access.workspace.id, access.user.id
    db.rollback()
    client = llm_client_dep(settings) if data.use_gemini and settings.gemini_api_key else None
    warning = (
        "Gemini is not configured. This response uses RevPilot's company calculations."
        if data.use_gemini and not client
        else None
    )
    result = answer_company(context, data.question, client, warning)
    record = AnalystRequest(
        id=str(uuid4()),
        workspace_id=workspace_id,
        user_id=user_id,
        question=data.question,
        answer=result,
    )
    db.add(record)
    db.commit()
    return {"id": record.id, **result}


@router.get("/workspaces/{workspace_id}/analyst")
def history(access: Tenant, db: Db) -> list[dict]:
    rows = db.scalars(
        select(AnalystRequest)
        .where(
            AnalystRequest.workspace_id == access.workspace.id,
            AnalystRequest.user_id == access.user.id,
        )
        .order_by(AnalystRequest.created_at.desc())
        .limit(20)
    )
    return [
        {"id": item.id, "question": item.question, "created_at": item.created_at, **item.answer}
        for item in rows
    ]


@router.delete("/workspaces/{workspace_id}/analyst/{record_id}", status_code=204)
def remove_answer(record_id: str, access: Tenant, db: Db) -> None:
    record = db.scalar(
        select(AnalystRequest).where(
            AnalystRequest.id == record_id,
            AnalystRequest.workspace_id == access.workspace.id,
            AnalystRequest.user_id == access.user.id,
        )
    )
    if record is None:
        raise HTTPException(404, "Analyst request not found.")
    db.delete(record)
    db.commit()


@router.post("/workspaces/{workspace_id}/prediction/{task}")
def run_prediction(task: Literal["leads", "churn"], access: Tenant, db: Db) -> dict:
    _model_limit.check(access.user.id, 12)
    return predict(db, access.workspace.id, task)


@router.post("/workspaces/{workspace_id}/segments")
def run_segmentation(access: Tenant, db: Db) -> dict:
    _model_limit.check(access.user.id, 12)
    return segments(db, access.workspace.id)


@router.get("/workspaces/{workspace_id}/strategies")
def strategies(kind: StrategyKind, access: Tenant, db: Db) -> list[dict]:
    rows = db.scalars(
        select(WorkspaceStrategy)
        .where(
            WorkspaceStrategy.workspace_id == access.workspace.id, WorkspaceStrategy.kind == kind
        )
        .order_by(WorkspaceStrategy.created_at.desc())
        .limit(20)
    )
    return [{"id": row.id, "created_at": row.created_at, **row.content} for row in rows]


@router.post("/workspaces/{workspace_id}/strategies", status_code=201)
def save_strategy(
    data: StrategyInput, access: Manager, db: Db, request: Request, settings: Config
) -> dict:
    ai_rate_limit_dep(request, settings)
    workspace_id, user_id = access.workspace.id, access.user.id
    context = company_context(db, access.workspace)
    db.rollback()
    client = llm_client_dep(settings) if data.use_gemini and settings.gemini_api_key else None
    content = company_strategy(context, data, client)
    record = WorkspaceStrategy(
        id=str(uuid4()), workspace_id=workspace_id, user_id=user_id, kind=data.kind, content=content
    )
    db.add(record)
    db.commit()
    return {"id": record.id, "created_at": record.created_at, **content}
