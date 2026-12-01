"""FastAPI application entry point.

Run locally with:
    uvicorn revpilot.api.main:app --reload
"""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from revpilot import __version__
from revpilot.ai.client import AIError
from revpilot.api.routes import (
    ai,
    analyst,
    datasets,
    decisions,
    forecast,
    health,
    leads,
    marketing,
    metrics,
    overview,
    planner,
    scoring,
    segmentation,
)
from revpilot.bootstrap import warm_models
from revpilot.config import get_settings
from revpilot.db.session import get_engine
from revpilot.logging_config import configure_logging
from revpilot.services.analytics import AnalyticsError
from revpilot.services.assumptions import AssumptionError
from revpilot.workspaces import accounts, data_api, intelligence_api
from revpilot.workspaces.imports import ImportError as WorkspaceImportError

logger = logging.getLogger("revpilot.api")


def _private_path(path: str) -> bool:
    return any(f"/api/v1/{family}" in path for family in ("accounts", "workspace"))


def _warm_hosted_models() -> None:
    try:
        warm_models(get_engine(), get_settings())
    except Exception:
        logger.exception("Benchmark model warmup failed")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        job = (
            asyncio.create_task(asyncio.to_thread(_warm_hosted_models))
            if settings.warm_models_on_api_start
            else None
        )
        try:
            yield
        finally:
            if job is not None:
                job.cancel()

    app = FastAPI(
        lifespan=lifespan,
        title="RevPilot AI API",
        version=__version__,
        description="Go-to-market and revenue intelligence for SaaS teams.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_log(request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        private = _private_path(request.url.path)
        if private and not settings.company_workspaces_available:
            response = JSONResponse(
                status_code=503,
                content={"detail": "Company workspaces are awaiting deployment configuration."},
            )
        else:
            response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        if private:
            response.headers["Cache-Control"] = "no-store"
        if request.url.path != "/health":
            logger.info(
                "%s %s -> %s in %.0f ms [%s]",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
                request_id,
            )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> Response:
        if not _private_path(request.url.path):
            return await request_validation_exception_handler(request, exc)
        details = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.exception_handler(WorkspaceImportError)
    async def import_error(_: Request, exc: WorkspaceImportError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(AIError)
    async def ai_error(_: Request, exc: AIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(AnalyticsError)
    async def analytics_error(_: Request, exc: AnalyticsError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(AssumptionError)
    async def assumption_error(_: Request, exc: AssumptionError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    app.include_router(health.router)
    for module in (
        overview,
        segmentation,
        leads,
        metrics,
        ai,
        datasets,
        marketing,
        decisions,
        planner,
        forecast,
        scoring,
        analyst,
    ):
        app.include_router(module.router, prefix="/api/v1")
    for company_module in (accounts, data_api, intelligence_api):
        app.include_router(company_module.router, prefix="/api/v1")
    return app


app = create_app()
