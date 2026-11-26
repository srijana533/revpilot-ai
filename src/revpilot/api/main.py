"""FastAPI application entry point.

Run locally with:
    uvicorn revpilot.api.main:app --reload
"""

import logging
import time
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from revpilot import __version__
from revpilot.ai.client import AIError
from revpilot.api.routes import ai, datasets, decisions, forecast, health, leads, marketing, metrics, overview, segmentation
from revpilot.config import get_settings
from revpilot.logging_config import configure_logging

logger = logging.getLogger("revpilot.api")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="RevPilot AI API",
        version=__version__,
        description="Go-to-market and revenue intelligence for SaaS teams.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_log(request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response: Response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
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

    @app.exception_handler(AIError)
    async def ai_error(_: Request, exc: AIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    app.include_router(health.router)
    for module in (overview, segmentation, leads, metrics, ai, datasets, marketing, decisions, forecast):
        app.include_router(module.router, prefix="/api/v1")
    return app


app = create_app()
