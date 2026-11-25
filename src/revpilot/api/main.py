"""FastAPI application entry point.

Run locally with:
    uvicorn revpilot.api.main:app --reload
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from revpilot import __version__
from revpilot.api.routes import health, overview
from revpilot.config import get_settings
from revpilot.logging_config import configure_logging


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
    app.include_router(health.router)
    app.include_router(overview.router, prefix="/api/v1")
    return app


app = create_app()
