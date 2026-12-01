"""Shared FastAPI dependencies: data loading, model loading, AI client, rate limiting."""

import logging
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from revpilot.ai.client import AINotConfiguredError, GeminiClient, LLMClient
from revpilot.config import Settings, get_settings
from revpilot.data.tables import FunnelTables, load_tables
from revpilot.db.session import get_session
from revpilot.ml.lead_scoring import LeadScoringModel

logger = logging.getLogger(__name__)


def settings_dep() -> Settings:
    return get_settings()


def engine_dep(session: Session = Depends(get_session)) -> Engine:
    """The engine behind the request's session, so tests can swap in their own database."""
    bind = session.get_bind()
    return bind if isinstance(bind, Engine) else bind.engine


def tables_dep(session: Session = Depends(get_session)) -> FunnelTables:
    tables = load_tables(session.connection())
    if tables.leads.empty:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "No data loaded yet. Run `revpilot-seed` to load demo data."
        )
    return tables


class ModelStore:
    """Loads a model file once and reloads it when the file changes (e.g. after retrain)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[Path, tuple[float, object]] = {}

    def get(self, path: Path, *, not_found_hint: str = "Run `revpilot-train`.") -> object:
        if not path.exists():
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, not_found_hint)
        mtime = path.stat().st_mtime
        with self._lock:
            if path not in self._cache or self._cache[path][0] != mtime:
                logger.info("Loading model from %s", path)
                import joblib

                self._cache[path] = (mtime, joblib.load(path))
            return self._cache[path][1]


model_store = ModelStore()


def lead_model_dep(settings: Settings = Depends(settings_dep)) -> LeadScoringModel:
    # Try the new generic model first (trained by services.models), fall back to old file.
    new_path = settings.model_path("leads", "demo")
    old_path = settings.model_dir / "lead_scoring.joblib"
    path = new_path if new_path.exists() else old_path
    model = model_store.get(
        path,
        not_found_hint=(
            "No lead scoring model found. Run `revpilot-train` or use the retrain endpoint."
        ),
    )
    if not isinstance(model, LeadScoringModel):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Lead model file is not valid.")
    return model


def llm_client_dep(settings: Settings = Depends(settings_dep)) -> LLMClient:
    if settings.gemini_api_key is None:
        raise AINotConfiguredError(
            "AI features need a Gemini API key. Set GEMINI_API_KEY and restart the API "
            "(free key: https://aistudio.google.com/apikey)."
        )
    return GeminiClient(
        api_key=settings.gemini_api_key.get_secret_value(),
        model=settings.gemini_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        fallback_models=settings.gemini_fallback_list,
        total_timeout_seconds=settings.gemini_total_timeout_seconds,
    )


class RateLimiter:
    """Sliding-window limit per client IP. In-memory, so it is per API process.

    Protects the Gemini budget on a public demo. A multi-instance deployment would
    move this to Redis or the API gateway.
    """

    def __init__(self, window_seconds: int = 3600) -> None:
        self.window = window_seconds
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, key: str, limit: int) -> None:
        now = time.monotonic()
        with self._lock:
            while self._hits and now - next(iter(self._hits.values()))[-1] > self.window:
                self._hits.popitem(last=False)
            if key not in self._hits and len(self._hits) >= 10_000:
                raise HTTPException(429, "Rate limit capacity reached. Try again later.")
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= limit:
                retry_after = int(self.window - (now - hits[0])) + 1
                raise HTTPException(
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    f"Rate limit reached ({limit} AI requests per hour). Try again later.",
                    headers={"Retry-After": str(retry_after)},
                )
            hits.append(now)
            self._hits.move_to_end(key)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


ai_rate_limiter = RateLimiter()


def ai_rate_limit_dep(request: Request, settings: Settings = Depends(settings_dep)) -> None:
    client = request.client.host if request.client else "unknown"
    ai_rate_limiter.check(client, settings.ai_rate_limit_per_hour)
