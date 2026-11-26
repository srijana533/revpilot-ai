"""AI report generation with caching and persistence.

Identical requests within `ai_cache_hours` return the stored report instead of
calling Gemini again, which saves cost and makes the demo fast and repeatable.
"""

import hashlib
import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from revpilot.ai.client import AIUpstreamError, GenerationResult, LLMClient
from revpilot.ai.prompts import (
    PROMPT_VERSION,
    RESEARCH_SYSTEM,
    STRATEGY_SYSTEM,
    research_prompt,
    strategy_prompt,
)
from revpilot.ai.schemas import (
    GTMStrategy,
    MarketResearchInput,
    MarketResearchReport,
    MarketingAnalysisInput,
    MarketingStrategyOutput,
    StrategyInput,
)
from revpilot.config import Settings
from revpilot.db.models import AIReport

logger = logging.getLogger(__name__)

BUDGET_TOLERANCE = 0.02  # channel budgets may differ from the total by up to 2%


def cache_key(kind: str, request: BaseModel, model: str) -> str:
    payload = json.dumps(
        {
            "kind": kind,
            "input": request.model_dump(mode="json"),
            "model": model,
            "v": PROMPT_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _cached(session: Session, key: str, max_age_hours: int) -> AIReport | None:
    if max_age_hours <= 0:
        return None
    since = datetime.now(UTC) - timedelta(hours=max_age_hours)
    return session.scalars(
        select(AIReport)
        .where(AIReport.cache_key == key, AIReport.created_at >= since)
        .order_by(AIReport.created_at.desc())
        .limit(1)
    ).first()


def _store(
    session: Session,
    kind: str,
    title: str,
    key: str,
    request: BaseModel,
    result: GenerationResult[Any],
) -> AIReport:
    report = AIReport(
        kind=kind,
        title=title[:200],
        cache_key=key,
        input=request.model_dump(mode="json"),
        output=result.data.model_dump(mode="json"),
        sources=[{"title": s.title, "url": s.url} for s in result.sources],
        warnings=result.warnings,
        model=result.model,
        grounded=result.grounded,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        latency_ms=result.latency_ms,
        created_at=datetime.now(UTC),
    )
    session.add(report)
    session.commit()
    session.refresh(report)
    return report


def generate_market_research(
    session: Session,
    client: LLMClient,
    request: MarketResearchInput,
    *,
    use_search: bool,
    cache_hours: int,
    refresh: bool = False,
) -> tuple[AIReport, bool]:
    """Return (report, served_from_cache)."""
    key = cache_key("market_research", request, client.model)
    if not refresh and (hit := _cached(session, key, cache_hours)):
        return hit, True

    result = client.generate(
        system=RESEARCH_SYSTEM,
        prompt=research_prompt(request),
        schema=MarketResearchReport,
        use_search=use_search,
    )
    if not result.data.competitors:
        raise AIUpstreamError(
            "The AI model found no competitors. Add a product description and retry."
        )
    return _store(session, "market_research", request.product, key, request, result), False


def _check_strategy(strategy: GTMStrategy, request: StrategyInput) -> list[str]:
    """Business-rule checks the schema can't express. Returns warnings."""
    warnings = []
    total = sum(c.monthly_budget_usd for c in strategy.channels)
    budget = request.monthly_marketing_budget_usd
    if strategy.channels and abs(total - budget) > BUDGET_TOLERANCE * budget:
        # Rescale rather than fail: the mix is still useful, the total must be right.
        factor = budget / total if total else 0
        for channel in strategy.channels:
            channel.monthly_budget_usd = round(channel.monthly_budget_usd * factor, 2)
        warnings.append(
            f"The AI's channel budgets added up to ${total:,.0f}; they were rescaled "
            f"proportionally to your ${budget:,.0f} budget."
        )
    if len(strategy.roadmap) != 4:
        warnings.append(f"The roadmap has {len(strategy.roadmap)} weeks instead of 4.")
    return warnings


def generate_strategy(
    session: Session,
    client: LLMClient,
    request: StrategyInput,
    *,
    benchmarks: list[dict[str, Any]] | None,
    use_search: bool,
    cache_hours: int,
    refresh: bool = False,
) -> tuple[AIReport, bool]:
    key = cache_key("gtm_strategy", request, client.model)
    if not refresh and (hit := _cached(session, key, cache_hours)):
        return hit, True

    result = client.generate(
        system=STRATEGY_SYSTEM,
        prompt=strategy_prompt(request, benchmarks if request.use_internal_benchmarks else None),
        schema=GTMStrategy,
        use_search=use_search,
    )
    result.warnings.extend(_check_strategy(result.data, request))
    title = request.product_description.split(".")[0][:120]
    return _store(session, "gtm_strategy", title, key, request, result), False


MARKETING_STRATEGY_SYSTEM = """
You are a data-driven marketing strategist. You have been given actual performance data from the user's business.
Reference specific numbers from the data when making recommendations (e.g. "Your referral channel converts at X%").
Label all forward-looking projections as estimates. Never invent historical performance figures.
Distinguish clearly between "from your data" and "industry benchmark estimate".
"""


def generate_marketing_strategy(
    session: Session,
    client: LLMClient,
    request: MarketingAnalysisInput,
    channel_data: list[dict[str, Any]],
    settings: Settings,
) -> tuple[AIReport, bool]:
    """Generate AI marketing strategy grounded in real channel data."""
    key = cache_key("marketing_strategy", request, client.model)
    if hit := _cached(session, key, settings.ai_cache_hours):
        return hit, True

    import json

    channel_json = json.dumps(channel_data, indent=2, default=str)
    prompt = f"""
Dataset: {request.dataset}
Product: {request.product_description}
Target audience: {request.target_audience}
Monthly budget: ${request.monthly_budget:,.0f}
Goals: {request.goals}
Time horizon: {request.time_horizon} days

Actual channel performance data from the database (use these numbers in your recommendations):
{channel_json}

Generate a comprehensive marketing strategy. Reference the specific numbers above where relevant.
Label every projected figure as an estimate.
"""
    result = client.generate(
        system=MARKETING_STRATEGY_SYSTEM,
        prompt=prompt,
        schema=MarketingStrategyOutput,
        use_search=False,
    )
    title = f"Marketing Strategy: {request.product_description[:80]}"
    return _store(session, "marketing_strategy", title, key, request, result), False
