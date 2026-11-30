"""AI Analyst endpoint: natural-language questions answered with RevPilot's calculations."""

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import Engine

from revpilot.ai.analyst import AnalystQuestion, ask
from revpilot.ai.client import LLMClient
from revpilot.api.deps import ai_rate_limit_dep, engine_dep, llm_client_dep

router = APIRouter(prefix="/analyst", tags=["ai analyst"])

EXAMPLES = [
    "I have ₹5 lakh and want 500 new customers in 3 months. Is that feasible, and how should "
    "I split the budget?",
    "Which Olist channel brings the most seller revenue per lead?",
    "How should I split BRL 30,000 a month across Olist channels, and what would it deliver?",
    "What happens to demo revenue over 12 months if churn drops by 20%?",
    "How much monthly revenue is at risk from Telco churn, and what's the best retention lever?",
    "Which X Education lead sources convert best, and which leads should sales call first?",
    "Do late deliveries hurt Olist review scores?",
]


@router.get("/examples")
def examples() -> list[str]:
    return EXAMPLES


@router.post("/ask", dependencies=[Depends(ai_rate_limit_dep)])
def ask_question(
    body: AnalystQuestion,
    engine: Engine = Depends(engine_dep),
    client: LLMClient = Depends(llm_client_dep),
) -> dict[str, Any]:
    answer = ask(engine, client, body.question)
    return {
        "question": body.question,
        "answer": answer.text,
        "model": answer.model,
        "tool_calls": [asdict(c) for c in answer.calls],
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "latency_ms": answer.latency_ms,
        "stopped_early": answer.stopped_early,
        "grounded_in_tools": bool(answer.calls) and any(c.error is None for c in answer.calls),
    }
