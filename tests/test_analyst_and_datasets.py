"""AI Analyst tool execution, and the dataset / assumptions API."""

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from revpilot.ai.analyst import build_tools
from revpilot.ai.client import GeminiClient
from revpilot.api.deps import llm_client_dep
from tests.factories import FakeLLM


def test_tool_specs_match_functions(olist_engine: Engine) -> None:
    specs, funcs = build_tools(olist_engine)
    assert {s.name for s in specs} == set(funcs)
    result = funcs["channel_performance"](dataset="olist")
    assert result["currency"] == "BRL" and result["channels"]


def test_analyst_returns_answer_with_tool_trace(app: FastAPI, olist_engine: Engine) -> None:
    llm = FakeLLM(
        tool_script=[("channel_performance", {"dataset": "olist"}), ("no_such_tool", {})],
        answer_text="paid_search converts at 20%.",
    )
    app.dependency_overrides[llm_client_dep] = lambda: llm
    with TestClient(app) as client:
        body = client.post("/api/v1/analyst/ask", json={"question": "Best channel?"}).json()
    assert body["answer"] == "paid_search converts at 20%."
    ok, bad = body["tool_calls"]
    assert ok["error"] is None and ok["result"]["channels"]
    assert "Unknown tool" in bad["error"]
    assert body["grounded_in_tools"] is True
    assert "<question>Best channel?</question>" in llm.calls[0]["prompt"]


def test_gemini_tool_loop_executes_calls(olist_engine: Engine, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The real client's loop, with the SDK response objects faked."""
    client = GeminiClient(api_key="test", model="gemini-test")
    call = SimpleNamespace(name="channel_performance", args={"dataset": "olist"})
    responses = [
        SimpleNamespace(
            function_calls=[call],
            text=None,
            usage_metadata=None,
            candidates=[SimpleNamespace(content=client._types.Content(role="model", parts=[]))],
        ),
        SimpleNamespace(function_calls=None, text="Done.", usage_metadata=None, candidates=[]),
    ]
    seen = []

    def fake_request(contents, config, **_kwargs):  # type: ignore[no-untyped-def]
        seen.append(len(contents))
        return responses.pop(0), "gemini-test"

    monkeypatch.setattr(client, "_request", fake_request)
    specs, funcs = build_tools(olist_engine)
    answer = client.answer_with_tools(
        system="s", question="q", tools=specs, execute=lambda n, a: funcs[n](**a)
    )
    assert answer.text == "Done."
    assert answer.calls[0].name == "channel_performance" and answer.calls[0].error is None
    assert seen == [1, 3]  # question, then model turn + tool response appended


def test_datasets_and_assumptions_api(app: FastAPI, olist_engine: Engine) -> None:
    with TestClient(app) as client:
        listed = client.get("/api/v1/datasets").json()
        assert [d["key"] for d in listed] == ["olist"]
        assumptions = {a["key"]: a for a in listed[0]["assumptions"]}
        assert assumptions["take_rate"]["value"] == 0.10 and assumptions["take_rate"]["is_default"]

        bad = client.put("/api/v1/datasets/olist/assumptions", json={"take_rate": 3})
        assert bad.status_code == 422 and "between" in bad.json()["detail"]
        unknown = client.put("/api/v1/datasets/olist/assumptions", json={"nope": 1})
        assert unknown.status_code == 422

        ok = client.put("/api/v1/datasets/olist/assumptions", json={"take_rate": 0.2}).json()
        updated = {a["key"]: a for a in ok["assumptions"]}
        assert updated["take_rate"]["value"] == 0.2 and not updated["take_rate"]["is_default"]
        perf = client.get("/api/v1/marketing/performance", params={"dataset": "olist"}).json()
        assert perf["assumptions_used"]["take_rate"] == 0.2

        reset = client.delete("/api/v1/datasets/olist/assumptions").json()
        assert {a["key"]: a["value"] for a in reset["assumptions"]}["take_rate"] == 0.10
        assert client.get("/api/v1/datasets/telco").status_code == 404
