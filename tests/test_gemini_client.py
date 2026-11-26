"""GeminiClient behaviour with the Google SDK mocked out: parsing, citations, retries,
fallback to ungrounded generation, and error translation."""

from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors
from pydantic import BaseModel

from revpilot.ai import client as client_module
from revpilot.ai.client import (
    AINotConfiguredError,
    AIRateLimitedError,
    AIUpstreamError,
    GeminiClient,
)


class Answer(BaseModel):
    answer: str


def api_error(code: int) -> errors.APIError:
    return errors.APIError(
        code, {"error": {"code": code, "message": f"HTTP {code}", "status": "X"}}
    )


def response(text: str = '{"answer": "42"}', chunks: list[Any] | None = None) -> SimpleNamespace:
    metadata = (
        SimpleNamespace(grounding_chunks=chunks, web_search_queries=["q1"])
        if chunks is not None
        else None
    )
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(grounding_metadata=metadata)],
        usage_metadata=SimpleNamespace(prompt_token_count=11, candidates_token_count=22),
    )


def web(uri: str, title: str | None = "Site") -> SimpleNamespace:
    return SimpleNamespace(web=SimpleNamespace(uri=uri, title=title, domain="site.com"))


class FakeModels:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.configs: list[Any] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.configs.append(config)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module.time, "sleep", lambda _: None)


def make_client(outcomes: list[Any]) -> tuple[GeminiClient, FakeModels]:
    client = GeminiClient(api_key="test-key", model="gemini-test")
    models = FakeModels(outcomes)
    client._client = SimpleNamespace(models=models)  # type: ignore[assignment]
    return client, models


def call(client: GeminiClient, use_search: bool = True):  # type: ignore[no-untyped-def]
    return client.generate(system="sys", prompt="p", schema=Answer, use_search=use_search)


def test_parses_json_and_extracts_unique_citations() -> None:
    chunks = [
        web("https://a.com"),
        web("https://a.com"),
        web("https://b.com", None),
        SimpleNamespace(web=None),
    ]
    client, models = make_client([response(chunks=chunks)])
    result = call(client)
    assert result.data.answer == "42"
    assert [s.url for s in result.sources] == ["https://a.com", "https://b.com"]
    assert result.sources[1].title == "site.com"
    assert result.grounded is True
    assert result.search_queries == ["q1"]
    assert (result.input_tokens, result.output_tokens) == (11, 22)
    config = models.configs[0]
    assert config.response_mime_type == "application/json"
    assert config.tools and config.tools[0].google_search is not None


def test_no_tools_when_search_disabled() -> None:
    client, models = make_client([response()])
    result = call(client, use_search=False)
    assert models.configs[0].tools is None
    assert result.grounded is False
    assert result.warnings == []


def test_warns_when_search_returns_no_sources() -> None:
    client, _ = make_client([response(chunks=[])])
    result = call(client)
    assert result.grounded is False
    assert any("did not cite" in w for w in result.warnings)


def test_retries_transient_errors_then_succeeds() -> None:
    client, models = make_client([api_error(503), api_error(500), response()])
    assert call(client, use_search=False).data.answer == "42"
    assert len(models.configs) == 3


def test_gives_up_after_max_attempts() -> None:
    client, models = make_client([api_error(503)] * 3)
    with pytest.raises(AIUpstreamError):
        call(client, use_search=False)
    assert len(models.configs) == 3


def test_falls_back_to_ungrounded_when_search_is_not_allowed() -> None:
    client, models = make_client([api_error(400), response()])
    result = call(client)
    assert result.data.answer == "42"
    assert models.configs[0].tools and models.configs[1].tools is None
    assert result.grounded is False
    assert any("grounding was unavailable" in w for w in result.warnings)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (401, AINotConfiguredError),
        (404, AINotConfiguredError),
        (429, AIRateLimitedError),
        (400, AIUpstreamError),
    ],
)
def test_translates_errors(code: int, expected: type[Exception]) -> None:
    outcomes: list[Any] = [api_error(code)] * 3
    client, _ = make_client(outcomes)
    with pytest.raises(expected):
        call(client, use_search=False)


def test_invalid_json_is_an_upstream_error() -> None:
    client, _ = make_client([response(text='{"wrong": 1}')])
    with pytest.raises(AIUpstreamError, match="incomplete"):
        call(client, use_search=False)
