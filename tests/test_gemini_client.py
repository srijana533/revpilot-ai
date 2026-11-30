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
        self.models_called: list[str] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.configs.append(config)
        self.models_called.append(model)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module.time, "sleep", lambda _: None)


def make_client(
    outcomes: list[Any], fallback: tuple[str, ...] = ()
) -> tuple[GeminiClient, FakeModels]:
    client = GeminiClient(api_key="test-key", model="gemini-test", fallback_models=fallback)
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
    assert any("grounding isn't available" in w for w in result.warnings)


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


def test_busy_model_falls_back_to_next_model() -> None:
    client, models = make_client([api_error(503)] * 2 + [response()], fallback=("backup-model",))
    result = call(client, use_search=False)
    # Two tries on a busy model when there's a fallback, then move on.
    assert models.models_called == ["gemini-test"] * 2 + ["backup-model"]
    assert result.model == "backup-model"
    assert any("busy" in w for w in result.warnings)


def test_quota_exhausted_skips_to_next_model_without_retrying() -> None:
    client, models = make_client([api_error(429), response()], fallback=("backup-model",))
    call(client, use_search=False)
    assert models.models_called == ["gemini-test", "backup-model"]


def test_search_refusal_is_remembered() -> None:
    client, models = make_client([api_error(429), response(), response()])
    first = call(client)
    assert models.configs[0].tools and models.configs[1].tools is None
    second = call(client)  # no second failed attempt with search
    assert models.configs[2].tools is None
    assert any("paid Gemini tier" in w for w in first.warnings + second.warnings)


def test_overall_deadline_stops_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([0.0, 0.0, 1000.0, 1000.0, 1000.0])
    monkeypatch.setattr(client_module.time, "monotonic", lambda: next(clock, 1000.0))
    client, _ = make_client([api_error(503)] * 5)
    with pytest.raises(AIUpstreamError, match="didn't answer in time"):
        call(client, use_search=False)


def test_network_timeout_is_retried() -> None:
    import httpx

    client, models = make_client([httpx.ReadTimeout("slow"), response()])
    assert call(client, use_search=False).data.answer == "42"
    assert len(models.configs) == 2


def daily_quota_error() -> errors.APIError:
    body = {
        "error": {
            "code": 429,
            "message": "quota",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
                {"retryDelay": "74654s"},
            ],
        }
    }
    return errors.APIError(429, body)


def test_exhausted_model_is_skipped_on_later_calls() -> None:
    client, models = make_client(
        [daily_quota_error(), response(), response()], fallback=("backup",)
    )
    call(client, use_search=False)
    call(client, use_search=False)
    assert models.models_called == ["gemini-test", "backup", "backup"]
    assert client_module._retry_after(daily_quota_error()) == 74654


def test_all_models_out_of_quota_gives_clear_message() -> None:
    client, _ = make_client([daily_quota_error(), daily_quota_error()], fallback=("backup",))
    with pytest.raises(AIRateLimitedError):
        call(client, use_search=False)
    with pytest.raises(AIRateLimitedError, match="quota for today"):
        call(client, use_search=False)  # no request made: every model is known to be blocked
