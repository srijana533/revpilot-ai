"""Thin, testable wrapper around the Gemini API.

Every AI feature asks for JSON matching a Pydantic schema, so outputs are validated
before they reach the UI or the database. The wrapper adds what production calls need:
timeouts, retries with backoff on rate limits and server errors, token/latency
logging, citation extraction from Google Search grounding, and a fallback to
ungrounded generation when the API key's tier doesn't include search.
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3
# Once Search grounding is refused (free tier), skip it for a while instead of paying
# for a failed request every time. Process-wide, because clients are created per request.
SEARCH_RETRY_AFTER_SECONDS = 3600
_search_blocked_until = 0.0


def search_available() -> bool:
    return time.monotonic() >= _search_blocked_until


def block_search() -> None:
    global _search_blocked_until
    _search_blocked_until = time.monotonic() + SEARCH_RETRY_AFTER_SECONDS


def reset_search_block() -> None:
    global _search_blocked_until
    _search_blocked_until = 0.0


class _SearchRefusedError(Exception):
    pass


# Models whose quota is exhausted are skipped until the time Google says to retry, so a
# used-up daily quota doesn't cost a failed request (and seconds) on every call.
_model_blocked_until: dict[str, float] = {}
MINUTE_QUOTA_COOLDOWN = 60.0
DAILY_QUOTA_COOLDOWN = 3600.0  # used when the error doesn't say when to retry


def model_available(model: str) -> bool:
    return time.monotonic() >= _model_blocked_until.get(model, 0.0)


def _block_model(model: str, exc: Any) -> None:
    seconds = _retry_after(exc)
    if seconds is None:
        daily = "PerDay" in str(getattr(exc, "details", ""))
        seconds = DAILY_QUOTA_COOLDOWN if daily else MINUTE_QUOTA_COOLDOWN
    _model_blocked_until[model] = time.monotonic() + seconds
    logger.warning("Gemini model %s is out of quota; skipping it for %.0f s", model, seconds)


def _retry_after(exc: Any) -> float | None:
    details = getattr(exc, "details", None)
    if not isinstance(details, dict):
        return None
    for item in details.get("error", {}).get("details", []):
        delay = str(item.get("retryDelay", ""))
        if delay.endswith("s"):
            try:
                return float(delay[:-1])
            except ValueError:
                return None
    return None


def reset_model_blocks() -> None:
    _model_blocked_until.clear()


def _is_transport_error(exc: Exception) -> bool:
    """Timeouts and connection errors from the HTTP library (httpx / httpx2)."""
    return type(exc).__module__.split(".")[0] in {"httpx", "httpx2", "httpcore"}


class AIError(Exception):
    """Base class; `status_code` is the HTTP status the API should return."""

    status_code = 502


class AINotConfiguredError(AIError):
    status_code = 503


class AIRateLimitedError(AIError):
    status_code = 429


class AIUpstreamError(AIError):
    status_code = 502


@dataclass
class Source:
    title: str
    url: str


@dataclass
class GenerationResult[T: BaseModel]:
    data: T
    model: str
    grounded: bool
    sources: list[Source] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass
class ToolSpec:
    """A function the model may call. `parameters` is a JSON Schema object."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: Any
    error: str | None = None


@dataclass
class ToolAnswer:
    text: str
    model: str
    calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int = 0
    stopped_early: bool = False


ToolExecutor = Callable[[str, dict[str, Any]], Any]


class LLMClient(Protocol):
    model: str

    def generate[T: BaseModel](
        self, *, system: str, prompt: str, schema: type[T], use_search: bool
    ) -> GenerationResult[T]: ...

    def answer_with_tools(
        self,
        *,
        system: str,
        question: str,
        tools: list[ToolSpec],
        execute: ToolExecutor,
        max_rounds: int = 6,
    ) -> ToolAnswer: ...


SEARCH_UNAVAILABLE_WARNING = (
    "Google Search grounding isn't available for this API key (it needs a paid Gemini tier), "
    "so this answer uses the model's own knowledge and has no live sources. Verify facts such "
    "as pricing before relying on them."
)


class GeminiClient:
    """Gemini with retries, model fallback, an overall deadline and Search fallback.

    A busy model (503/504/timeouts) is retried with backoff, then the next model in
    `fallback_models` is tried. A model whose quota is exhausted (429) or that doesn't exist
    for this key (404) is skipped straight away.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: int = 120,
        fallback_models: tuple[str, ...] = (),
        total_timeout_seconds: int = 280,
        retry_delay: float = 2.0,
    ) -> None:
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=timeout_seconds * 1000)
        )
        self.model = model
        self.fallback_models = tuple(m for m in fallback_models if m and m != model)
        self.total_timeout_seconds = total_timeout_seconds
        self.retry_delay = retry_delay

    def _config(self, system: str, schema: type[BaseModel], use_search: bool):  # type: ignore[no-untyped-def]
        types = self._types
        return types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            tools=[types.Tool(google_search=types.GoogleSearch())] if use_search else None,
            temperature=0.4,
        )

    def _request(
        self,
        contents: Any,
        config: Any,
        *,
        models: tuple[str, ...] | None = None,
        search: bool = False,
        deadline: float | None = None,
    ) -> tuple[Any, str]:
        """Return (response, model used). Raises AIError subclasses or _SearchRefusedError."""
        from google.genai import errors

        deadline = deadline or time.monotonic() + self.total_timeout_seconds
        last: Exception | None = None
        candidates = models or (self.model, *self.fallback_models)
        usable = [m for m in candidates if model_available(m)]
        if not usable:
            raise AIRateLimitedError(
                "The Gemini free-tier quota for today is used up for every configured model. "
                "It resets daily; try again later or use a paid API key."
            )
        for index, model in enumerate(usable):
            delay = self.retry_delay
            # With another model to fall back on, don't spend long on a busy one.
            attempts = MAX_ATTEMPTS if index == len(usable) - 1 else 2
            for attempt in range(1, attempts + 1):
                if time.monotonic() > deadline:
                    raise AIUpstreamError(
                        "The AI model is busy and didn't answer in time. Please try again in "
                        "a few minutes."
                    )
                try:
                    response = self._client.models.generate_content(
                        model=model, contents=contents, config=config
                    )
                    return response, model
                except errors.APIError as exc:
                    last = exc
                    logger.warning(
                        "Gemini %s failed (attempt %s/%s, status %s): %s",
                        model, attempt, MAX_ATTEMPTS, exc.code, str(exc.message)[:160],
                    )  # fmt: skip
                    if search and exc.code in (400, 403, 429):
                        raise _SearchRefusedError(str(exc.code)) from exc
                    if exc.code == 429:
                        _block_model(model, exc)
                        break
                    if exc.code == 404:
                        break  # this model doesn't exist for this key; try the next
                    if exc.code not in RETRYABLE_STATUS:
                        raise _translate(exc) from exc
                except Exception as exc:
                    if not _is_transport_error(exc):
                        raise
                    last = exc
                    logger.warning("Gemini %s network error (attempt %s): %s", model, attempt, exc)
                if attempt < attempts:
                    time.sleep(delay)
                    delay *= 2
            logger.warning("Gemini model %s unavailable; trying the next one", model)
        if last is None:
            raise AIUpstreamError("No Gemini model is configured.")
        if isinstance(last, errors.APIError):
            raise _translate(last) from last
        raise AIUpstreamError("Couldn't reach the AI provider. Please retry.") from last

    def generate[T: BaseModel](
        self, *, system: str, prompt: str, schema: type[T], use_search: bool
    ) -> GenerationResult[T]:
        warnings: list[str] = []
        started = time.perf_counter()
        deadline = time.monotonic() + self.total_timeout_seconds
        if use_search and not search_available():
            use_search = False
            warnings.append(SEARCH_UNAVAILABLE_WARNING)
        try:
            response, used = self._request(
                prompt,
                self._config(system, schema, use_search),
                search=use_search,
                deadline=deadline,
            )
        except _SearchRefusedError as exc:
            logger.warning("Search grounding refused (%s); continuing without it", exc)
            block_search()
            warnings.append(SEARCH_UNAVAILABLE_WARNING)
            use_search = False
            response, used = self._request(
                prompt, self._config(system, schema, False), deadline=deadline
            )
        if used != self.model:
            warnings.append(f"{self.model} was busy, so this was generated by {used}.")

        latency_ms = int((time.perf_counter() - started) * 1000)
        text = response.text or ""
        try:
            data = schema.model_validate_json(text)
        except ValidationError as exc:
            logger.error("Gemini returned invalid JSON for %s: %s", schema.__name__, exc)
            raise AIUpstreamError(
                "The AI model returned an incomplete answer. Please retry."
            ) from exc

        sources, queries = _grounding(response)
        usage = response.usage_metadata
        result = GenerationResult(
            data=data,
            model=used,
            grounded=use_search and bool(sources),
            sources=sources,
            search_queries=queries,
            input_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
            latency_ms=latency_ms,
            warnings=warnings,
        )
        if use_search and not sources:
            result.warnings.append(
                "The model did not cite any web sources for this answer. Verify key facts."
            )
        logger.info(
            "Gemini %s: %s ms, tokens in=%s out=%s, sources=%s",
            schema.__name__,
            latency_ms,
            result.input_tokens,
            result.output_tokens,
            len(sources),
        )
        return result

    def answer_with_tools(
        self,
        *,
        system: str,
        question: str,
        tools: list[ToolSpec],
        execute: ToolExecutor,
        max_rounds: int = 6,
    ) -> ToolAnswer:
        """Let the model call `tools` (executed locally) until it writes a final answer."""
        types = self._types
        declarations = [
            types.FunctionDeclaration(
                name=t.name, description=t.description, parameters_json_schema=t.parameters
            )
            for t in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )
        contents: list[Any] = [types.Content(role="user", parts=[types.Part(text=question)])]
        calls: list[ToolCall] = []
        tokens_in = tokens_out = 0
        started = time.perf_counter()
        deadline = time.monotonic() + self.total_timeout_seconds
        models: tuple[str, ...] | None = None  # any model for the first turn, then stick to it
        for _ in range(max_rounds):
            response, used = self._request(contents, config, models=models, deadline=deadline)
            models = (used,)  # thought signatures in the history belong to this model
            usage = response.usage_metadata
            tokens_in += getattr(usage, "prompt_token_count", 0) or 0
            tokens_out += getattr(usage, "candidates_token_count", 0) or 0
            requested = response.function_calls or []
            if not requested:
                return ToolAnswer(
                    text=response.text or "",
                    model=models[0] if models else self.model,
                    calls=calls,
                    input_tokens=tokens_in,
                    output_tokens=tokens_out,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
            # Keep the model's turn (including thought signatures) in the history.
            contents.append(response.candidates[0].content)
            parts = []
            for fc in requested:
                call = run_tool(execute, fc.name or "", dict(fc.args or {}))
                calls.append(call)
                payload = {"error": call.error} if call.error else {"result": call.result}
                parts.append(types.Part.from_function_response(name=call.name, response=payload))
            contents.append(types.Content(role="user", parts=parts))
        return ToolAnswer(
            text="I couldn't finish the analysis within the allowed number of steps. "
            "Try a narrower question.",
            model=models[0] if models else self.model,
            calls=calls,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            latency_ms=int((time.perf_counter() - started) * 1000),
            stopped_early=True,
        )


MAX_TOOL_RESULT_CHARS = 12_000


def run_tool(execute: ToolExecutor, name: str, args: dict[str, Any]) -> ToolCall:
    """Run one tool call, turning errors into messages the model can react to."""
    try:
        result = execute(name, args)
    except Exception as exc:  # the model should see the error and adjust
        logger.info("Tool %s(%s) failed: %s", name, args, exc)
        return ToolCall(name=name, args=args, result=None, error=str(exc)[:500])
    text = json.dumps(result, default=str)
    if len(text) > MAX_TOOL_RESULT_CHARS:
        return ToolCall(
            name=name,
            args=args,
            result={"truncated": True, "preview": text[:MAX_TOOL_RESULT_CHARS]},
        )
    return ToolCall(name=name, args=args, result=json.loads(text))  # plain JSON types only


def _translate(exc: Exception) -> AIError:
    code = getattr(exc, "code", None)
    if code == 429:
        return AIRateLimitedError("The AI provider is rate limiting requests. Try again shortly.")
    if code in (401, 403):
        return AINotConfiguredError("The Gemini API key was rejected. Check GEMINI_API_KEY.")
    if code == 404:
        return AINotConfiguredError(
            "The configured Gemini model was not found. Check GEMINI_MODEL."
        )
    return AIUpstreamError("The AI provider returned an error. Please retry.")


def _grounding(response) -> tuple[list[Source], list[str]]:  # type: ignore[no-untyped-def]
    candidates = response.candidates or []
    metadata = candidates[0].grounding_metadata if candidates else None
    if metadata is None:
        return [], []
    sources: list[Source] = []
    seen: set[str] = set()
    for chunk in metadata.grounding_chunks or []:
        web = chunk.web
        if web is None or not web.uri or web.uri in seen:
            continue
        seen.add(web.uri)
        sources.append(Source(title=web.title or web.domain or web.uri, url=web.uri))
    return sources, list(metadata.web_search_queries or [])
