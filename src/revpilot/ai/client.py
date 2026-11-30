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


class GeminiClient:
    def __init__(self, api_key: str, model: str, timeout_seconds: int = 120) -> None:
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=timeout_seconds * 1000)
        )
        self.model = model

    def _config(self, system: str, schema: type[BaseModel], use_search: bool):  # type: ignore[no-untyped-def]
        types = self._types
        return types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            tools=[types.Tool(google_search=types.GoogleSearch())] if use_search else None,
            temperature=0.4,
        )

    def _call(self, system: str, prompt: str, schema: type[BaseModel], use_search: bool):  # type: ignore[no-untyped-def]
        from google.genai import errors

        delay = 2.0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                return self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=self._config(system, schema, use_search),
                )
            except errors.APIError as exc:
                retryable = exc.code in RETRYABLE_STATUS
                logger.warning(
                    "Gemini call failed (attempt %s/%s, status %s): %s",
                    attempt,
                    MAX_ATTEMPTS,
                    exc.code,
                    exc.message,
                )
                if not retryable or attempt == MAX_ATTEMPTS:
                    raise
                time.sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")

    def generate[T: BaseModel](
        self, *, system: str, prompt: str, schema: type[T], use_search: bool
    ) -> GenerationResult[T]:
        from google.genai import errors

        warnings: list[str] = []
        started = time.perf_counter()
        try:
            response = self._call(system, prompt, schema, use_search)
        except errors.APIError as exc:
            if use_search and exc.code in (400, 403, 429):
                # Free-tier keys can't use Search grounding; fall back so the
                # feature still works, and label the result as ungrounded.
                logger.warning("Search grounding unavailable (%s); retrying without it", exc.code)
                warnings.append(
                    "Google Search grounding was unavailable for this API key, so this report "
                    "is based on the model's training data only and has no live sources. "
                    "Verify facts such as pricing before relying on them."
                )
                use_search = False
                try:
                    response = self._call(system, prompt, schema, use_search)
                except errors.APIError as retry_exc:
                    raise _translate(retry_exc) from retry_exc
            else:
                raise _translate(exc) from exc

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
            model=self.model,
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

    def _generate_raw(self, contents: list[Any], config: Any) -> Any:
        from google.genai import errors

        delay = 2.0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                return self._client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except errors.APIError as exc:
                if exc.code not in RETRYABLE_STATUS or attempt == MAX_ATTEMPTS:
                    raise _translate(exc) from exc
                logger.warning("Gemini tool call failed (status %s); retrying", exc.code)
                time.sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")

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
        for _ in range(max_rounds):
            response = self._generate_raw(contents, config)
            usage = response.usage_metadata
            tokens_in += getattr(usage, "prompt_token_count", 0) or 0
            tokens_out += getattr(usage, "candidates_token_count", 0) or 0
            requested = response.function_calls or []
            if not requested:
                return ToolAnswer(
                    text=response.text or "",
                    model=self.model,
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
            model=self.model,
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
