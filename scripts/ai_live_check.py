"""Live checks against the real Gemini API. Never prints the key.

Usage:
    python scripts/ai_live_check.py key                 # is the key readable?
    python scripts/ai_live_check.py ping                # reach the model? is Search allowed?
    python scripts/ai_live_check.py models m1 m2 ...    # latency of a small JSON task per model
"""

import sys
import time

from pydantic import BaseModel

from revpilot.config import Settings


def _client():  # type: ignore[no-untyped-def]
    from google import genai
    from google.genai import types

    s = Settings()
    if s.gemini_api_key is None:
        raise SystemExit("No key")
    return genai.Client(
        api_key=s.gemini_api_key.get_secret_value(), http_options=types.HttpOptions(timeout=90_000)
    )


def check_key() -> int:
    s = Settings()
    value = s.gemini_api_key.get_secret_value() if s.gemini_api_key else ""
    print("key set:", bool(value), "| length:", len(value))
    print("contains spaces or quotes:", any(c in value for c in " \"'"))
    print("model:", s.gemini_model, "| search enabled:", s.gemini_use_search)
    return 0 if value else 1


def ping() -> int:
    from google.genai import errors, types

    client, model = _client(), Settings().gemini_model
    for label, config in (
        ("plain", types.GenerateContentConfig(temperature=0)),
        (
            "google_search",
            types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())]),
        ),
    ):
        started = time.perf_counter()
        try:
            r = client.models.generate_content(
                model=model, contents="Reply with the single word: ready", config=config
            )
            print(
                f"{label}: OK in {(time.perf_counter() - started) * 1000:.0f} ms -> {(r.text or '').strip()[:40]!r}"
            )
        except errors.APIError as exc:
            print(f"{label}: HTTP {exc.code} {exc.status}: {str(exc.message)[:200]}")
    return 0


class Idea(BaseModel):
    title: str
    channel: str
    why: str


class Ideas(BaseModel):
    ideas: list[Idea]


def models(names: list[str]) -> int:
    from google.genai import errors, types

    client = _client()
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=Ideas.model_json_schema(),
        temperature=0.4,
    )
    prompt = "Give 5 marketing campaign ideas for an online course platform in India."
    for name in names:
        started = time.perf_counter()
        try:
            r = client.models.generate_content(model=name, contents=prompt, config=config)
            ok = Ideas.model_validate_json(r.text or "")
            u = r.usage_metadata
            print(f"{name}: OK {time.perf_counter() - started:.1f}s, {len(ok.ideas)} ideas, "
                  f"tokens out {getattr(u, 'candidates_token_count', None)}, thinking {getattr(u, 'thoughts_token_count', None)}")  # fmt: skip
        except errors.APIError as exc:
            print(f"{name}: HTTP {exc.code} {exc.status}: {str(exc.message)[:150]}")
        except Exception as exc:
            print(f"{name}: {type(exc).__name__}: {str(exc)[:150]}")
        time.sleep(4)
    return 0


def main() -> int:
    command, args = sys.argv[1], sys.argv[2:]
    if command == "models":
        return models(args)
    if command == "thinking":
        return thinking(args)
    if command == "quota":
        return quota(args)
    return {"key": check_key, "ping": ping}[command]()


def thinking(names: list[str]) -> int:
    """Latency of the same JSON task at each thinking level."""
    from google.genai import errors, types

    client = _client()
    prompt = "Give 5 marketing campaign ideas for an online course platform in India."
    for name in names:
        for level in ("LOW", None):
            cfg = dict(
                response_mime_type="application/json",
                response_json_schema=Ideas.model_json_schema(),
            )
            if level:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_level=level)
            started = time.perf_counter()
            try:
                r = client.models.generate_content(
                    model=name, contents=prompt, config=types.GenerateContentConfig(**cfg)
                )
                Ideas.model_validate_json(r.text or "")
                print(f"{name} thinking={level or 'default'}: {time.perf_counter() - started:.1f}s, "
                      f"thinking tokens {getattr(r.usage_metadata, 'thoughts_token_count', None)}")  # fmt: skip
            except errors.APIError as exc:
                print(
                    f"{name} thinking={level or 'default'}: HTTP {exc.code}: {str(exc.message)[:120]}"
                )
            except Exception as exc:  # timeouts and network errors
                print(
                    f"{name} thinking={level or 'default'}: {type(exc).__name__} after {time.perf_counter() - started:.0f}s"
                )
            sys.stdout.flush()
            time.sleep(4)
    return 0


def quota(names: list[str]) -> int:
    """Show which quota a 429 refers to (per minute vs per day) for each model."""
    from google.genai import errors

    client = _client()
    for name in names:
        try:
            client.models.generate_content(model=name, contents="Say ok")
            print(f"{name}: OK (not rate limited right now)")
        except errors.APIError as exc:
            details = (
                (exc.details or {}).get("error", {}).get("details", [])
                if isinstance(exc.details, dict)
                else []
            )
            ids = [
                v.get("quotaId")
                for d in details
                for v in d.get("violations", [])
                if v.get("quotaId")
            ]
            retry = [d.get("retryDelay") for d in details if d.get("retryDelay")]
            print(
                f"{name}: HTTP {exc.code} {exc.status} quota={ids or 'n/a'} retry_after={retry or 'n/a'}"
            )
        sys.stdout.flush()
        time.sleep(3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
