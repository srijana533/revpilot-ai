"""Shared helpers for the Streamlit pages: API calls, error display, formatting.

Pages only talk to the backend over HTTP, so this frontend could be replaced
without touching the API.
"""

from typing import Any

import httpx
import streamlit as st

from revpilot.config import get_settings

API_BASE_URL = get_settings().api_base_url.rstrip("/")
PUBLIC_API_URL = (get_settings().public_api_url or API_BASE_URL).rstrip("/")
AI_TIMEOUT = 240  # seconds; grounded research can take a while


class APIError(Exception):
    def __init__(self, message: str, status: int | None = None, details: list[str] | None = None):
        super().__init__(message)
        self.status = status
        self.details = details or []


def _error_from(response: httpx.Response) -> APIError:
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = response.text[:300]
    if isinstance(detail, dict) and "errors" in detail:
        errors = [str(e) for e in detail["errors"]]
        return APIError(errors[0], response.status_code, errors[1:])
    if isinstance(detail, list):  # FastAPI validation errors
        messages = [
            f"{' > '.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}" for e in detail
        ]
        return APIError("Some inputs are invalid.", response.status_code, messages)
    return APIError(str(detail or f"HTTP {response.status_code}"), response.status_code)


def request(method: str, path: str, timeout: float = 30, **kwargs: Any) -> httpx.Response:
    try:
        response = httpx.request(method, f"{API_BASE_URL}{path}", timeout=timeout, **kwargs)
    except httpx.TimeoutException as exc:
        raise APIError("The request timed out. Please try again.") from exc
    except httpx.HTTPError as exc:
        raise APIError(f"Cannot reach the API at {API_BASE_URL}.") from exc
    if response.status_code >= 400:
        raise _error_from(response)
    return response


def get(path: str, **params: Any) -> Any:
    return request("GET", path, params={k: v for k, v in params.items() if v is not None}).json()


@st.cache_data(ttl=60, show_spinner=False)
def cached_get(path: str, params: tuple[tuple[str, Any], ...] = ()) -> Any:
    return request("GET", path, params=list(params)).json()


def post(path: str, timeout: float = 60, **kwargs: Any) -> Any:
    return request("POST", path, timeout=timeout, **kwargs).json()


def show_error(error: APIError) -> None:
    st.error(str(error))
    for detail in error.details[:15]:
        st.caption(f"• {detail}")


def setup_page(title: str, icon: str, caption: str) -> None:
    st.set_page_config(page_title=f"{title} · RevPilot AI", page_icon=icon, layout="wide")
    st.title(f"{icon} {title}")
    st.caption(caption)


def require_data() -> None:
    """Stop the page with a helpful message if the API or data isn't ready."""
    try:
        health = cached_get("/health")
    except APIError as exc:
        show_error(exc)
        st.stop()
    if health.get("database") != "ok":
        st.error("The API is up but the database is unavailable.")
        st.stop()


def money(value: float | None, digits: int = 0) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    return f"${value:,.{digits}f}"


def pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}x"
