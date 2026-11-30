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
AI_TIMEOUT = 320  # seconds; above the API's own 280 s AI deadline, so its message shows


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


CURRENCY_SYMBOL = {
    "USD": "$",
    "BRL": "R$",
    "INR": "₹",
    "EUR": "€",
    "GBP": "£",
    "AUD": "A$",
    "CAD": "C$",
    "SGD": "S$",
}


def money(value: float | None, digits: int = 0, currency: str = "USD") -> str:
    if value is None:
        return "n/a"
    symbol = CURRENCY_SYMBOL.get(currency, currency + " ")
    sign = "-" if value < 0 else ""
    value = abs(value)
    if currency == "INR" and value >= 100_000:  # Indian units: lakh and crore
        if value >= 10_000_000:
            return f"{sign}{symbol}{value / 10_000_000:,.2f} Cr"
        return f"{sign}{symbol}{value / 100_000:,.2f} L"
    if value >= 1_000_000:
        return f"{sign}{symbol}{value / 1_000_000:,.2f}M"
    if value >= 100_000:
        return f"{sign}{symbol}{value / 1_000:,.0f}k"
    return f"{sign}{symbol}{value:,.{digits}f}"


def pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}x"


# --- Provenance labelling --------------------------------------------------------

PROVENANCE = {
    "actual": ("🟢", "Actual", "Counted directly from the dataset"),
    "input": ("✏️", "Your input", "Entered by you"),
    "recorded": ("🟢", "Recorded", "Recorded in the dataset"),
    "assumption": ("🟡", "Assumption", "An editable assumption, not in the data"),
    "estimate": ("🟠", "Estimate", "Calculated from actual data and assumptions"),
    "projection": ("🔵", "Projection", "Forward-looking, calculated by RevPilot"),
    "model": ("🟣", "Model", "Predicted by a machine-learning model"),
    "ai": ("🤖", "AI suggestion", "Written by AI, not backed by a data point"),
}


def badge(kind: str) -> str:
    icon, label, _ = PROVENANCE.get(kind, ("⚪", kind, ""))
    return f"{icon} {label}"


def metric(
    column: Any,
    label: str,
    value: str,
    kind: str,
    help_text: str | None = None,
    delta: str | None = None,
) -> None:
    """st.metric with a provenance icon in the label and its meaning in the tooltip."""
    icon, name, meaning = PROVENANCE.get(kind, ("⚪", kind, ""))
    tip = f"{name}: {meaning}." + (f" {help_text}" if help_text else "")
    # Deltas here are context ("plan: 40"), not changes, so no colour and no arrow.
    column.metric(
        f"{icon} {label}",
        value,
        delta=delta,
        help=tip,
        delta_color="off" if delta else "normal",
        delta_arrow="off" if delta else "auto",
    )


def legend() -> None:
    st.caption(
        "  ·  ".join(
            f"{icon} **{label}**: {meaning.lower()}"
            for icon, label, meaning in (
                PROVENANCE[k]
                for k in ("actual", "assumption", "estimate", "projection", "model", "ai")
            )
        )
    )


# --- Datasets ----------------------------------------------------------------------


def datasets(module: str | None = None) -> list[dict[str, Any]]:
    try:
        rows = cached_get("/api/v1/datasets")
    except APIError as exc:
        show_error(exc)
        st.stop()
    return [d for d in rows if module is None or module in d["modules"]]


def dataset_picker(
    module: str | None, key: str, allow: tuple[str, ...] | None = None, sidebar: bool = True
) -> dict[str, Any]:
    """Select box of loaded datasets (for a module and/or an allow-list), real data first."""
    options = [d for d in datasets(module) if allow is None or d["key"] in allow]
    if not options:
        st.warning(
            "No dataset for this module is loaded yet. Run `revpilot-ingest` (or "
            "`revpilot-bootstrap`) and refresh."
        )
        st.stop()
    labels = {
        d["key"]: f"{d['title']} · {'Real data' if d['kind'] == 'real' else 'Synthetic demo'}"
        for d in options
    }
    container = st.sidebar if sidebar else st
    chosen = container.selectbox("Dataset", list(labels), format_func=lambda k: labels[k], key=key)
    return next(d for d in options if d["key"] == chosen)


def data_banner(dataset: dict[str, Any]) -> None:
    """Where the numbers come from, and what to watch out for."""
    period = dataset.get("periods") or {}
    span = ""
    if period.get("revenue"):
        span = f" · Revenue {period['revenue'][0][:7]} to {period['revenue'][1][:7]}"
    elif period.get("funnel"):
        span = f" · Leads {period['funnel'][0][:7]} to {period['funnel'][1][:7]}"
    if dataset["kind"] == "real":
        source = f"[source]({dataset['source_url']})" if dataset.get("source_url") else ""
        head = f"📊 **Real data:** {dataset['title']} ({dataset['currency']}){span} · {source} · {dataset['license']}"
    else:
        head = f"🧪 **Synthetic demo data** ({dataset['currency']}){span}: simulated, not real business results."
    with st.expander(head, expanded=False):
        st.write(dataset.get("description", ""))
        for note in dataset.get("quality_notes", []):
            st.markdown(f"- {note}")


def header(title: str, icon: str, caption: str) -> None:
    st.title(f"{icon} {title}")
    st.caption(caption)


STYLE = """
<style>
[data-testid="stMetric"] { background: #f7f8fc; border: 1px solid #e6e8f0; border-radius: 10px; padding: 10px 14px; }
[data-testid="stMetricLabel"] p { font-size: 0.85rem; }
div[data-testid="stExpander"] details { border-radius: 10px; }
.rp-card { border: 1px solid #e6e8f0; border-radius: 12px; padding: 14px 16px; background: #fff; margin-bottom: 8px; }
.rp-pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; margin-right: 4px; }
.rp-data { background: #e7f6ec; color: #17663a; }
.rp-ai { background: #eef0ff; color: #3b3fb6; }
.rp-warn { background: #fff4e0; color: #8a5300; }
</style>
"""


def apply_style() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)
