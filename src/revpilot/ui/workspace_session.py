"""Private Streamlit requests never use the public response cache."""

from typing import Any

import streamlit as st

from revpilot.config import get_settings
from revpilot.ui.common import APIError, request, show_error

TOKEN = "company_token"
ACTIVE = "company_active"
BENCHMARK = "Public benchmarks"


def clear_private() -> None:
    for key in list(st.session_state):
        if str(key).startswith("company_"):
            del st.session_state[key]


def private(method: str, path: str, **kwargs: Any) -> Any:
    token = st.session_state.get(TOKEN)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        response = request(method, "/api/v1" + path, headers=headers, **kwargs)
    except APIError as exc:
        if token and exc.status == 401:
            clear_private()
        raise
    if response.status_code == 204:
        return None
    if response.headers.get("Content-Type", "").startswith("text/csv"):
        return response.content
    return response.json()


def path(company: dict, suffix: str = "") -> str:
    return f"/workspaces/{company['id']}{suffix}"


def selected() -> dict | None:
    return st.session_state.get("company_selected")


def sidebar() -> dict | None:
    if not st.session_state.get(TOKEN):
        st.sidebar.caption("Public benchmark workspace")
        if get_settings().company_workspaces_available:
            st.sidebar.page_link("views/settings.py", label="Sign in or create a workspace")
        return None
    try:
        companies = private("GET", "/workspaces")
    except APIError as exc:
        st.session_state.pop("company_selected", None)
        with st.sidebar:
            show_error(exc)
        return None
    by_id = {row["id"]: row for row in companies}
    options = [BENCHMARK, *by_id]
    next_workspace = st.session_state.pop("company_next", None)
    if next_workspace in by_id:
        st.session_state[ACTIVE] = next_workspace
    if st.session_state.get(ACTIVE) not in options:
        st.session_state[ACTIVE] = BENCHMARK
    chosen = st.sidebar.selectbox(
        "Data workspace",
        options,
        key=ACTIVE,
        format_func=lambda key: by_id[key]["name"] if key in by_id else BENCHMARK,
    )
    result = by_id.get(chosen)
    st.session_state["company_selected"] = result
    if result:
        st.sidebar.caption(f"Private company data · {result['role'].title()}")
    return result
