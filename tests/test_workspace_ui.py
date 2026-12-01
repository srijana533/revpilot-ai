"""Streamlit account and workspace views against an isolated FastAPI test client."""

from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from revpilot.ui import common, workspace_session
from tests.test_workspaces import REVENUE, company, signup, upload

ENTRY = Path(__file__).resolve().parents[1] / "frontend" / "Home.py"


@pytest.fixture
def ui(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    def local_request(method: str, path: str, **kwargs: Any) -> httpx.Response:
        kwargs.pop("timeout", None)
        response = client.request(method, path, **kwargs)
        if response.is_error:
            raise common._error_from(response)
        return response

    monkeypatch.setattr(workspace_session, "request", local_request)
    monkeypatch.setattr(common, "request", local_request)
    common.cached_get.clear()
    return AppTest.from_file(str(ENTRY), default_timeout=30)


def _click(app: AppTest, label: str) -> AppTest:
    return next(item for item in app.button if item.label == label).click().run()


def test_account_ui_register_create_resume_and_sign_out(ui: AppTest) -> None:
    ui.run()
    ui.switch_page("views/settings.py").run()
    ui.radio[0].set_value("Register").run()
    next(item for item in ui.text_input if item.label == "Email").input(
        f"{uuid4().hex}@example.test"
    )
    next(item for item in ui.text_input if item.label == "Password").input(
        "test-only-long-password"
    )
    _click(ui, "Register")
    assert ui.session_state[workspace_session.TOKEN]
    next(item for item in ui.text_input if item.label == "Company name").input("AppTest business")
    _click(ui, "Create workspace")
    assert not ui.exception and ui.session_state["company_selected"]["onboarding_step"] == 2
    _click(ui, "Save and continue")
    assert ui.session_state["company_selected"]["onboarding_step"] == 3
    _click(ui, "Continue")
    assert ui.session_state["company_selected"]["onboarding_step"] == 4
    _click(ui, "Launch workspace")
    assert ui.session_state["company_selected"]["onboarding_step"] == 5
    _click(ui, "Sign out")
    assert workspace_session.TOKEN not in ui.session_state


def test_private_ui_analytics_planning_assumptions_and_history(
    ui: AppTest, client: TestClient
) -> None:
    token, _ = signup(client)
    url = company(client, token)
    upload(client, url, token, REVENUE)
    ui.session_state[workspace_session.TOKEN] = token["Authorization"][7:]
    ui.session_state["company_next"] = url.rsplit("/", 1)[1]
    ui.run()
    ui.switch_page("views/revenue.py").run()
    assert not ui.exception
    assert any(item.label == "Total recorded revenue" for item in ui.metric)
    _click(ui, "Run company forecast")
    assert any("nine consecutive" in item.value for item in ui.info)
    ui.switch_page("views/data.py").run()
    _click(ui, "Save assumptions")
    assert any("assumptions saved" in item.value for item in ui.success)
    ui.switch_page("views/goal_planner.py").run()
    _click(ui, "Calculate company plan")
    assert any("budget and customer target" in item.value for item in ui.info)
    next(item for item in ui.number_input if item.label.startswith("Budget")).set_value(1000.0)
    next(item for item in ui.number_input if item.label == "Customer target").set_value(10)
    next(item for item in ui.number_input if item.label == "Lead conversion (%)").set_value(20.0)
    next(item for item in ui.number_input if item.label == "Cost per lead").set_value(5.0)
    _click(ui, "Calculate company plan")
    assert any(item.label == "Required budget" for item in ui.metric)
    ui.switch_page("views/analyst.py").run()
    ui.text_area[0].input("What is my revenue?")
    _click(ui, "Ask analyst")
    assert any("[total_revenue]" in item.value for item in ui.text)
    _click(ui, "Delete answer")
    assert not ui.exception
    ui.switch_page("views/integrations.py").run()
    assert not ui.exception and any(item.label == "Connectors" for item in ui.tabs)


def test_private_ui_model_and_strategies_empty_states(ui: AppTest, client: TestClient) -> None:
    token, _ = signup(client)
    url = company(client, token)
    upload(client, url, token, REVENUE)
    ui.session_state[workspace_session.TOKEN] = token["Authorization"][7:]
    ui.session_state["company_next"] = url.rsplit("/", 1)[1]
    ui.run()
    for page in ("leads", "churn"):
        ui.switch_page(f"views/{page}.py").run()
        _click(ui, "Evaluate model readiness and score")
        assert any("dated historical" in item.value for item in ui.info)
    ui.switch_page("views/segmentation.py").run()
    _click(ui, "Segment company customers")
    assert any("20 customers" in item.value for item in ui.info)
    ui.switch_page("views/marketing.py").run()
    _click(ui, "Create private strategy")
    assert any(item.label.startswith("Saved strategy") for item in ui.expander)
    assert not ui.exception
