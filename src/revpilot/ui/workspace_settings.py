"""Account, onboarding, and workspace administration views."""

import json

import streamlit as st

from revpilot.config import get_settings
from revpilot.services.currency import SUPPORTED
from revpilot.ui.common import APIError, show_error
from revpilot.ui.theme import page_header
from revpilot.ui.workspace_session import TOKEN, clear_private, path, private, selected
from revpilot.workspaces.schemas import INDUSTRIES, STAGES

STEPS = [
    "Company Profile",
    "Business Details",
    "Connect Data",
    "Review Analytics",
    "Launch Workspace",
]


def _choice(label: str, options: tuple[str, ...], value: str | None) -> str | None:
    return st.selectbox(label, options, index=options.index(value) if value in options else None)


def _profile(initial: dict) -> dict:
    left, right = st.columns(2)
    with left:
        name = st.text_input("Company name", value=initial.get("name", ""), max_chars=120)
        web = st.text_input("Company website", value=initial.get("website", ""))
        industry = _choice("Industry", INDUSTRIES, initial.get("industry"))
        country = st.text_input("Country", value=initial.get("country", ""), max_chars=80)
    with right:
        currency = _choice("Reporting currency", SUPPORTED, initial.get("currency", "USD"))
        stage = _choice("Company stage", STAGES, initial.get("stage"))
        model = st.text_input(
            "Business model", value=initial.get("business_model", ""), max_chars=120
        )
        description = st.text_area(
            "Product or service", initial.get("description", ""), max_chars=2000
        )
    return {
        "name": name,
        "website": web or None,
        "industry": industry,
        "country": country or None,
        "currency": currency or "USD",
        "stage": stage,
        "business_model": model or None,
        "description": description or None,
    }


def _details(initial: dict) -> dict:
    left, right = st.columns(2)
    with left:
        values = {
            field: st.text_area(label, initial.get(field, ""), max_chars=limit) or None
            for field, label, limit in (
                ("target_audience", "Target audience", 800),
                ("ideal_customer", "Ideal customer profile", 800),
                ("growth_target", "Growth target", 800),
                ("challenges", "Main challenges", 1200),
            )
        }
        channels = st.text_input(
            "Acquisition channels, separated by commas", ", ".join(initial.get("channels", []))
        )
        values["channels"] = [item.strip() for item in channels.split(",") if item.strip()]
    with right:
        for field, label in (
            ("selling_price", "Average selling price"),
            ("arpa", "Average revenue per account"),
            ("customers", "Current customers"),
            ("target_customers", "Target new customers"),
            ("monthly_revenue", "Monthly revenue"),
            ("marketing_budget", "Monthly marketing budget"),
            ("cac", "Customer acquisition cost"),
        ):
            values[field] = st.number_input(
                label,
                min_value=1
                if field == "target_customers"
                else (0 if field == "customers" else 0.0),
                value=initial.get(field),
            )
        old = initial.get("conversion_rate")
        rate = st.number_input(
            "Conversion rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=old * 100.0 if old is not None else None,
        )
        values["conversion_rate"] = rate / 100.0 if rate is not None else None
    return values


def _auth_form() -> None:
    action = st.radio("Account", ["Sign in", "Register"], horizontal=True)
    with st.form("account_credentials", clear_on_submit=True):
        email = st.text_input("Email", max_chars=254)
        password = st.text_input("Password", type="password", max_chars=128)
        if action == "Register":
            st.caption("Use at least 12 characters.")
        if st.form_submit_button(action, type="primary"):
            result = private(
                "POST",
                "/accounts/register" if action == "Register" else "/accounts/login",
                json={"email": email, "password": password},
            )
            st.session_state[TOKEN] = result["token"]
            st.rerun()


def _wizard(company: dict) -> None:
    step = company["onboarding_step"]
    if step >= 5:
        return
    st.progress((step - 1) / 4, text=f"Step {step} of 5 · {STEPS[step - 1]}")
    if step == 2:
        st.caption("Leave unknown metrics blank. Save business details to continue.")
        return
    if step == 3:
        st.page_link("views/integrations.py", label="Connect data", icon=":material/upload_file:")
    if step == 4:
        st.page_link(
            "views/revenue.py", label="Review company analytics", icon=":material/show_chart:"
        )
    if st.button("Continue" if step == 3 else "Launch workspace"):
        private("PUT", path(company, "/onboarding"), json={"step": step + 1})
        st.rerun()


def settings_page() -> None:
    page_header("Settings", "", "Manage your account, company and workspace access.")
    if not get_settings().company_workspaces_available:
        st.info("Company workspaces are awaiting deployment configuration.")
        return
    try:
        if not st.session_state.get(TOKEN):
            _auth_form()
            return
        account = private("GET", "/accounts/me")
        st.text(account["email"])
        if st.button("Sign out"):
            private("POST", "/accounts/logout")
            clear_private()
            st.rerun()
        company = selected()
        with (
            st.expander("Create a company workspace", expanded=company is None),
            st.form("company_create"),
        ):
            st.caption("Step 1 of 5 · Company Profile")
            data = _profile({})
            if st.form_submit_button("Create workspace", type="primary"):
                result = private("POST", "/workspaces", json=data)
                st.session_state["company_next"] = result["id"]
                st.rerun()
        with (
            st.expander("Join with an invitation"),
            st.form("company_accept", clear_on_submit=True),
        ):
            code = st.text_input("Invitation code", type="password", max_chars=43)
            if st.form_submit_button("Join workspace"):
                result = private("POST", "/workspace-invites/accept", json={"token": code})
                st.session_state["company_next"] = result["id"]
                st.rerun()
        if company is None:
            return
        company = private("GET", path(company))
        st.subheader(company["name"])
        if company["role"] == "member":
            st.caption("Only owners and admins can update the workspace profile.")
            return
        _wizard(company)
        with st.expander("Company profile"), st.form(f"company_profile_{company['id']}"):
            profile = _profile(company["profile"])
            if st.form_submit_button("Save company profile"):
                private("PUT", path(company, "/profile"), json=profile)
                st.rerun()
        with (
            st.expander("Business details", expanded=company["onboarding_step"] == 2),
            st.form(f"company_business_{company['id']}"),
        ):
            values = _details(company["business"])
            if st.form_submit_button("Save and continue", type="primary"):
                private("PUT", path(company, "/business"), json=values)
                st.rerun()
        _members(company)
    except APIError as exc:
        show_error(exc)


def _members(company: dict) -> None:
    owner = company["role"] == "owner"
    with st.expander("Workspace members"):
        members = private("GET", path(company, "/members"))
        st.dataframe(
            [{"Email": row["email"], "Role": row["role"]} for row in members], hide_index=True
        )
        role = st.selectbox("Invitation role", ["member", "admin"] if owner else ["member"])
        if st.button("Create invitation"):
            invite = private("POST", path(company, "/invites"), json={"role": role})
            st.code(invite["token"])
            st.caption("Share this one-use code with the recipient. It expires in 24 hours.")
        if owner and (
            removable := {row["id"]: row["email"] for row in members if row["role"] != "owner"}
        ):
            member = st.selectbox(
                "Member to remove", list(removable), format_func=removable.__getitem__, index=None
            )
            if st.button("Remove member", disabled=member is None):
                private("DELETE", path(company, f"/members/{member}"))
                st.rerun()
    with st.expander("Recent workspace activity"):
        st.dataframe(private("GET", path(company, "/audit")), hide_index=True)
    if owner:
        with st.expander("Workspace export and deletion"):
            key = f"company_export_{company['id']}"
            if st.button("Prepare JSON export"):
                st.session_state[key] = private("GET", path(company, "/export"))
            if key in st.session_state:
                st.download_button(
                    "Download workspace JSON",
                    json.dumps(st.session_state[key], indent=2),
                    file_name="revpilot-workspace.json",
                    mime="application/json",
                )
            st.warning("Deleting the workspace erases its company data and memberships.")
            confirm = st.text_input("Type the workspace name to confirm deletion")
            if st.button("Delete workspace", disabled=confirm != company["name"]):
                private("DELETE", path(company), params={"confirm_name": confirm})
                st.session_state.pop(key, None)
                st.rerun()
