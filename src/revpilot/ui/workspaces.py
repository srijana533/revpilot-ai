"""Company views at the established RevPilot URLs."""

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from revpilot.ui.common import AI_TIMEOUT, APIError, money, pct, show_error
from revpilot.ui.theme import page_header
from revpilot.ui.workspace_session import path, private, sidebar  # noqa: F401
from revpilot.workspaces.intelligence import METRICS, MONEY_KEYS, RATE_KEYS


def _metric(key: str, item: dict, currency: str, col: Any) -> None:
    value = item["value"]
    if value is None:
        display = "Unavailable"
    elif key in MONEY_KEYS:
        display = money(value, digits=2, currency=currency)
    elif key in RATE_KEYS:
        display = pct(value)
    else:
        display = f"{value:,}"
    col.metric(METRICS[key], display, help=item["missing"] or item["calculation"])
    col.caption(item["provenance"].title() if value is not None else item["missing"])


def overview(company: dict, mode: str) -> None:
    context = private("GET", path(company, "/analytics"))
    if not context["datasets"]:
        st.info("Import company records to populate this dashboard.")
        st.page_link("views/integrations.py", label="Connect your data")
        return
    groups = {
        "leads": (
            "leads",
            "qualified_leads",
            "converted_customers",
            "conversion_rate",
            "cac",
            "cpl",
        ),
        "churn": ("churn_rate", "retention_rate", "ltv"),
        "actions": ("conversion_rate", "cac", "churn_rate"),
    }
    keys = groups.get(
        mode,
        (
            "monthly_revenue",
            "revenue_growth",
            "total_revenue",
            "conversion_rate",
            "cac",
            "cpl",
            "marketing_expenditure",
            "arpa",
            "converted_customers",
        ),
    )
    for start in range(0, len(keys), 3):
        for col, key in zip(st.columns(3), keys[start : start + 3], strict=False):
            _metric(key, context["metrics"][key], context["currency"], col)
    if mode in {"", "revenue"} and context["revenue_months"]:
        frame = pd.DataFrame(context["revenue_months"])
        st.plotly_chart(
            px.line(
                frame,
                x="month",
                y="revenue",
                markers=True,
                labels={"month": "Month", "revenue": context["currency"]},
            ),
            width="stretch",
        )
    if mode == "revenue":
        with st.expander("Forecast"):
            if st.button("Run company forecast"):
                result = private("GET", path(company, "/forecast"))
                if result["ready"]:
                    st.caption("Projection · P10, P50 and P90")
                    st.dataframe(result["forecast"], hide_index=True)
                else:
                    st.info(result["warning"])
    if mode == "churn" and context["retention_cohort"]:
        st.dataframe([context["retention_cohort"]], hide_index=True)
    if mode in {"leads", "churn"}:
        prediction_panel(company, mode)
    if mode == "actions":
        for role, label in (("leads", "Lead priorities"), ("churn", "Retention opportunities")):
            with st.expander(label):
                prediction_panel(company, role)
        opportunities = sorted(
            (row for row in context["channels"] if row["cac"] is not None),
            key=lambda row: row["cac"],
        )
        if opportunities:
            st.subheader("Channel opportunities")
            st.caption(
                "Ranked by observed CAC. Review volume and uncertainty before changing spend."
            )
            st.dataframe(
                [
                    {k: row[k] for k in ("channel", "leads", "converted", "cac")}
                    for row in opportunities
                ],
                hide_index=True,
            )
    if mode in {"", "revenue", "leads"} and context["channels"]:
        st.subheader("Channel performance")
        st.dataframe(
            [
                {k: v for k, v in row.items() if k not in {"sources", "spend_months"}}
                for row in context["channels"]
            ],
            hide_index=True,
        )
    with st.expander("Sources and calculation notes"):
        st.dataframe(context["datasets"], hide_index=True)
        for warning in context["warnings"]:
            st.text(warning)


def planning(company: dict) -> None:
    with st.form(f"company_plan_{company['id']}"):
        budget = st.number_input(
            f"Budget ({company['currency']})",
            min_value=0.01,
            value=float(company["business"].get("marketing_budget") or 0) or None,
        )
        target = st.number_input(
            "Customer target", min_value=1, value=company["business"].get("target_customers")
        )
        months = st.number_input("Planning horizon in months", min_value=1, max_value=24, value=1)
        with st.expander("Optional overrides"):
            rate = st.number_input(
                "Lead conversion (%)", min_value=0.01, max_value=100.0, value=None
            )
            cpl = st.number_input("Cost per lead", min_value=0.01, value=None)
        submitted = st.form_submit_button("Calculate company plan", type="primary")
    if not submitted:
        return
    if budget is None or target is None:
        st.info("Enter a budget and customer target.")
        return
    result = private(
        "POST",
        path(company, "/plan"),
        json={
            "budget": budget,
            "target_customers": target,
            "horizon_months": months,
            "conversion_rate": rate / 100 if rate is not None else None,
            "cpl": cpl,
        },
    )
    if result["ready"]:
        a, b, c = st.columns(3)
        a.metric("Required leads", f"{result['required_leads']:,.1f}")
        b.metric("Required budget", money(result["required_budget"], currency=result["currency"]))
        c.metric("Maximum CAC", money(result["max_cac"], currency=result["currency"]))
        st.caption(
            "Projection · "
            + ", ".join(f"{key}: {value}" for key, value in result["assumptions"].items())
        )
        st.dataframe(result["scenarios"], hide_index=True)
        if result["allocation"]:
            st.subheader("Company channel allocation")
            st.dataframe(result["allocation"], hide_index=True)
    for warning in result["warnings"]:
        st.info(warning)


def assumptions(company: dict) -> None:
    context = private("GET", path(company, "/analytics"))
    current = context["assumptions"]
    st.subheader("Company assumptions")
    if company["role"] == "member":
        st.json(current)
    else:
        with st.form(f"company_assumptions_{company['id']}"):
            cpl = st.number_input("Cost per lead", value=current.get("cpl"), min_value=0.0)
            rate = st.number_input(
                "Conversion rate (0 to 1)",
                value=current.get("conversion_rate"),
                min_value=0.0,
                max_value=1.0,
                step=0.01,
            )
            margin = st.number_input(
                "Gross margin (0 to 1)",
                value=current.get("gross_margin"),
                min_value=0.0,
                max_value=1.0,
                step=0.01,
            )
            if st.form_submit_button("Save assumptions", type="primary"):
                private(
                    "PUT",
                    path(company, "/assumptions"),
                    json={"cpl": cpl, "conversion_rate": rate, "gross_margin": margin},
                )
                st.success("Company assumptions saved.")
    st.subheader("Company datasets")
    if context["datasets"]:
        st.dataframe(context["datasets"], hide_index=True)
    else:
        st.page_link("views/integrations.py", label="Connect your data")


def analyst(company: dict) -> None:
    with st.form(f"company_ask_{company['id']}", clear_on_submit=True):
        question = st.text_area(
            "Ask about this workspace",
            max_chars=800,
            placeholder="Which channel has the lowest observed CAC?",
        )
        gemini = st.checkbox("Use Gemini to rank evidence")
        if gemini:
            st.caption(
                "Gemini receives your question and evidence labels. "
                "Keep personal data out of your question."
            )
        submit = st.form_submit_button("Ask analyst", type="primary")
    if submit and question.strip():
        with st.spinner("Checking company calculations…"):
            private(
                "POST",
                path(company, "/analyst"),
                timeout=AI_TIMEOUT,
                json={"question": question, "use_gemini": gemini},
            )
    history = private("GET", path(company, "/analyst"))
    if not history:
        st.info("Ask about revenue, channel costs, forecasts, acquisition budgets or retention.")
        return
    for index, ans in enumerate(history):
        with st.expander(
            f"{'Latest answer' if index == 0 else 'Prior answer'} · {ans['created_at'][:16]}",
            expanded=index == 0,
        ):
            st.text(ans["question"])
            st.text(ans["answer"])
            if ans["evidence"]:
                rows = [
                    {key: value for key, value in item.items() if key != "value"}
                    for item in ans["evidence"]
                ]
                st.dataframe(rows, hide_index=True)
            if ans["assumptions"]:
                st.subheader("Workspace assumptions")
                st.json(ans["assumptions"])
            for warning in ans["warnings"]:
                st.info(warning)
            if st.button("Delete answer", key=f"company_answer_{company['id']}_{ans['id']}"):
                private("DELETE", path(company, f"/analyst/{ans['id']}"))
                st.rerun()


def prediction_panel(company: dict, mode: str) -> None:
    if st.button("Evaluate model readiness and score", key=f"company_predict_{mode}"):
        with st.spinner("Checking labels and fitting the company model…"):
            result = private("POST", path(company, f"/prediction/{mode}"), timeout=100)
        if result["ready"]:
            st.caption(f"Model prediction · chronological holdout ROC AUC {result['roc_auc']:.3f}")
            if result["scores"]:
                st.dataframe(result["scores"], hide_index=True)
            else:
                st.info("Import compatible unlabeled rows to score new records.")
        else:
            st.info(result["warning"])


def segmentation(company: dict) -> None:
    st.caption("Uses company customer records with purchases, engagement, and company size.")
    if st.button("Segment company customers", type="primary"):
        with st.spinner("Validating company records and computing segments…"):
            result = private("POST", path(company, "/segments"), timeout=100)
        if result["ready"]:
            st.dataframe(result["segments"], hide_index=True)
            st.caption(f"{result['count']} segments · model silhouette {result['silhouette']:.3f}")
        else:
            st.info(result["warning"])


def strategy(company: dict, kind: str) -> None:
    context = private("GET", path(company, "/analytics"))
    profile = context["profile"]
    business = context["business"]
    for label, value in (
        ("Product or service", profile.get("description")),
        ("Business model", profile.get("business_model")),
        ("Target audience", business.get("target_audience")),
        ("Ideal customer", business.get("ideal_customer")),
        ("Growth target", business.get("growth_target")),
    ):
        if value:
            st.caption(label)
            st.text(value)
    if kind == "market_research":
        st.info("Live market research is available from the standalone benchmark workspace.")
    else:
        st.subheader("Company strategy inputs")
        st.caption(
            "Use observed channel performance and planning assumptions to evaluate campaign ideas."
        )
        if context["channels"]:
            st.dataframe(
                [
                    {k: row[k] for k in ("channel", "leads", "cac", "conversion_rate")}
                    for row in context["channels"]
                ],
                hide_index=True,
            )
        else:
            st.info(
                "Import leads and spend by acquisition channel to evaluate channel performance."
            )
    if kind != "market_research":
        plan_kind = "marketing" if kind == "marketing" else "gtm"
        if company["role"] in {"owner", "admin"}:
            with st.form(f"company_strategy_{company['id']}_{kind}"):
                competitors = st.text_input("Competitor context (optional)", max_chars=800)
                use_gemini = st.checkbox("Use Gemini for qualitative suggestions")
                if use_gemini:
                    st.caption(
                        "Gemini receives company description, industry, "
                        "audience and competitor input."
                    )
                if st.form_submit_button("Create private strategy", type="primary"):
                    with st.spinner("Preparing company strategy…"):
                        private(
                            "POST",
                            path(company, "/strategies"),
                            timeout=AI_TIMEOUT,
                            json={
                                "kind": plan_kind,
                                "competitors": competitors,
                                "use_gemini": use_gemini,
                            },
                        )
        for item in private("GET", path(company, "/strategies"), params={"kind": plan_kind}):
            with st.expander(f"Saved strategy · {item['created_at'][:16]}"):
                for phase in item["phases"]:
                    st.caption(f"{phase['phase']} · {phase['provenance']}")
                    st.text(phase["recommendation"])
                if item["evidence"]:
                    st.dataframe(item["evidence"], hide_index=True)
                for warning in item["warnings"]:
                    st.info(warning)
    st.page_link("views/analyst.py", label="Ask about company evidence")
    st.page_link("views/settings.py", label="Update company details")


def company_page(url: str, company: dict) -> bool:
    if url in {"settings", "integrations"}:
        return False
    if url in {"demo_dashboard", "demo_lead_scoring"}:
        st.info("This page uses the public synthetic benchmark.")
        return False
    pages = {
        "": ("Overview", lambda: overview(company, "")),
        "revenue": ("Revenue Analytics", lambda: overview(company, "revenue")),
        "leads": ("Lead Intelligence", lambda: overview(company, "leads")),
        "churn": ("Retention & Churn", lambda: overview(company, "churn")),
        "action_centre": ("Action Centre", lambda: overview(company, "actions")),
        "goal_planner": ("Growth Planner", lambda: planning(company)),
        "budget": ("Budget Optimizer", lambda: planning(company)),
        "analyst": ("AI Analyst", lambda: analyst(company)),
        "data": ("Datasets & Assumptions", lambda: assumptions(company)),
        "segmentation": ("Customer Intelligence", lambda: segmentation(company)),
        "marketing": ("Marketing Strategy", lambda: strategy(company, url)),
        "gtm_strategy": ("GTM Strategy", lambda: strategy(company, url)),
        "market_research": ("Market Research", lambda: strategy(company, url)),
    }
    if url not in pages:
        return False
    title, render = pages[url]
    page_header(title, "", "Company workspace")
    st.text(f"{company['name']} · {company['currency']}")
    try:
        render()
    except APIError as exc:
        show_error(exc)
    return True
