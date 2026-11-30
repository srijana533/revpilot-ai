"""Home: the state of the business and the top decisions, on one screen."""

import streamlit as st

from revpilot.ui.common import (
    PUBLIC_API_URL,
    APIError,
    cached_get,
    metric,
    money,
    pct,
    ratio,
    show_error,
)

st.title("🧭 RevPilot AI")
st.markdown(
    "#### Decide how to market, acquire and retain customers, from your own data\n"
    "Real datasets: **Olist** (B2B marketplace funnel, 8k leads, 112k sales) · **X Education** (9k leads) · "
    "**IBM Telco** (7k subscribers). Every number is labelled as actual, assumption, estimate, projection, "
    "model output or AI suggestion."
)

try:
    loaded = {d["key"]: d for d in cached_get("/api/v1/datasets")}
except APIError as exc:
    show_error(exc)
    st.stop()
if not loaded:
    st.info(
        "No data loaded yet. Run `revpilot-bootstrap` (demo data) or `revpilot-ingest` (real Kaggle data)."
    )
    st.stop()

cards = st.columns(3)

with cards[0].container(border=True):
    st.markdown("##### 📊 Marketplace growth · Olist")
    if "olist" in loaded:
        ov = cached_get("/api/v1/metrics/overview", (("dataset", "olist"),))
        econ = cached_get("/api/v1/marketing/performance", (("dataset", "olist"),))
        k = ov["kpis"]
        a, b = st.columns(2)
        metric(
            a, "Seller GMV, last month", money(k["revenue_last_month"], currency="BRL"), "actual"
        )
        metric(b, "Last 3 months vs prior", pct(k["revenue_momentum_3m"]), "actual")
        a, b = st.columns(2)
        metric(a, "MQL → closed deal", pct(econ["totals"]["conversion_rate"]), "actual")
        metric(
            b,
            "LTV : CAC",
            ratio(econ["totals"]["ltv_to_cac"]),
            "estimate",
            "Uses take-rate and cost-per-lead assumptions",
        )
        best = max(
            (
                c
                for c in econ["channels"]
                if c["leads"] >= 50 and c["channel"] not in ("unknown", "other")
            ),
            key=lambda c: c["ltv_to_cac"] or 0,
            default=None,
        )
        if best:
            st.caption(
                f"Best channel: **{best['channel']}** ({ratio(best['ltv_to_cac'])} LTV:CAC)."
            )
        st.page_link("views/revenue.py", label="Revenue & Channels", icon="➡️")
    else:
        st.caption("Load with `revpilot-ingest olist`.")

with cards[1].container(border=True):
    st.markdown("##### 🛟 Retention · Telco")
    try:
        churn = cached_get("/api/v1/decisions/actions", (("module", "churn"), ("limit", 1)))[
            "sections"
        ].get("churn")
    except APIError:
        churn = None
    if churn:
        s = churn["summary"]
        a, b = st.columns(2)
        metric(a, "High-risk customers", f"{s['high_risk']:,}", "model")
        metric(b, "Revenue at risk / month", money(s["monthly_revenue_at_risk"]), "model")
        if s["by_action"]:
            top = s["by_action"][0]
            st.caption(f"Top play: **{top['action']}** for {top['customers']:,} customers.")
        st.page_link("views/churn.py", label="Churn & Retention", icon="➡️")
    else:
        st.caption("Load with `revpilot-ingest telco`.")

with cards[2].container(border=True):
    st.markdown("##### 📇 Pipeline · X Education")
    try:
        leads = cached_get("/api/v1/decisions/actions", (("module", "leads"), ("limit", 1)))[
            "sections"
        ].get("leads")
        lm = cached_get("/api/v1/scoring/leads/model")
    except APIError:
        leads = lm = None
    if leads and lm:
        s = leads["summary"]
        a, b = st.columns(2)
        metric(a, "Leads to call now", f"{s['call_now']:,}", "model")
        metric(b, "Model ROC AUC", f"{lm['metrics']['roc_auc']:.3f}", "model", "Out-of-fold")
        st.caption(
            f"Top-10% of scored leads enrol at {pct(lm['metrics']['top_decile_rate'])} "
            f"vs {pct(lm['metrics']['base_rate'])} on average."
        )
        st.page_link("views/leads.py", label="Lead Scoring", icon="➡️")
    else:
        st.caption("Load with `revpilot-ingest xeducation`.")

st.markdown("### Decide")
with st.container(border=True):
    left, right = st.columns([4, 1])
    left.markdown(
        '**🏁 Growth Goal Planner** · _"I have ₹5 lakh and want 500 new customers in 3 months. '
        'Can I, and how?"_  \nFeasibility verdict, leads needed, channel split, weekly targets, '
        "scenarios and a 30/60/90-day roadmap, in any planning currency."
    )
    with right:
        st.page_link("views/goal_planner.py", label="Plan a goal", icon="➡️")
d = st.columns(4)
for col, page, icon, title, text in (
    (d[0], "views/action_centre.py", "⚡", "Action Centre", "Who to call, who to save, and how."),
    (
        d[1],
        "views/budget.py",
        "🎯",
        "Budget Optimizer",
        "Best channel split for your budget, with projections.",
    ),
    (
        d[2],
        "views/marketing.py",
        "🚀",
        "AI Marketing Strategy",
        "Data-grounded plan with a 30/60/90-day roadmap.",
    ),
    (
        d[3],
        "views/analyst.py",
        "💬",
        "AI Analyst",
        "Ask questions; answers come from real calculations.",
    ),
):
    with col.container(border=True, height=150):
        st.markdown(f"**{icon} {title}**")
        st.caption(text)
        st.page_link(page, label="Open", icon="➡️")

st.caption(f"Every feature is also a REST endpoint: [API docs]({PUBLIC_API_URL}/docs)")
