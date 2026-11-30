"""Home: the state of the business and the top decisions, on one screen."""

import streamlit as st

from revpilot.ui.common import (
    PUBLIC_API_URL,
    APIError,
    cached_get,
    legend,
    metric,
    money,
    pct,
    ratio,
    section,
    show_error,
)
from revpilot.ui.theme import feature_card

try:
    loaded = {d["key"]: d for d in cached_get("/api/v1/datasets")}
except APIError as exc:
    show_error(exc)
    st.stop()


def _rows(key: str, table: str) -> int:
    return int((loaded.get(key, {}).get("rows") or {}).get(table, 0))


real = [d for d in loaded.values() if d["kind"] == "real"]
leads = _rows("olist", "gtm_leads") + _rows("xeducation", "xed_leads")
stats = [
    (f"{len(real)}", "real Kaggle datasets"),
    (f"{leads:,}", "leads analysed"),
    (f"{_rows('olist', 'olist_sales'):,}", "marketplace sales"),
    (f"{_rows('telco', 'telco_customers'):,}", "subscribers scored"),
]
st.markdown(
    "<div class='rp-hero'><span class='rp-hero-tag'>GTM & revenue intelligence · real data · "
    "every number labelled</span>"
    "<h1>Plan, acquire and retain customers from your own data.</h1>"
    "<p>Check a growth goal, split the budget, call the right leads, save at-risk customers and "
    "turn it into a plan. RevPilot computes the numbers; AI writes the words around them.</p>"
    "<div class='rp-hero-stats'>"
    + "".join(f"<div><b>{v}</b><span>{label}</span></div>" for v, label in stats if v != "0")
    + "</div></div>",
    unsafe_allow_html=True,
)
if not loaded:
    st.info(
        "No data loaded yet. Run `revpilot-bootstrap` (demo data) or `revpilot-ingest` (real Kaggle data)."
    )
    st.stop()

# --- Spotlight: the growth goal question ------------------------------------------------
with st.container():
    left, right = st.columns([5, 1.3], vertical_alignment="center")
    left.markdown(
        "<div class='rp-spotlight'><span class='rp-eyebrow'>Start here · Growth Goal Planner</span>"
        "<h3>🏁 Can my budget hit my customer target?</h3>"
        "<p><q>I have ₹5 lakh and want 500 new customers in 3 months.</q> Get a feasibility verdict, "
        "the leads you need, a channel split, weekly targets, three scenarios and a 30/60/90-day "
        "roadmap in under a second, in any currency.</p></div>",
        unsafe_allow_html=True,
    )
    with right:
        st.page_link("views/goal_planner.py", label="Plan a goal", icon="🏁")
        st.page_link("views/analyst.py", label="Ask the AI Analyst", icon="💬")

section("Business at a glance", "Live from the loaded datasets")
legend()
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

FEATURES = {
    "Decide": [
        ("views/action_centre.py", "⚡", "Action Centre", "Who to call, who to save, and how."),
        (
            "views/budget.py",
            "🎯",
            "Budget Optimizer",
            "Best channel split for a monthly budget, with projections and what-if scenarios.",
        ),
        (
            "views/marketing.py",
            "🚀",
            "AI Marketing Strategy",
            "Data-grounded positioning, campaigns and a 30/60/90-day plan.",
        ),
        (
            "views/analyst.py",
            "💬",
            "AI Analyst",
            "Ask in plain English; answers come from real calculations.",
        ),
    ],
    "Analyse & research": [
        (
            "views/revenue.py",
            "📊",
            "Revenue & Channels",
            "Trend, forecast, unit economics and channel performance.",
        ),
        ("views/leads.py", "📇", "Lead Scoring", "Explainable scores for every open lead."),
        ("views/churn.py", "🛟", "Churn & Retention", "Risk, revenue at risk and the best save."),
        (
            "views/market_research.py",
            "🔎",
            "Market Research",
            "Competitors, pricing and positioning gaps for any market.",
        ),
    ],
}
for title, items in FEATURES.items():
    section(title)
    cols = st.columns(len(items))
    for col, (page, icon, name, text) in zip(cols, items, strict=True):
        with col:
            feature_card(icon, name, text)
            st.page_link(page, label=f"Open {name}", icon="➡️")

st.caption(f"Every feature is also a REST endpoint: [API docs]({PUBLIC_API_URL}/docs)")
