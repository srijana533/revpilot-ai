"""RevPilot AI frontend entry point.

Run locally with:
    streamlit run frontend/Home.py
"""

import streamlit as st

from revpilot.ui.common import PUBLIC_API_URL, APIError, cached_get, money, pct, show_error

st.set_page_config(page_title="RevPilot AI", page_icon="🧭", layout="wide")

st.title("🧭 RevPilot AI")
st.markdown(
    "#### AI-powered go-to-market and revenue intelligence for SaaS teams\n"
    "Find who to sell to, which leads to call first, what customers cost to acquire, "
    "and which channels pay back."
)

try:
    health = cached_get("/health")
    overview = cached_get("/api/v1/overview")
    ai = cached_get("/api/v1/ai/status")
except APIError as exc:
    show_error(exc)
    st.stop()

if overview["leads"] == 0:
    st.info("The database is empty. Load demo data with `revpilot-seed` (or `revpilot-bootstrap`).")
    st.stop()

cols = st.columns(5)
cols[0].metric("Companies", f"{overview['companies']:,}")
cols[1].metric("Leads", f"{overview['leads']:,}")
cols[2].metric("Lead conversion", pct(overview["converted_leads"] / overview["leads"]))
cols[3].metric("Active customers", f"{overview['active_subscriptions']:,}")
cols[4].metric("Marketing spend", money(overview["total_marketing_spend_usd"]))
st.caption(
    f"Demo dataset: a simulated B2B SaaS funnel from {overview['first_lead_on']} to "
    f"{overview['last_lead_on']}. API v{health['version']} · AI: "
    + (f"`{ai['model']}`" if ai["configured"] else "not configured (set GEMINI_API_KEY)")
)

st.divider()
modules = [
    (
        "pages/1_Market_Research.py",
        "🔎",
        "AI Market Research",
        "Enter a product and get competitors, pricing, positioning, target industries and segments, "
        "researched live with cited sources.",
    ),
    (
        "pages/2_Customer_Segmentation.py",
        "👥",
        "Customer Segmentation",
        "Upload a customer list and get named segments (high-value, at-risk, likely to convert...) "
        "with a recommended action for each.",
    ),
    (
        "pages/3_Lead_Scoring.py",
        "🎯",
        "Lead Scoring",
        "A trained model scores every lead 0-100 and explains each score so sales knows who to call first.",
    ),
    (
        "pages/4_GTM_Dashboard.py",
        "📊",
        "GTM Dashboard",
        "CAC, LTV, LTV:CAC, conversion, churn, revenue growth and ROI, overall and per channel.",
    ),
    (
        "pages/5_GTM_Strategy.py",
        "🚀",
        "GTM Strategy Generator",
        "Persona, positioning, pricing, channel budget, outreach templates and a 30-day roadmap, "
        "informed by your own channel data.",
    ),
]
grid = st.columns(3)
for i, (page, icon, name, text) in enumerate(modules):
    with grid[i % 3].container(border=True, height=190):
        st.markdown(f"### {icon} {name}")
        st.caption(text)
        st.page_link(page, label=f"Open {name}", icon="➡️")

with grid[2].container(border=True, height=190):
    st.markdown("### 🔌 API")
    st.caption("Every feature is a documented REST endpoint, ready to plug into a CRM.")
    st.link_button("OpenAPI docs", f"{PUBLIC_API_URL}/docs")
