"""RevPilot AI frontend entry point.

Run locally with:
    streamlit run frontend/Home.py

Each module gets its own page under `frontend/pages/` as it is built.
"""

import httpx
import streamlit as st

from revpilot.config import get_settings

API_BASE_URL = get_settings().api_base_url.rstrip("/")

st.set_page_config(page_title="RevPilot AI", page_icon="🧭", layout="wide")


@st.cache_data(ttl=30, show_spinner=False)
def fetch(path: str) -> dict | None:
    try:
        response = httpx.get(f"{API_BASE_URL}{path}", timeout=5)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError:
        return None


st.title("🧭 RevPilot AI")
st.caption("AI-powered go-to-market and revenue intelligence for SaaS teams.")

health = fetch("/health")
if health is None:
    st.error(f"Cannot reach the API at {API_BASE_URL}. Is the backend running?")
    st.stop()
if health["database"] != "ok":
    st.warning("The API is up but the database is unavailable.")
    st.stop()

overview = fetch("/api/v1/overview")
if not overview or overview["leads"] == 0:
    st.info("The database is empty. Load sample data with `revpilot-seed`.")
    st.stop()

st.subheader("Dataset overview")
cols = st.columns(5)
cols[0].metric("Companies", f"{overview['companies']:,}")
cols[1].metric("Leads", f"{overview['leads']:,}")
cols[2].metric("Converted", f"{overview['converted_leads']:,}")
cols[3].metric("Active subscriptions", f"{overview['active_subscriptions']:,}")
cols[4].metric("Marketing spend", f"${overview['total_marketing_spend_usd']:,.0f}")
st.caption(f"Lead history: {overview['first_lead_on']} to {overview['last_lead_on']}")

st.subheader("Modules")
modules = [
    ("AI Market Research", "Competitors, pricing and positioning, with cited sources.", "Phase 5"),
    ("Customer Segmentation", "Group customers by value, engagement and fit.", "Phase 2"),
    ("Lead Scoring", "Score every lead 0-100 and explain why.", "Phase 3"),
    ("GTM Dashboard", "CAC, LTV, conversion, churn, growth and ROI by channel.", "Phase 4"),
    (
        "GTM Strategy Generator",
        "Persona, pricing, channels, outreach and a 30-day plan.",
        "Phase 6",
    ),
]
for name, description, phase in modules:
    st.markdown(f"**{name}**: {description} _(coming in {phase})_")
