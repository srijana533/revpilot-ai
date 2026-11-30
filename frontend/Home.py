"""RevPilot AI frontend entry point: navigation and shared styling.

Run locally with:
    streamlit run frontend/Home.py
"""

import streamlit as st

from revpilot.ui.common import apply_style

st.set_page_config(page_title="RevPilot AI", page_icon="🧭", layout="wide")
apply_style()

pages = {
    "Overview": [
        st.Page("views/home.py", title="Home", icon="🧭", default=True),
    ],
    "Decide": [
        st.Page("views/goal_planner.py", title="Growth Goal Planner", icon="🏁"),
        st.Page("views/action_centre.py", title="Action Centre", icon="⚡"),
        st.Page("views/budget.py", title="Budget Optimizer & What-if", icon="🎯"),
        st.Page("views/marketing.py", title="AI Marketing Strategy", icon="🚀"),
        st.Page("views/analyst.py", title="AI Analyst", icon="💬"),
    ],
    "Analyse": [
        st.Page("views/revenue.py", title="Revenue & Channels", icon="📊"),
        st.Page("views/leads.py", title="Lead Scoring", icon="📇"),
        st.Page("views/churn.py", title="Churn & Retention", icon="🛟"),
        st.Page("views/segmentation.py", title="Customer Segmentation", icon="👥"),
    ],
    "AI research": [
        st.Page("views/market_research.py", title="Market Research", icon="🔎"),
        st.Page("views/gtm_strategy.py", title="GTM Strategy Generator", icon="🗺️"),
    ],
    "Data": [
        st.Page("views/data.py", title="Datasets & Assumptions", icon="🗄️"),
    ],
    "Synthetic demo": [
        st.Page("views/demo_dashboard.py", title="Demo GTM Dashboard", icon="🧪"),
        st.Page("views/demo_lead_scoring.py", title="Demo Lead Scoring", icon="🧪"),
    ],
}

st.navigation(pages).run()
