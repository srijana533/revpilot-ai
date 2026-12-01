"""Navigation for public benchmarks and company workspaces."""

from pathlib import Path

import streamlit as st

from revpilot.ui import theme, workspaces
from revpilot.ui.common import apply_style

ASSETS = Path(__file__).parent / "assets"
st.set_page_config(
    page_title="RevPilot AI",
    page_icon=str(ASSETS / "icon.svg"),
    layout="wide",
    initial_sidebar_state="auto",
)
apply_style()
st.logo(str(ASSETS / f"logo_{theme.mode()}.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")

pages = {
    "Workspace": [
        st.Page("views/home.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("views/goal_planner.py", title="Growth Planner", icon=":material/track_changes:"),
        st.Page("views/action_centre.py", title="Action Centre", icon=":material/bolt:"),
        st.Page("views/budget.py", title="Budget Optimizer", icon=":material/tune:"),
    ],
    "Revenue Intelligence": [
        st.Page("views/revenue.py", title="Revenue Analytics", icon=":material/show_chart:"),
        st.Page("views/segmentation.py", title="Customer Intelligence", icon=":material/groups:"),
        st.Page("views/leads.py", title="Lead Intelligence", icon=":material/person_search:"),
        st.Page("views/churn.py", title="Retention & Churn", icon=":material/monitor_heart:"),
    ],
    "AI Workspace": [
        st.Page("views/analyst.py", title="AI Analyst", icon=":material/psychology:"),
        st.Page("views/marketing.py", title="Marketing Strategy", icon=":material/campaign:"),
        st.Page("views/gtm_strategy.py", title="GTM Strategy", icon=":material/map:"),
        st.Page("views/market_research.py", title="Market Research", icon=":material/search:"),
    ],
    "Data & Settings": [
        st.Page("views/integrations.py", title="Data & Integrations", icon=":material/database:"),
        st.Page("views/data.py", title="Datasets & Assumptions", icon=":material/folder_open:"),
        st.Page("views/settings.py", title="Settings", icon=":material/settings:"),
    ],
    "Demo Workspace": [
        st.Page("views/demo_dashboard.py", title="Demo GTM Dashboard", icon=":material/science:"),
        st.Page("views/demo_lead_scoring.py", title="Demo Lead Scoring", icon=":material/science:"),
    ],
}
page = st.navigation(pages, expanded=True)
company = workspaces.sidebar()
theme.theme_switcher(
    [p.url_path for group in pages.values() for p in group], current_path=page.url_path
)
if company is None or not workspaces.company_page(page.url_path, company):
    page.run()
