"""Module 5: AI GTM strategy generator (demo data)."""

import pandas as pd
import plotly.express as px
import streamlit as st

from revpilot.ui.common import (
    AI_TIMEOUT,
    APIError,
    get,
    money,
    post,
    request,
    setup_page,
    show_error,
)

setup_page(
    "AI GTM Strategy Generator",
    "🚀",
    "Persona, competitor positioning, pricing, channels, marketing plan, outreach templates "
    "and a 30-day roadmap, using your own channel performance data.",
)
st.info(
    "For a data-grounded marketing plan with an optimized budget split, open "
    "**Decide → AI Marketing Strategy**.",
    icon="ℹ️",
)

try:
    status = get("/api/v1/ai/status")
    research = get("/api/v1/ai/reports", kind="market_research", limit=20)
except APIError as exc:
    show_error(exc)
    st.stop()

if not status["configured"]:
    st.warning(
        "AI features are off because no Gemini API key is set. Add `GEMINI_API_KEY` to "
        "`.env` and restart the API (free key: https://aistudio.google.com/apikey)."
    )

# Optionally prefill from a market research report.
prefill = {"description": "", "competitors": ""}
if research:
    options = {"(none)": None} | {
        f"{r['title']} · {r['created_at'][:10]}": r["id"] for r in research
    }
    choice = st.selectbox("Start from a market research report (optional)", list(options))
    if options[choice]:
        report = get(f"/api/v1/ai/reports/{options[choice]}")
        prefill["description"] = report["output"]["product_summary"]
        prefill["competitors"] = ", ".join(c["name"] for c in report["output"]["competitors"])

with st.form("strategy_form"):
    description = st.text_area(
        "Product description",
        value=prefill["description"],
        placeholder="An AI meeting assistant that records calls, writes summaries and pushes action "
        "items to Jira and Asana.",
    )
    audience = st.text_input(
        "Target audience", placeholder="Remote-first B2B startups, 20-200 employees"
    )
    a, b, c = st.columns(3)
    price = a.number_input("Price (USD)", min_value=0.0, value=15.0, step=1.0)
    unit = b.text_input("Pricing unit", "per user / month")
    budget = c.number_input(
        "Monthly marketing budget (USD)", min_value=100.0, value=10_000.0, step=500.0
    )
    competitors = st.text_input("Competitors (comma-separated)", value=prefill["competitors"])
    goals = st.text_input("Goals (optional)", placeholder="50 paying teams in 90 days")
    d, e = st.columns(2)
    benchmarks = d.checkbox(
        "Use our channel CAC/LTV history",
        value=True,
        help="Sends per-channel benchmarks from the GTM dashboard to the model",
    )
    refresh = e.checkbox("Ignore cached result")
    submitted = st.form_submit_button(
        "Generate strategy", type="primary", disabled=not status["configured"]
    )

if submitted:
    payload = {
        "product_description": description,
        "target_audience": audience,
        "price": price,
        "pricing_unit": unit,
        "monthly_marketing_budget_usd": budget,
        "competitors": [x.strip() for x in competitors.split(",") if x.strip()],
        "goals": goals,
        "use_internal_benchmarks": benchmarks,
    }
    with st.spinner("Building your go-to-market plan (30-90 seconds)..."):
        try:
            st.session_state["strategy"] = post(
                "/api/v1/ai/strategy", timeout=AI_TIMEOUT, json=payload, params={"refresh": refresh}
            )
        except APIError as exc:
            show_error(exc)

with st.sidebar:
    st.subheader("Saved strategies")
    try:
        history = get("/api/v1/ai/reports", kind="gtm_strategy", limit=20)
    except APIError:
        history = []
    if not history:
        st.caption("No strategies yet.")
    for item in history:
        if st.button(f"{item['title'][:40]} · {item['created_at'][:10]}", key=f"s{item['id']}"):
            st.session_state["strategy"] = get(f"/api/v1/ai/reports/{item['id']}")

report = st.session_state.get("strategy")
if not report:
    st.stop()

s = report["output"]
st.divider()
meta = [f"Model: `{report['model']}`"]
if report.get("cached"):
    meta.append("served from cache")
if report.get("input_tokens"):
    meta.append(f"{report['input_tokens']:,} in / {report['output_tokens']:,} out tokens")
st.caption(" · ".join(meta))
for warning in report.get("warnings", []):
    st.warning(warning)

st.subheader("Executive summary")
st.write(s["executive_summary"])

dl = st.columns([1, 1, 4])
for col, fmt, mime, label in (
    (dl[0], "md", "text/markdown", "⬇️ Markdown"),
    (dl[1], "pdf", "application/pdf", "⬇️ PDF"),
):
    try:
        content = request(
            "GET", f"/api/v1/ai/reports/{report['id']}/export", params={"format": fmt}
        ).content
        col.download_button(label, content, f"gtm-strategy-{report['id']}.{fmt}", mime)
    except APIError as exc:
        col.caption(f"Export failed: {exc}")

tabs = st.tabs(
    [
        "1 · Persona",
        "2 · Positioning",
        "3 · Pricing",
        "4 · Channels",
        "5 · Marketing",
        "6 · Outreach",
        "7 · 30-day roadmap",
        "Metrics & risks",
    ]
)

with tabs[0]:
    p = s["persona"]
    st.markdown(f"### {p['name']}\n**{p['job_title']}** · {p['company_profile']}")
    cols = st.columns(2)
    cols[0].markdown("**Goals**\n" + "\n".join(f"- {g}" for g in p["goals"]))
    cols[0].markdown("**Pain points**\n" + "\n".join(f"- {x}" for x in p["pain_points"]))
    cols[1].markdown("**Objections**\n" + "\n".join(f"- {x}" for x in p["objections"]))
    cols[1].markdown("**Where to find them**\n" + "\n".join(f"- {x}" for x in p["watering_holes"]))

with tabs[1]:
    for c in s["competitor_positioning"]:
        with st.container(border=True):
            st.markdown(f"**vs {c['competitor']}**")
            st.markdown(f"*They say:* {c['their_positioning']}")
            st.markdown(f"*We say:* {c['our_differentiation']}")
            st.markdown(f"*How to win:* {c['win_strategy']}")

with tabs[2]:
    pr = s["pricing"]
    st.markdown(f"**Recommended model:** {pr['recommended_model']}")
    cols = st.columns(len(pr["tiers"]) or 1)
    for col, tier in zip(cols, pr["tiers"], strict=False):
        with col.container(border=True):
            st.markdown(f"#### {tier['name']}\n**{tier['price']}**\n\n_{tier['target']}_")
            st.markdown("\n".join(f"- {i}" for i in tier["includes"]))
    st.write(pr["rationale"])
    st.info(pr["trial_and_discounts"])

with tabs[3]:
    ch = pd.DataFrame(s["channels"])
    left, right = st.columns([2, 3])
    fig = px.pie(
        ch, names="channel", values="monthly_budget_usd", hole=0.45, title="Monthly budget split"
    )
    left.plotly_chart(fig, width="stretch")
    with right:
        for c in s["channels"]:
            cac = (
                f" · expected CAC {money(c['expected_cac_usd'])}"
                if c.get("expected_cac_usd")
                else ""
            )
            st.markdown(f"**{c['channel']}**: {money(c['monthly_budget_usd'])}/month{cac}")
            st.caption(f"{c['rationale']}  KPIs: {', '.join(c['kpis'])}")

with tabs[4]:
    mk = s["marketing"]
    st.success(mk["positioning_statement"])
    st.markdown(f"**Core message:** {mk['core_message']}")
    st.markdown("**Content pillars:** " + " · ".join(mk["content_pillars"]))
    for camp in mk["campaigns"]:
        with st.expander(f"Campaign: {camp['name']}"):
            st.write(camp["objective"])
            st.markdown("\n".join(f"- {t}" for t in camp["tactics"]))

with tabs[5]:
    for t in s["outreach_templates"]:
        st.markdown(f"**{t['channel']}: {t['name']}**")
        text = (f"Subject: {t['subject']}\n\n" if t["subject"] else "") + t["body"]
        st.code(text, language=None, wrap_lines=True)

with tabs[6]:
    for week in s["roadmap"]:
        st.markdown(f"#### Week {week['week']}: {week['theme']}")
        st.dataframe(
            pd.DataFrame(week["tasks"]),
            hide_index=True,
            width="stretch",
            column_config={
                "days": "When",
                "task": "Task",
                "owner": "Owner",
                "deliverable": "Deliverable",
            },
        )

with tabs[7]:
    cols = st.columns(2)
    cols[0].markdown("**Success metrics**\n" + "\n".join(f"- {m}" for m in s["success_metrics"]))
    cols[1].markdown(
        "**Risks and mitigations**\n" + "\n".join(f"- {r}" for r in s["risks_and_mitigations"])
    )
