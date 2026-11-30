"""AI Marketing Strategy & Optimization."""

import pandas as pd
import plotly.express as px
import streamlit as st

from revpilot.ui.common import (
    AI_TIMEOUT,
    APIError,
    badge,
    cached_get,
    data_banner,
    dataset_picker,
    get,
    header,
    legend,
    money,
    post,
    request,
    show_error,
)

header(
    "AI Marketing Strategy",
    "🚀",
    "A marketing plan built on your channel data: optimized budget split, channel strategy, messaging, "
    "content, campaigns, conversion and retention ideas, competitor opportunities and a 30/60/90-day plan.",
)
ds = dataset_picker(None, key="mkt_ds", allow=("olist", "demo", "xeducation"))
data_banner(ds)
cur = ds["currency"]

try:
    status = get("/api/v1/ai/status")
except APIError as exc:
    show_error(exc)
    st.stop()

st.markdown(
    f"<span class='rp-pill rp-data'>📊 From your data</span> numbers and facts are computed by RevPilot · "
    f"<span class='rp-pill rp-ai'>🤖 AI suggestion</span> ideas are written by "
    f"{'`' + status['model'] + '`' if status['configured'] else 'Gemini'} and cite the facts they rely on · "
    "budgets come from the optimizer, never from the AI.",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("Saved plans")
    try:
        saved = get("/api/v1/marketing/plans", limit=20)
    except APIError:
        saved = []
    for item in saved:
        if st.button(f"{item['title'][:40]} · {item['created_at'][:10]}", key=f"plan{item['id']}"):
            st.session_state["mkt_plan"] = get(f"/api/v1/marketing/plans/{item['id']}")
    if not saved:
        st.caption("No plans yet.")

with st.expander("📊 Channel performance this plan will use", expanded=False):
    econ = cached_get("/api/v1/marketing/performance", (("dataset", ds["key"]),))
    perf = pd.DataFrame(econ["channels"])[
        ["channel", "leads", "conversion_rate", "cac", "ltv_to_cac", "breakeven_cpl"]
    ]
    st.dataframe(
        perf,
        hide_index=True,
        width="stretch",
        column_config={
            "conversion_rate": st.column_config.NumberColumn("🟢 Conv. rate", format="percent"),
            "cac": st.column_config.NumberColumn("🟠 CAC", format="%,.0f"),
            "ltv_to_cac": st.column_config.NumberColumn("🟠 LTV:CAC", format="%.2fx"),
            "breakeven_cpl": st.column_config.NumberColumn(
                "🟠 Break-even cost/lead", format="%,.0f"
            ),
        },
    )
    for note in econ["notes"]:
        st.caption(f"ℹ️ {note}")

if not status["configured"]:
    st.warning(
        "AI writing is off: set `GEMINI_API_KEY` in `.env` and restart the API (free key at "
        "https://aistudio.google.com/apikey). You can still preview the facts and the optimized budget below."
    )

# A goal handed over from the Growth Goal Planner, if it was for this dataset.
goal_handoff = st.session_state.get("mkt_goal")
if goal_handoff and goal_handoff["dataset"] != ds["key"]:
    goal_handoff = None
if goal_handoff:
    gl = goal_handoff["goal"]
    with st.container(border=True):
        left, right = st.columns([5, 1])
        left.markdown(
            f"🏁 **Growth goal from the planner:** {gl['target_customers']:,} customers in "
            f"{gl['horizon_weeks']} weeks with {money(gl['total_budget'], currency=gl['currency'])}. "
            f"{goal_handoff['headline']}  \nThe plan will be built around this goal and its weekly "
            f"targets. Monthly budget below: {money(goal_handoff['monthly_budget'], currency=cur)} "
            f"({badge('projection')} the goal budget spread over the lead-generation weeks"
            + (", converted to " + cur + ")" if gl["currency"] != cur else ")")
            + "."
        )
        if right.button("Remove goal"):
            st.session_state.pop("mkt_goal", None)
            st.rerun()

with st.form("mkt_form"):
    product = st.text_area(
        "Product or business",
        placeholder="e.g. A marketplace that lets small Brazilian retailers sell on major e-commerce sites without "
        "building their own store.",
    )
    a, b = st.columns(2)
    audience = a.text_input("Target audience", placeholder="e.g. Small retailers with 1-20 staff")
    budget = b.number_input(
        f"Monthly marketing budget ({cur})",
        min_value=100.0,
        value=float(goal_handoff["monthly_budget"]) if goal_handoff else 30_000.0,
        step=1_000.0,
    )
    competitors = st.text_input(
        "Competitors (comma-separated, optional)",
        placeholder="e.g. Mercado Livre, Amazon Seller, Shopee",
    )
    goals = st.text_input(
        "Goals (optional)", placeholder="e.g. More active sellers, lower acquisition cost"
    )
    c1, c2, c3 = st.columns([1, 1, 2])
    preview = c1.form_submit_button("Preview facts & budget")
    generate = c2.form_submit_button(
        "Generate plan", type="primary", disabled=not status["configured"]
    )
    refresh = c3.checkbox("Ignore cached plan")

payload = {
    "dataset": ds["key"],
    "product_description": product,
    "target_audience": audience,
    "monthly_budget": budget,
    "competitors": [x.strip() for x in competitors.split(",") if x.strip()],
    "goals": goals,
    "growth_goal": goal_handoff["goal"] if goal_handoff else None,
}
if (preview or generate) and (len(product.strip()) < 20 or len(audience.strip()) < 3):
    st.error("Describe the product (20+ characters) and the target audience first.")
    st.stop()
if preview:
    try:
        st.session_state["mkt_preview"] = post("/api/v1/marketing/evidence", json=payload)
        st.session_state.pop("mkt_plan", None)
    except APIError as exc:
        show_error(exc)
if generate:
    with st.spinner("Computing the facts, optimizing the budget and writing the plan (30-90 s)..."):
        try:
            st.session_state["mkt_plan"] = post(
                "/api/v1/marketing/plans",
                json=payload,
                timeout=AI_TIMEOUT,
                params={"refresh": refresh},
            )
        except APIError as exc:
            show_error(exc)


def allocation_section(alloc: dict) -> None:
    st.subheader(
        f"💰 Optimized budget: {money(alloc['monthly_budget'], currency=cur)}/month · {badge('projection')}"
    )
    rows = pd.DataFrame(
        [
            {
                "channel": c["channel"],
                "budget": c["budget"],
                "leads": c["projection"]["leads"],
                "conversions": c["projection"]["conversions"],
                "range": f"{c['projection']['conversions_low']:.1f}–{c['projection']['conversions_high']:.1f}",
                "cac": c["projection"]["cac"],
            }
            for c in alloc["channels"]
            if c["budget"] > 0
        ]
    )
    left, right = st.columns([2, 3])
    fig = px.pie(rows, names="channel", values="budget", hole=0.55)
    fig.update_traces(textinfo="label+percent")
    fig.update_layout(showlegend=False, margin={"t": 10, "b": 10})
    left.plotly_chart(fig, width="stretch")
    right.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={
            "budget": st.column_config.NumberColumn(f"Budget ({cur})", format="%,.0f"),
            "leads": st.column_config.NumberColumn("Proj. leads", format="%,.0f"),
            "conversions": st.column_config.NumberColumn("Proj. conversions", format="%.1f"),
            "range": "90% range",
            "cac": st.column_config.NumberColumn("Proj. CAC", format="%,.0f"),
        },
    )
    o, cm = alloc["optimized"], alloc["current_mix"]
    if alloc["uplift_vs_current_mix"] is not None:
        right.caption(
            f"vs the same budget in your historical mix: {o['conversions']:.1f} vs {cm['conversions']:.1f} "
            f"conversions, {alloc['uplift_vs_current_mix']:+.0%} customer value."
        )
    for w in alloc["warnings"]:
        st.warning(w)


def facts_section(facts: list[dict]) -> None:
    with st.expander(f"📊 The {len(facts)} facts given to the AI (computed by RevPilot)"):
        for f in facts:
            st.markdown(f"`{f['id']}` {badge(f['kind'])} {f['text']}")


def cite(evidence: list[str]) -> str:
    if evidence:
        return f"<span class='rp-pill rp-data'>📊 From your data: {', '.join(evidence)}</span>"
    return "<span class='rp-pill rp-ai'>🤖 AI suggestion</span>"


def recs(items: list[dict]) -> None:
    for r in items:
        st.markdown(
            f"**{r['action']}** · {r['effort']} effort {cite(r['evidence'])}",
            unsafe_allow_html=True,
        )
        st.caption(r["rationale"])


if "mkt_preview" in st.session_state and "mkt_plan" not in st.session_state:
    pv = st.session_state["mkt_preview"]
    st.divider()
    allocation_section(pv["allocation"])
    facts_section(pv["facts"])

report = st.session_state.get("mkt_plan")
if report:
    out, plan = report["output"], report["output"]["plan"]
    checks = out["checks"]
    st.divider()
    meta = [
        f"Model `{report['model']}`",
        f"{checks['supported_items']} items backed by data",
        f"{checks['ai_only_items']} AI-only suggestions",
    ]
    if report.get("cached"):
        meta.append("served from cache")
    if report.get("grounded"):
        meta.append(f"🌐 {len(report['sources'])} web sources for competitors")
    st.caption(" · ".join(meta))
    for w in report.get("warnings", []):
        st.warning(w)
    legend()

    st.subheader("Executive summary")
    st.write(plan["executive_summary"])
    for f in plan["key_findings"]:
        st.markdown(f"- {f['finding']} {cite(f['evidence'])}", unsafe_allow_html=True)

    if out.get("goal"):
        gs = out["goal"]
        scen = {s["scenario"]: s for s in gs["scenarios"]}
        with st.container(border=True):
            st.markdown(f"🏁 **Growth goal** · {badge('projection')} · {gs['verdict']['headline']}")
            gc = st.columns(4)
            gcur = gs["currency"]
            gc[0].metric("Leads needed", f"{gs['goal_math']['required_leads']:,.0f}")
            gc[1].metric("Customers (realistic)", f"{scen['realistic']['customers']:,.0f}")
            gc[2].metric(
                "Budget needed (realistic)",
                money(scen["realistic"]["budget_needed"], currency=gcur),
            )
            gc[3].metric(
                "Max cost per lead", money(gs["goal_math"]["max_affordable_cpl"], currency=gcur)
            )

    allocation_section(out["allocation"])

    tabs = st.tabs(
        [
            "📡 Channels",
            "💬 Positioning",
            "✍️ Content",
            "🎯 Campaigns",
            "📈 Acquisition · Conversion · Retention",
            "🥊 Competitors",
            "🗓️ 30/60/90 plan",
        ]
    )
    with tabs[0]:
        role_icon = {"scale": "⬆️", "maintain": "➡️", "fix": "🔧", "reduce": "⬇️", "test": "🧪"}
        for c in plan["channel_strategies"]:
            with st.container(border=True):
                st.markdown(
                    f"{role_icon[c['role']]} **{c['channel']}** · {c['role'].upper()} {cite(c['evidence'])}",
                    unsafe_allow_html=True,
                )
                st.write(c["rationale"])
                st.markdown(
                    "Tactics: " + "; ".join(c["tactics"]) + "  \nKPIs: " + "; ".join(c["kpis"])
                )
    with tabs[1]:
        p = plan["positioning"]
        st.success(p["positioning_statement"])
        st.markdown(f"**Core message:** {p['core_message']}")
        st.markdown("**Proof points:** " + " · ".join(p["proof_points"]))
        for m in p["audience_messages"]:
            st.markdown(
                f"- **{m['segment']}**: {m['message']} _(via {', '.join(m['best_channels'])})_"
            )
    with tabs[2]:
        cols = st.columns(3)
        for i, idea in enumerate(plan["content_ideas"]):
            with cols[i % 3].container(border=True):
                st.markdown(f"**{idea['title']}**")
                st.caption(f"{idea['format']} · {idea['funnel_stage']} · {idea['channel']}")
                st.markdown(f"{idea['rationale']} {cite(idea['evidence'])}", unsafe_allow_html=True)
    with tabs[3]:
        for camp in plan["campaigns"]:
            with st.expander(f"{camp['name']} · {camp['channel']} · {camp['duration_days']} days"):
                st.markdown(
                    f"**Objective:** {camp['objective']}  \n**Audience:** {camp['audience']}"
                )
                st.markdown("\n".join(f"- {t}" for t in camp["tactics"]))
                st.markdown("**Measure:** " + "; ".join(camp["success_metrics"]))
                st.markdown(cite(camp["evidence"]), unsafe_allow_html=True)
    with tabs[4]:
        a, b, c = st.columns(3)
        with a:
            st.markdown("#### Acquisition")
            recs(plan["acquisition_strategies"])
        with b:
            st.markdown("#### Conversion")
            recs(plan["conversion_improvements"])
        with c:
            st.markdown("#### Retention")
            recs(plan["retention_improvements"])
    with tabs[5]:
        if not plan["competitor_insights"]:
            st.info("No competitor insights.")
        for ci in plan["competitor_insights"]:
            st.markdown(
                f"**{ci['competitor']}**: {ci['observation']}  \n➡️ _Opportunity:_ {ci['opportunity']}"
            )
        if report.get("sources"):
            st.caption(
                "Sources: "
                + " · ".join(f"[{s['title']}]({s['url']})" for s in report["sources"][:10])
            )
        elif not report.get("grounded"):
            st.caption(
                "🤖 Not web-grounded: based on the model's general knowledge. Verify before acting."
            )
    with tabs[6]:
        for phase in plan["execution_plan"]:
            st.markdown(f"#### {phase['phase']}: {phase['goal']}")
            st.dataframe(pd.DataFrame(phase["tasks"]), hide_index=True, width="stretch")
            st.caption("Milestone KPIs: " + "; ".join(phase["milestone_kpis"]))

    st.markdown("#### Risks")
    st.markdown("\n".join(f"- {r}" for r in plan["risks"]))
    facts_section(out["facts"])

    d1, d2, _ = st.columns([1, 1, 4])
    for col, fmt, mime in ((d1, "md", "text/markdown"), (d2, "pdf", "application/pdf")):
        try:
            file = request(
                "GET", f"/api/v1/marketing/plans/{report['id']}/export", params={"format": fmt}
            ).content
            col.download_button(
                f"⬇️ {fmt.upper()}", file, f"marketing-plan-{report['id']}.{fmt}", mime
            )
        except APIError as exc:
            col.caption(f"Export failed: {exc}")
