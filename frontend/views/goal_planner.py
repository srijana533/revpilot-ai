"""Growth Goal Planner: budget + customer target + deadline -> feasibility and a plan."""

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from revpilot.ui.common import (
    APIError,
    badge,
    cached_get,
    data_banner,
    dataset_picker,
    header,
    legend,
    metric,
    money,
    pct,
    post,
    show_error,
)

header(
    "Growth Goal Planner",
    "🏁",
    "Enter a budget, a customer target and a deadline. RevPilot checks the goal against real channel "
    "data and returns the leads you need, a channel split, weekly targets, scenarios and a 30/60/90-day "
    "roadmap. Calculated instantly, with no AI call.",
)
ds = dataset_picker(None, key="goal_ds", allow=("xeducation", "olist", "demo"))
data_banner(ds)
ds_cur = ds["currency"]

try:
    rates = cached_get("/api/v1/currency/rates", (("base", ds_cur),))
    econ = cached_get("/api/v1/marketing/performance", (("dataset", ds["key"]),))
except APIError as exc:
    show_error(exc)
    st.stop()
codes = [c["code"] for c in rates["currencies"]]
names = {c["code"]: c["name"] for c in rates["currencies"]}
reference = {c["code"]: c["rate"] for c in rates["currencies"]}

# --- Currency (outside the form so labels follow the choice) -----------------------
c1, c2, c3 = st.columns([1.2, 1.2, 2.6])
cur = c1.selectbox(
    "Planning currency",
    codes,
    index=codes.index(ds_cur),
    format_func=lambda c: f"{c} · {names[c]}",
    key=f"goal_cur_{ds['key']}",
    help=f"The dataset's own currency is {ds_cur}. Historical values stay in {ds_cur}; "
    "anything shown in another currency is converted with the rate on the right.",
)
fx_rate = None
if cur != ds_cur:
    fx_rate = c2.number_input(
        f"FX rate: 1 {ds_cur} = ? {cur}",
        min_value=0.000001,
        value=float(reference[cur]),
        format="%.4f",
        key=f"goal_fx_{ds['key']}_{cur}",
        help=f"Reference: {reference[cur]:,.4f} ({rates['source']}, {rates['date']}). "
        "Edit it to plan at your own rate.",
    )
    c3.caption(
        f"{badge('assumption')} Converted values are estimates at this rate, not historical figures. "
        f"Reference rates are from {rates['date']} and are not live."
    )
else:
    c3.caption(f"Planning in the dataset's currency ({ds_cur}): no conversion needed.")
to_plan = fx_rate or 1.0


def nice(amount: float) -> float:
    """Round to 2 significant figures for friendly defaults."""
    if amount <= 0:
        return 1000.0
    digits = len(str(int(amount))) - 2
    return float(round(amount, -max(digits, 0)))


default_budget = nice(500_000 * (reference.get(cur, 1.0) / reference.get("INR", 1.0)))
totals = econ["totals"]
eligible_channels = [
    c["channel"]
    for c in econ["channels"]
    if c["channel"].lower() not in {"unknown", "other", "other (small sources)"}
]

with st.form("goal_form"):
    a, b, c = st.columns(3)
    budget = a.number_input(
        f"Total marketing budget ({cur})",
        min_value=1.0,
        value=default_budget,
        step=nice(default_budget / 10),
        help="Everything you can spend between now and the deadline.",
        key=f"goal_budget_{cur}",
    )
    target = b.number_input("Target new customers", min_value=1, value=500, step=10)
    deadline = c.date_input(
        "Deadline",
        value=date.today() + timedelta(weeks=13),
        min_value=date.today() + timedelta(weeks=2),
        max_value=date.today() + timedelta(weeks=104),
        help="Between 2 weeks and 2 years from today.",
    )
    d, e, f = st.columns(3)
    conv_pct = d.number_input(
        "Current conversion rate, lead to customer (%)",
        min_value=0.1,
        max_value=99.0,
        value=None,
        step=0.5,
        placeholder=f"Blank = data ({pct(totals['conversion_rate'])} overall)",
        help="Leave blank to use each channel's historical rate from the data.",
    )
    rpc = e.number_input(
        f"Average revenue per customer ({cur})",
        min_value=1.0,
        value=None,
        step=100.0,
        placeholder="Blank = dataset estimate",
        help="Revenue you expect from one new customer. Blank = the dataset's estimated lifetime "
        "value per conversion (after take rate or margin).",
    )
    cycle = f.number_input(
        "Sales cycle (days from lead to customer)",
        min_value=0.0,
        max_value=365.0,
        value=None,
        step=1.0,
        placeholder="Blank = from data" if econ["window"] else "Blank = 0 (not in data)",
        help="Leads created within this many days of the deadline convert after it.",
    )
    with st.expander("Advanced: channel costs, limits and scenario range"):
        g, h, i = st.columns(3)
        objective = g.radio(
            "Optimise for",
            ["customers", "value"],
            format_func=lambda o: "Most customers" if o == "customers" else "Most customer value",
            horizontal=True,
        )
        spread = h.slider(
            "Scenario range (±%)",
            0,
            50,
            20,
            5,
            help="Conservative = conversion lower and cost per lead higher by this much.",
        )
        max_share = i.slider("Max share per channel", 0.2, 1.0, 0.5, 0.05)
        j, k = st.columns([1, 2])
        scale = j.slider(
            "Max × historical lead volume",
            1.0,
            5.0,
            2.0,
            0.5,
            help="How far a channel can be scaled beyond the volume it delivered before.",
        )
        exclude = k.multiselect("Exclude channels", eligible_channels)
        st.markdown(
            f"**Cost per lead by channel ({cur})**. Defaults are the dataset's "
            f"{'recorded costs' if econ['context']['spend_source'] == 'recorded' else 'cost-per-lead assumptions'}"
            + (f", converted at 1 {ds_cur} = {to_plan:,.4f} {cur}" if cur != ds_cur else "")
            + ". Type your own costs to replace them."
        )
        cpl_table = pd.DataFrame(
            [
                {
                    "channel": ch["channel"],
                    "default_cpl": round((ch["cpl"] or 0) * to_plan, 2),
                    "your_cpl": None,
                }
                for ch in econ["channels"]
                if ch["channel"] in eligible_channels
            ]
        )
        edited = st.data_editor(
            cpl_table,
            hide_index=True,
            width="stretch",
            disabled=["channel", "default_cpl"],
            column_config={
                "channel": "Channel",
                "default_cpl": st.column_config.NumberColumn("Default", format="%,.2f"),
                "your_cpl": st.column_config.NumberColumn("Your cost per lead", min_value=0.01),
            },
            key=f"goal_cpl_{ds['key']}_{cur}",
        )
    run = st.form_submit_button("Check my goal", type="primary")

overrides = {
    row["channel"]: float(row["your_cpl"])
    for _, row in edited.iterrows()
    if pd.notna(row["your_cpl"]) and row["your_cpl"] > 0 and row["channel"] not in exclude
}
payload = {
    "dataset": ds["key"],
    "budget": budget,
    "target_customers": int(target),
    "start_date": date.today().isoformat(),
    "deadline": deadline.isoformat(),
    "currency": cur,
    "fx_rate": fx_rate,
    "conversion_rate": conv_pct / 100 if conv_pct else None,
    "revenue_per_customer": rpc,
    "sales_cycle_days": cycle,
    "scenario_spread": spread / 100,
    "max_share": max_share,
    "scale_limit": scale,
    "objective": objective,
    "exclude": exclude,
    "cpl_overrides": overrides,
}
context = (ds["key"], cur)
if run or "goal_result" not in st.session_state or st.session_state.get("goal_ctx") != context:
    try:
        st.session_state["goal_result"] = post("/api/v1/planner/goal", json=payload)
        st.session_state["goal_payload"] = payload
        st.session_state["goal_ctx"] = context
    except APIError as exc:
        show_error(exc)
        st.stop()

r = st.session_state["goal_result"]
sent = st.session_state["goal_payload"]
cur = r["currency"]
g, t = r["goal_math"], r["timeline"]
sc = {s["scenario"]: s for s in r["scenarios"]}
real = sc["realistic"]


def m(value: float | None) -> str:
    return money(value, currency=cur)


# --- Verdict ---------------------------------------------------------------------------
v = r["verdict"]
box = {"feasible": st.success, "stretch": st.warning, "not_feasible": st.error}[v["status"]]
icon = {"feasible": "✅", "stretch": "⚠️", "not_feasible": "⛔"}[v["status"]]
box(f"**{v['headline']}**\n\n" + "\n".join(f"- {x}" for x in v["reasons"]), icon=icon)
fx = r["fx"]
st.caption(
    f"{badge('projection')}: everything below is a projection in {cur}, benchmarked on "
    f"{r['dataset_title']} ({'real data' if r['dataset_kind'] == 'real' else 'synthetic demo'})."
    + (f" · {badge('assumption')}: {fx['label']} ({fx['rate_source']})." if fx["converted"] else "")
)
legend()

st.markdown("#### 🎯 What the goal requires")
k = st.columns(5)
conv_kind = "input" if g["conversion_rate_source"] == "input" else "actual"
metric(
    k[0],
    "Leads needed",
    f"{g['required_leads']:,.0f}",
    "projection",
    f"Target ÷ conversion rate {pct(g['conversion_rate'])} ({badge(conv_kind)}).",
)
metric(
    k[1],
    "Leads per week",
    f"{g['required_leads_per_week']:,.0f}",
    "projection",
    f"In weeks 1-{max(t['lead_generation_weeks'], 1)}; later leads convert after the deadline.",
)
metric(
    k[2],
    "Customers per week",
    f"{g['required_customers_per_week']:,.1f}",
    "projection",
    f"Average over {t['weeks']} weeks ({g['required_customers_per_month']:,.0f} per month).",
)
metric(
    k[3],
    "Max cost per lead",
    m(g["max_affordable_cpl"]),
    "projection",
    "The most you can pay per lead and still afford the leads needed.",
    delta=f"plan: {m(g['planned_cpl'])}",
)
metric(
    k[4],
    "Max CAC",
    m(g["max_affordable_cac"]),
    "projection",
    "Budget ÷ target customers.",
    delta=f"plan: {m(g['planned_cac'])}",
)

st.markdown("#### 🔵 What the budget delivers (realistic case)")
k = st.columns(5)
metric(
    k[0],
    "Projected customers",
    f"{real['customers']:,.0f}",
    "projection",
    f"Conservative {sc['conservative']['customers']:,.0f} · optimistic "
    f"{sc['optimistic']['customers']:,.0f}.",
    delta=f"{real['attainment']:.0%} of target",
)
metric(k[1], "Projected leads", f"{real['leads']:,.0f}", "projection")
metric(
    k[2],
    "Budget for target",
    m(real["budget_needed"]),
    "projection",
    f"Conservative case: {m(sc['conservative']['budget_needed'])}.",
)
metric(
    k[3],
    "Projected revenue",
    m(real["revenue"]),
    "estimate" if g["revenue_per_customer_source"] == "estimate" else "projection",
    f"Customers × {m(g['revenue_per_customer'])} per customer "
    f"({'your input' if g['revenue_per_customer_source'] == 'input' else 'dataset estimate'}).",
)
metric(
    k[4],
    "Revenue per 1 spent",
    f"{real['roas']:.2f}" if real["roas"] is not None else "n/a",
    "projection",
    "Projected revenue ÷ budget. Below 1.00 the customers are worth less than they cost.",
)
cycle_src = {"actual": "from data", "input": "your input", "assumption": "not in data"}[
    t["sales_cycle_source"]
]
st.caption(
    f"🗓️ {t['start']} → {t['deadline']} ({t['weeks']} weeks) · sales cycle {t['sales_cycle_days']:.0f} "
    f"days ({cycle_src}) · generate leads in weeks 1-{max(t['lead_generation_weeks'], 1)}"
    + (f", then close for {t['lag_weeks']} week(s)" if t["lag_weeks"] else "")
)

if r["levers"]:
    title = "🔧 How to close the gap" if v["status"] == "not_feasible" else "🔧 Levers and headroom"
    with st.container(border=True):
        st.markdown(f"**{title}**")
        for lever in r["levers"]:
            st.markdown(f"- {lever['text']}")

tabs = st.tabs(
    [
        "📈 Weekly targets",
        "📡 Channels & budget",
        "🎲 Scenarios",
        "🗓️ 30/60/90 roadmap",
        "⚠️ Risks & assumptions",
    ]
)

# --- Weekly targets -------------------------------------------------------------------
with tabs[0]:
    wk = pd.DataFrame(r["weekly"])
    fig = go.Figure()
    fig.add_bar(
        x=wk["week"], y=wk["target_leads"], name="Leads needed per week", marker_color="#c7d2fe"
    )
    fig.add_scatter(
        x=wk["week"],
        y=wk["cumulative_target_customers"],
        name="Customers needed (cumulative)",
        mode="lines+markers",
        yaxis="y2",
        line={"color": "#16a34a", "dash": "dash"},
    )
    fig.add_scatter(
        x=wk["week"],
        y=wk["cumulative_projected_customers"],
        name="Customers projected (cumulative)",
        mode="lines+markers",
        yaxis="y2",
        line={"color": "#4f46e5"},
    )
    fig.update_layout(
        title=f"Weekly plan · {badge('projection')}",
        xaxis={"title": "Week", "dtick": 1},
        yaxis={"title": "Leads per week"},
        yaxis2={"title": "Customers (cumulative)", "overlaying": "y", "side": "right"},
        legend={"orientation": "h", "y": -0.25},
        height=420,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Targets are what the goal needs; projections are what the budget buys at the realistic case. "
        "Track your actual weekly numbers against the target columns."
    )
    show = wk[
        [
            "week",
            "week_start",
            "phase",
            "spend",
            "target_leads",
            "projected_leads",
            "cumulative_target_customers",
            "cumulative_projected_customers",
            "cumulative_spend",
        ]
    ]
    st.dataframe(
        show,
        hide_index=True,
        width="stretch",
        column_config={
            "week": "Week",
            "week_start": "Starts",
            "phase": "Phase",
            "spend": st.column_config.NumberColumn(f"Spend ({cur})", format="%,.0f"),
            "target_leads": st.column_config.NumberColumn("Leads needed", format="%,.0f"),
            "projected_leads": st.column_config.NumberColumn("Leads projected", format="%,.0f"),
            "cumulative_target_customers": st.column_config.NumberColumn(
                "Customers needed (cum.)", format="%,.1f"
            ),
            "cumulative_projected_customers": st.column_config.NumberColumn(
                "Customers projected (cum.)", format="%,.1f"
            ),
            "cumulative_spend": st.column_config.NumberColumn("Spend to date", format="%,.0f"),
        },
    )
    st.download_button(
        "⬇️ Weekly targets (CSV)",
        wk.to_csv(index=False).encode(),
        f"goal_weekly_{r['dataset']}.csv",
        "text/csv",
    )

# --- Channels -----------------------------------------------------------------------------
with tabs[1]:
    ch = pd.DataFrame(r["channels"])
    role_label = {
        "primary": "⬆️ Primary",
        "supporting": "➡️ Supporting",
        "test": "🧪 Test",
        "hold": "⏸️ Hold",
    }
    ch["role"] = ch["role"].map(role_label)
    funded = ch[ch["budget"] > 0]
    left, right = st.columns([2, 3])
    pie = go.Figure(
        go.Pie(
            labels=funded["channel"], values=funded["budget"], hole=0.55, textinfo="label+percent"
        )
    )
    pie.update_layout(
        title=f"Budget split · {badge('projection')}", showlegend=False, margin={"t": 40, "b": 0}
    )
    left.plotly_chart(pie, width="stretch")
    bars = go.Figure()
    bars.add_bar(
        y=funded["channel"], x=funded["customers"], orientation="h", marker_color="#4f46e5"
    )
    bars.update_layout(
        title="Projected customers by channel (realistic)",
        yaxis={"autorange": "reversed"},
        margin={"t": 40, "b": 0},
        height=320,
    )
    right.plotly_chart(bars, width="stretch")
    st.dataframe(
        ch[
            [
                "channel",
                "role",
                "budget",
                "share",
                "weekly_budget",
                "leads",
                "customers",
                "cac",
                "cpl",
                "conversion_rate",
                "why",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "channel": "Channel",
            "role": "Role",
            "budget": st.column_config.NumberColumn(f"🔵 Budget ({cur})", format="%,.0f"),
            "share": st.column_config.NumberColumn("Share", format="percent"),
            "weekly_budget": st.column_config.NumberColumn("Per week", format="%,.0f"),
            "leads": st.column_config.NumberColumn("🔵 Leads", format="%,.0f"),
            "customers": st.column_config.NumberColumn("🔵 Customers", format="%,.1f"),
            "cac": st.column_config.NumberColumn("🔵 CAC", format="%,.0f"),
            "cpl": st.column_config.NumberColumn("Cost per lead", format="%,.2f"),
            "conversion_rate": st.column_config.NumberColumn("Conv. rate", format="percent"),
            "why": st.column_config.TextColumn("Why", width="large"),
        },
    )
    st.caption(
        "Channels are recommended from historical performance in the data: conversion rate "
        f"{badge('actual')}, cost per lead {badge('input' if sent['cpl_overrides'] else 'assumption')}."
    )
    if r["excluded"]:
        st.caption(
            "Not used: " + "; ".join(f"**{x['channel']}** ({x['reason']})" for x in r["excluded"])
        )

# --- Scenarios -----------------------------------------------------------------------------
with tabs[2]:
    sdf = pd.DataFrame(r["scenarios"])
    colors = {"conservative": "#f59e0b", "realistic": "#4f46e5", "optimistic": "#16a34a"}
    fig = go.Figure(
        go.Bar(
            x=sdf["label"],
            y=sdf["customers"],
            marker_color=[colors[s] for s in sdf["scenario"]],
            text=[f"{x:,.0f}" for x in sdf["customers"]],
            textposition="outside",
        )
    )
    fig.add_hline(
        y=r["goal_math"]["target_customers"],
        line_dash="dash",
        annotation_text=f"Target {r['goal_math']['target_customers']:,}",
    )
    fig.update_layout(title="Customers by the deadline", yaxis_title="Customers", height=380)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        sdf[
            [
                "label",
                "conversion_rate",
                "cpl",
                "leads",
                "customers",
                "attainment",
                "cac",
                "revenue",
                "roas",
                "budget_needed",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "label": "Scenario",
            "conversion_rate": st.column_config.NumberColumn("Conv. rate", format="percent"),
            "cpl": st.column_config.NumberColumn("Cost per lead", format="%,.2f"),
            "leads": st.column_config.NumberColumn("Leads", format="%,.0f"),
            "customers": st.column_config.NumberColumn("Customers", format="%,.1f"),
            "attainment": st.column_config.NumberColumn("% of target", format="percent"),
            "cac": st.column_config.NumberColumn("CAC", format="%,.0f"),
            "revenue": st.column_config.NumberColumn("Revenue", format="%,.0f"),
            "roas": st.column_config.NumberColumn("Revenue per 1 spent", format="%.2f"),
            "budget_needed": st.column_config.NumberColumn("Budget for target", format="%,.0f"),
        },
    )
    st.caption(
        f"{badge('assumption')} Conservative and optimistic move conversion rate and cost per lead "
        f"by ±{sent['scenario_spread']:.0%} (change it under Advanced). This is a planning range, "
        "not a statistical confidence interval."
    )

# --- Roadmap ---------------------------------------------------------------------------------
with tabs[3]:
    cols = st.columns(len(r["roadmap"]))
    for col, phase in zip(cols, r["roadmap"], strict=True):
        with col.container(border=True):
            st.markdown(f"**{phase['phase']}**")
            if phase["status"] == "after_deadline":
                st.caption("After the deadline")
            st.markdown(f"_{phase['goal']}_")
            st.markdown("\n".join(f"- {a}" for a in phase["actions"]))
            if phase["milestones"]:
                st.markdown("**Milestones** " + badge("projection"))
                st.markdown("\n".join(f"- {x}" for x in phase["milestones"]))
    st.caption(
        "This roadmap is built from the plan's numbers, without AI. For messaging, content, campaigns "
        "and competitor ideas around this goal, use the AI marketing plan below."
    )

# --- Risks and assumptions ---------------------------------------------------------------------
with tabs[4]:
    left, right = st.columns(2)
    with left:
        st.markdown("#### Risks")
        level_icon = {"high": "🔴", "medium": "🟠", "low": "🟡"}
        for risk in r["risks"]:
            st.markdown(f"{level_icon[risk['level']]} **{risk['risk']}**  \n{risk['detail']}")
    with right:
        st.markdown("#### Assumptions")
        for a in r["assumptions"]:
            st.markdown(
                f"{badge(a['provenance'])} **{a['name']}**: {a['value']}  \n_{a['detail']}_"
            )
    with st.expander("How the planner works"):
        st.markdown("\n".join(f"- {x}" for x in r["method"]))
        for note in r["notes"]:
            st.caption(f"ℹ️ {note}")

# --- Next steps: AI modules -------------------------------------------------------------------
st.divider()
st.markdown("#### Next: turn the plan into action")
n1, n2 = st.columns(2)
goal_for_ai = {
    "target_customers": sent["target_customers"],
    "horizon_weeks": t["weeks"],
    "total_budget": sent["budget"],
    "currency": cur,
    "fx_rate": sent["fx_rate"],
    "conversion_rate": sent["conversion_rate"],
    "revenue_per_customer": sent["revenue_per_customer"],
    "sales_cycle_days": sent["sales_cycle_days"],
}
monthly_ds = g["monthly_budget_equivalent"] / (fx["rate"] or 1.0)
with n1.container(border=True):
    st.markdown(
        "**🚀 AI marketing plan for this goal**  \nGemini writes positioning, campaigns, content and a "
        "30/60/90 plan around these targets, citing the planner's numbers. One AI call; repeated "
        "requests are served from cache."
    )
    if st.button("Open AI Marketing Strategy with this goal", type="primary"):
        st.session_state["mkt_goal"] = {
            "dataset": r["dataset"],
            "goal": goal_for_ai,
            "monthly_budget": round(max(monthly_ds, 100.0), 2),
            "headline": v["headline"],
        }
        st.session_state["mkt_ds"] = r["dataset"]
        st.switch_page("views/marketing.py")
with n2.container(border=True):
    st.markdown(
        "**💬 Ask the AI Analyst**  \nThe analyst can run this planner itself, compare it with other "
        "data and answer follow-up questions in plain English."
    )
    if st.button("Ask the analyst about this goal"):
        st.session_state["analyst_pending"] = (
            f"I have {cur} {sent['budget']:,.0f} and want {sent['target_customers']:,} new customers "
            f"in {t['weeks']} weeks, benchmarked on the {r['dataset']} dataset. Is it feasible, what "
            "budget split do you recommend and what is the biggest risk?"
        )
        st.switch_page("views/analyst.py")
