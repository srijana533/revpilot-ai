"""Budget Optimizer, What-if planner and revenue forecast."""

import pandas as pd
import plotly.express as px
import streamlit as st

from revpilot.ui.common import (
    APIError,
    C,
    badge,
    cached_get,
    data_banner,
    dataset_picker,
    header,
    metric,
    money,
    pct,
    post,
    show_error,
)

header(
    "Budget Optimizer & What-if",
    "🎯",
    "Enter a monthly budget and get the best channel split with projected outcomes, test scenarios, "
    "and see where revenue is heading.",
)
ds = dataset_picker(None, key="budget_ds", allow=("olist", "demo", "xeducation"))
data_banner(ds)
cur = ds["currency"]
has_revenue = ds["key"] in ("olist", "demo")  # X Education has leads but no revenue history

tab_opt, tab_whatif, tab_forecast = st.tabs(
    ["🎯 Budget optimizer", "🧪 What-if planner", "🔮 Forecast"]
)

# --- Optimizer ----------------------------------------------------------------------------
with tab_opt:
    econ = cached_get("/api/v1/marketing/performance", (("dataset", ds["key"]),))
    spend_kind = (
        "recorded"
        if econ["context"]["spend_source"] == "recorded"
        else "estimated from cost-per-lead assumptions"
    )
    if econ["window"]:
        hist_monthly = econ["totals"]["spend"] / econ["window"]["months"]
        budget_help = (
            f"Historical average: {money(hist_monthly, currency=cur)}/month ({spend_kind})."
        )
    else:  # undated data: no monthly history to anchor on
        hist_monthly = econ["totals"]["spend"] / 12
        budget_help = (
            f"This dataset has no dates. Total spend across all its leads is "
            f"{money(econ['totals']['spend'], currency=cur)} ({spend_kind})."
        )
    default_budget = float(round(max(hist_monthly, 1000), -3))
    with st.form("budget_form"):
        a, b, c = st.columns([2, 1, 1])
        budget = a.number_input(
            f"Monthly marketing budget ({cur})",
            min_value=100.0,
            value=default_budget,
            step=1000.0,
            help=budget_help,
        )
        max_share = b.slider(
            "Max share per channel", 0.2, 1.0, 0.5, 0.05, help="Limits concentration risk"
        )
        scale = c.slider(
            "Max × historical spend",
            1.0,
            5.0,
            2.0,
            0.5,
            help="How far a channel can be scaled beyond what it has absorbed before",
        )
        channels = [ch["channel"] for ch in econ["channels"]]
        exclude = st.multiselect("Exclude channels", channels)
        run = st.form_submit_button("Optimise budget", type="primary")

    if (
        run
        or "budget_result" not in st.session_state
        or st.session_state.get("budget_ds_last") != ds["key"]
    ):
        try:
            st.session_state["budget_result"] = post(
                "/api/v1/decisions/budget",
                json={
                    "dataset": ds["key"],
                    "monthly_budget": budget,
                    "max_share": max_share,
                    "scale_limit": scale,
                    "exclude": exclude,
                },
            )
            st.session_state["budget_ds_last"] = ds["key"]
        except APIError as exc:
            show_error(exc)
            st.stop()
    r = st.session_state["budget_result"]
    o, cm = r["optimized"], r["current_mix"]

    st.caption(
        f"{badge('projection')} All outputs below are projections from historical conversion rates and "
        f"{'recorded' if r['based_on']['spend_source'] == 'recorded' else 'assumed'} costs per lead."
    )
    k = st.columns(5)
    metric(k[0], "Projected leads / month", f"{o['leads']:,.0f}", "projection")
    metric(
        k[1],
        "Projected conversions / month",
        f"{o['conversions']:,.1f}",
        "projection",
        f"90% range {o['conversions_low']:.1f} to {o['conversions_high']:.1f}",
    )
    metric(k[2], "Projected CAC", money(o["cac"], currency=cur), "projection")
    metric(
        k[3],
        "Projected customer value",
        money(o["value"], currency=cur),
        "projection",
        "Conversions × value per conversion (lifetime, after take rate / margin)",
    )
    uplift = r["uplift_vs_current_mix"]
    metric(
        k[4],
        "vs current channel mix",
        pct(uplift) if uplift is not None else "n/a",
        "projection",
        f"Same budget in historical proportions: {cm['conversions']:.1f} conversions, {money(cm['value'], currency=cur)} value",
    )
    for w in r["warnings"]:
        st.warning(w)

    rows = pd.DataFrame(
        [
            {
                "channel": c["channel"],
                "budget": c["budget"],
                "current_mix_budget": c["current_mix_budget"],
                "leads": c["projection"]["leads"],
                "conversions": c["projection"]["conversions"],
                "range": f"{c['projection']['conversions_low']:.1f} – {c['projection']['conversions_high']:.1f}",
                "cac": c["projection"]["cac"],
                "value_per_spend": c["value_per_spend"],
                "above_proven_scale": c["above_proven_scale"],
            }
            for c in r["channels"]
        ]
    )
    left, right = st.columns([2, 3])
    funded = rows[rows["budget"] > 0]
    fig = px.pie(
        funded,
        names="channel",
        values="budget",
        hole=0.55,
        title=f"Recommended split · {badge('projection')}",
    )
    fig.update_traces(textinfo="label+percent")
    fig.update_layout(showlegend=False)
    left.plotly_chart(fig, width="stretch")
    comp = rows.melt(
        id_vars="channel",
        value_vars=["current_mix_budget", "budget"],
        var_name="mix",
        value_name="amount",
    )
    comp["mix"] = comp["mix"].map({"current_mix_budget": "Current mix", "budget": "Recommended"})
    fig = px.bar(
        comp,
        x="amount",
        y="channel",
        color="mix",
        orientation="h",
        barmode="group",
        title="Recommended vs current mix (same budget)",
        labels={"amount": cur, "channel": ""},
        color_discrete_map={"Current mix": C.neutral, "Recommended": C.brand},
    )
    fig.update_layout(legend={"orientation": "h", "y": -0.2})
    right.plotly_chart(fig, width="stretch")

    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={
            "channel": "Channel",
            "budget": st.column_config.NumberColumn(f"🔵 Budget ({cur})", format="%,.0f"),
            "current_mix_budget": st.column_config.NumberColumn("Current mix", format="%,.0f"),
            "leads": st.column_config.NumberColumn("🔵 Leads", format="%,.0f"),
            "conversions": st.column_config.NumberColumn("🔵 Conversions", format="%.1f"),
            "range": "🔵 90% range",
            "cac": st.column_config.NumberColumn("🔵 CAC", format="%,.0f"),
            "value_per_spend": st.column_config.NumberColumn(
                "Value per 1 spent", format="%.2f", help="Below 1.00 the channel loses money"
            ),
            "above_proven_scale": st.column_config.NumberColumn(
                "Above proven scale", format="%,.0f"
            ),
        },
    )
    if r["excluded"]:
        st.caption(
            "Not allocated: "
            + "; ".join(f"**{e['channel']}** ({e['reason']})" for e in r["excluded"])
        )
    with st.expander("How the optimizer works"):
        for m in r["method"]:
            st.markdown(f"- {m}")
        st.markdown("**Assumptions used** " + badge("assumption"))
        st.json(r["based_on"]["assumptions_used"])
    csv = rows.to_csv(index=False).encode()
    st.download_button("⬇️ Download allocation (CSV)", csv, f"budget_{ds['key']}.csv", "text/csv")
    st.page_link(
        "views/marketing.py",
        label="Build a full marketing plan around this split → AI Marketing Strategy",
        icon="🚀",
    )
