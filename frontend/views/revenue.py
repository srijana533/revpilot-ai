"""Revenue & Channels: what happened, why, and what to do next."""

import pandas as pd
import plotly.express as px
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
    ratio,
    show_error,
)

header(
    "Revenue & Channels",
    "📊",
    "Revenue trend, account growth and churn, and the unit economics of every acquisition channel.",
)
ds = dataset_picker("funnel", key="revenue_ds")
data_banner(ds)
cur, labels = ds["currency"], ds["labels"]
rev_label = labels.get("revenue", "Revenue")
accounts = labels.get("accounts", "accounts")

try:
    ov = cached_get("/api/v1/metrics/overview", (("dataset", ds["key"]),))
    econ = cached_get("/api/v1/marketing/performance", (("dataset", ds["key"]),))
except APIError as exc:
    show_error(exc)
    st.stop()

k, prov = ov["kpis"], ov["provenance"]
t = econ["totals"]
legend()

c = st.columns(6)
metric(
    c[0],
    f"{rev_label} (period)",
    money(k["revenue_total"], currency=cur),
    prov["revenue_total"],
    f"{ov['window']['start'][:7]} to {ov['window']['end'][:7]}",
)
metric(
    c[1],
    "Last 3 months vs prior 3",
    pct(k["revenue_momentum_3m"]),
    "actual",
    "Average monthly revenue of the last 3 months compared with the 3 months before.",
)
metric(
    c[2], f"Active {accounts}", f"{k['active_accounts']:,}", "actual", "In the last month of data."
)
metric(
    c[3],
    "Monthly churn",
    pct(k["monthly_churn_rate"]),
    "actual",
    f"Share of {accounts} active one month with no revenue for the next 3 months.",
)
metric(
    c[4],
    f"{labels.get('lead', 'Lead')} → {labels.get('conversion', 'customer')}",
    pct(t["conversion_rate"]),
    "actual",
    f"{t['conversions']:,} of {t['leads']:,} in {econ['window']['start'][:7]} to {econ['window']['end'][:7]}.",
)
cac_kind = "actual" if econ["context"]["spend_source"] == "recorded" else "estimate"
metric(
    c[5],
    "LTV : CAC",
    ratio(t["ltv_to_cac"]),
    "estimate",
    "Value of a conversion (LTV x activation) divided by CAC. 3x+ is the usual target.",
)

tab_names = ["📈 Trend", "📡 Channels", "🧩 Segments"] + (
    ["🚚 Operations"] if ds["key"] == "olist" else []
)
tabs = st.tabs(tab_names)
tab_trend, tab_channels, tab_segments = tabs[:3]

# --- Trend ----------------------------------------------------------------------------
with tab_trend:
    monthly = pd.DataFrame(ov["monthly"])
    monthly["month"] = pd.to_datetime(monthly["month"])
    left, right = st.columns(2)
    fig = px.area(
        monthly,
        x="month",
        y="revenue",
        labels={"revenue": f"{rev_label} ({cur})", "month": ""},
        title=f"{rev_label} per month · {badge('actual')}",
    )
    fig.update_traces(line_color="#4f46e5", fillcolor="rgba(79,70,229,0.15)")
    left.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    fig.add_bar(
        x=monthly["month"],
        y=monthly["new_accounts"],
        name=f"New {accounts}",
        marker_color="#16a34a",
    )
    fig.add_bar(
        x=monthly["month"],
        y=-monthly["churned_accounts"].fillna(0),
        name=f"Churned {accounts}",
        marker_color="#dc2626",
    )
    fig.add_scatter(
        x=monthly["month"],
        y=monthly["active_accounts"],
        name=f"Active {accounts}",
        yaxis="y2",
        line={"color": "#111827"},
    )
    fig.update_layout(
        title=f"{accounts.capitalize()}: new, churned and active · {badge('actual')}",
        barmode="relative",
        yaxis2={"overlaying": "y", "side": "right", "showgrid": False},
        legend={"orientation": "h", "y": -0.15},
    )
    right.plotly_chart(fig, width="stretch")
    unknown = monthly["churned_accounts"].isna().sum()
    if unknown:
        st.caption(
            f"Churn for the last {unknown - 1} month(s) is unknown: inactivity can't be confirmed yet."
        )

    with st.container(border=True):
        st.markdown("**What this means**")
        points = []
        if k["revenue_momentum_3m"] is not None:
            direction = "grew" if k["revenue_momentum_3m"] > 0 else "fell"
            points.append(
                f"{rev_label} {direction} {pct(abs(k['revenue_momentum_3m']))} in the last 3 months vs the 3 before."
            )
        if k["monthly_churn_rate"]:
            life = 1 / k["monthly_churn_rate"]
            points.append(
                f"At {pct(k['monthly_churn_rate'])} monthly churn, an average {labels.get('account', 'account')} "
                f"stays about {life:.0f} months, so retention has a large effect on lifetime value."
            )
        if ds["key"] == "olist" and t.get("activation_rate") is not None:
            points.append(
                f"Only {pct(t['activation_rate'])} of closed deals started selling: onboarding new sellers "
                "is as important as winning them."
            )
        for p in points:
            st.markdown(f"- {p}")

# --- Channels ---------------------------------------------------------------------------
with tab_channels:
    ch = pd.DataFrame(econ["channels"])
    st.caption(
        f"Leads created {econ['window']['start'][:7]} to {econ['window']['end'][:7]} · Spend: "
        + (
            badge("recorded")
            if econ["context"]["spend_source"] == "recorded"
            else f"{badge('assumption')} (leads × cost per lead, edit in Data → Datasets & Assumptions)"
        )
    )
    for note in econ["notes"]:
        st.caption(f"ℹ️ {note}")

    view = ch[
        [
            "channel",
            "leads",
            "conversions",
            "conversion_rate",
            "revenue",
            "spend",
            "cpl",
            "breakeven_cpl",
            "cac",
            "value_per_conversion",
            "ltv_to_cac",
            "roi",
            "low_volume",
        ]
    ].copy()
    st.dataframe(
        view.sort_values("ltv_to_cac", ascending=False),
        hide_index=True,
        width="stretch",
        column_config={
            "channel": "Channel",
            "leads": st.column_config.NumberColumn(
                f"🟢 {labels.get('leads', 'Leads')}", format="%d"
            ),
            "conversions": st.column_config.NumberColumn("🟢 Conversions", format="%d"),
            "conversion_rate": st.column_config.NumberColumn("🟢 Conv. rate", format="percent"),
            "revenue": st.column_config.NumberColumn(
                f"🟢 {rev_label} from acquired {accounts}", format="%,.0f"
            ),
            "spend": st.column_config.NumberColumn(
                f"{'🟢' if cac_kind == 'actual' else '🟡'} Spend", format="%,.0f"
            ),
            "cpl": st.column_config.NumberColumn(
                f"{'🟢' if cac_kind == 'actual' else '🟡'} Cost / lead", format="%,.0f"
            ),
            "breakeven_cpl": st.column_config.NumberColumn(
                "🟠 Break-even cost / lead",
                format="%,.0f",
                help="Most you can pay per lead and still break even",
            ),
            "cac": st.column_config.NumberColumn(
                f"{'🟢' if cac_kind == 'actual' else '🟠'} CAC", format="%,.0f"
            ),
            "value_per_conversion": st.column_config.NumberColumn(
                "🟠 Value / conversion", format="%,.0f"
            ),
            "ltv_to_cac": st.column_config.NumberColumn("🟠 LTV:CAC", format="%.2fx"),
            "roi": st.column_config.NumberColumn("🟠 ROI", format="percent"),
            "low_volume": st.column_config.CheckboxColumn("Low volume"),
        },
    )

    left, right = st.columns(2)
    plot = ch[ch["leads"] >= 20].copy()
    plot["err_lo"] = plot["conversion_rate"] - plot["conversion_rate_low"]
    plot["err_hi"] = plot["conversion_rate_high"] - plot["conversion_rate"]
    fig = px.bar(
        plot.sort_values("conversion_rate"),
        x="conversion_rate",
        y="channel",
        orientation="h",
        error_x="err_hi",
        error_x_minus="err_lo",
        title=f"Conversion rate with 90% range · {badge('actual')}",
        labels={"conversion_rate": "Conversion rate", "channel": ""},
    )
    fig.update_xaxes(tickformat=".0%")
    fig.update_traces(marker_color="#4f46e5")
    left.plotly_chart(fig, width="stretch")

    if plot["cpl"].notna().any():
        fig = go.Figure()
        ordered = plot.sort_values("breakeven_cpl")
        fig.add_bar(
            y=ordered["channel"],
            x=ordered["breakeven_cpl"],
            orientation="h",
            name="Break-even cost per lead",
            marker_color="#16a34a",
        )
        fig.add_scatter(
            y=ordered["channel"],
            x=ordered["cpl"],
            mode="markers",
            name="Current cost per lead",
            marker={"color": "#dc2626", "size": 11, "symbol": "line-ns-open", "line": {"width": 3}},
        )
        fig.update_layout(
            title=f"Can you afford each channel? · {badge('estimate')}",
            xaxis_title=f"{cur} per lead",
            legend={"orientation": "h", "y": -0.2},
        )
        right.plotly_chart(fig, width="stretch")
        right.caption(
            "Green bar = most you can pay per lead and still break even. Red mark = what you pay "
            "(recorded or assumed). Mark beyond the bar: the channel loses money."
        )

    with st.container(border=True):
        st.markdown("**What to do next**")
        usable = (ch["leads"] >= 50) & ch["ltv_to_cac"].notna() & ~ch["suspicious"].astype(bool)
        ranked = ch[usable].sort_values("ltv_to_cac", ascending=False)
        ranked = ranked[
            ~ranked["channel"].str.lower().isin(["unknown", "other", "other (small sources)"])
        ]
        if len(ranked) >= 2:
            best, worst = ranked.iloc[0], ranked.iloc[-1]
            st.markdown(
                f"- **Grow {best['channel']}**: best LTV:CAC ({ratio(best['ltv_to_cac'])}), "
                f"converting {pct(best['conversion_rate'])} of leads."
            )
            st.markdown(
                f"- **Fix or cut {worst['channel']}**: LTV:CAC {ratio(worst['ltv_to_cac'])}. It breaks even only "
                f"if a lead costs under {money(worst['breakeven_cpl'], currency=cur)}."
            )
        losing = ranked[ranked["cpl"] > ranked["breakeven_cpl"]]["channel"].tolist()
        if losing:
            st.markdown(
                f"- At current costs these channels lose money: {', '.join(losing)}. "
                "Renegotiate costs or improve their conversion before scaling."
            )
        st.page_link(
            "views/budget.py", label="Turn this into a budget split → Budget Optimizer", icon="🎯"
        )

# --- Segments ---------------------------------------------------------------------------
with tab_segments:
    seg = pd.DataFrame(ov["segments"])
    if seg.empty:
        st.info("No segment data for this dataset.")
    else:
        top = seg.head(15)
        left, right = st.columns([3, 2])
        fig = px.bar(
            top.sort_values("revenue"),
            x="revenue",
            y="segment",
            orientation="h",
            title=f"Top {labels.get('segment', 'segments')} by {rev_label} · {badge('actual')}",
            labels={"revenue": f"{rev_label} ({cur})", "segment": ""},
        )
        fig.update_traces(marker_color="#4f46e5")
        left.plotly_chart(fig, width="stretch")
        growth = top.dropna(subset=["growth_second_half"]).sort_values(
            "growth_second_half", ascending=False
        )
        fig = px.bar(
            growth,
            x="segment",
            y="growth_second_half",
            title=f"Growth, first half vs second half of the period · {badge('actual')}",
            labels={"growth_second_half": "Growth", "segment": ""},
        )
        fig.update_yaxes(tickformat=".0%")
        fig.update_traces(marker_color="#16a34a")
        right.plotly_chart(fig, width="stretch")
        fastest = growth.head(3)["segment"].tolist()
        if fastest:
            st.success(
                f"Fastest-growing large {labels.get('segment', 'segments')}: {', '.join(fastest)}. "
                "Prioritise them in targeting and content."
            )

# --- Operations (Olist only) -------------------------------------------------------------
if ds["key"] == "olist":
    with tabs[3]:
        ops = ov["operations"]
        c = st.columns(3)
        metric(
            c[0],
            "Review score, on-time delivery",
            f"{ops['review_on_time']:.2f} / 5",
            "actual",
            f"{ops['orders_on_time']:,} orders",
        )
        metric(
            c[1],
            "Review score, late delivery",
            f"{ops['review_late']:.2f} / 5",
            "actual",
            f"{ops['orders_late']:,} orders",
        )
        metric(
            c[2], "Difference", f"{ops['review_on_time'] - ops['review_late']:.2f} points", "actual"
        )
        states = pd.DataFrame(ops["states"])
        fig = px.scatter(
            states,
            x="late_rate",
            y="avg_review",
            size="gmv",
            text="state",
            title=f"Late deliveries vs review score by customer state · {badge('actual')}",
            labels={"late_rate": "Late delivery rate", "avg_review": "Average review"},
        )
        fig.update_xaxes(tickformat=".0%")
        fig.update_traces(textposition="top center", marker_color="#4f46e5")
        st.plotly_chart(fig, width="stretch")
        worst = states.sort_values("late_rate", ascending=False).iloc[0]
        st.warning(
            f"Late deliveries cut review scores by {ops['review_on_time'] - ops['review_late']:.1f} points. "
            f"{worst['state']} has the highest late rate ({pct(worst['late_rate'])}): fixing logistics there "
            "protects ratings, which drive repeat purchases."
        )
