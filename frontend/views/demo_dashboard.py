"""Module 4: GTM performance dashboard (demo data)."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from revpilot.ui.common import (
    APIError,
    C,
    cached_get,
    money,
    pct,
    ratio,
    require_data,
    setup_page,
    show_error,
)

setup_page(
    "GTM Performance Dashboard",
    "📊",
    "CAC, LTV, conversion, churn, revenue growth and ROI, overall and by acquisition channel.",
)
st.info(
    "This dashboard uses synthetic demo data. "
    "For real Olist data, open **Analyse → Revenue & Channels**.",
    icon="ℹ️",
)
require_data()

try:
    defaults = cached_get("/api/v1/metrics/dashboard")
except APIError as exc:
    show_error(exc)
    st.stop()

months = pd.date_range(
    defaults["data_range"]["first_month"], defaults["data_range"]["last_month"], freq="MS"
)
labels = [m.strftime("%Y-%m") for m in months]
all_channels = defaults["available_channels"]

with st.sidebar:
    st.subheader("Filters")
    start, end = st.select_slider(
        "Period",
        options=labels,
        value=(defaults["filters"]["start"][:7], defaults["filters"]["end"][:7]),
    )
    channels = st.multiselect("Channels", all_channels, default=all_channels)
    margin = st.slider("Gross margin", 0.5, 0.95, 0.80, 0.05, help="Used for LTV, ROI and payback")

if not channels:
    st.info("Select at least one channel.")
    st.stop()

params = [("start", start), ("end", end), ("gross_margin", margin)] + [
    ("channels", c) for c in channels
]
try:
    data = cached_get("/api/v1/metrics/dashboard", tuple(params))
except APIError as exc:
    show_error(exc)
    st.stop()

k = data["kpis"]
row1 = st.columns(4)
row1[0].metric("CAC", money(k["cac_usd"]), help="Marketing spend / new customers")
row1[1].metric("LTV", money(k["ltv_usd"]), help="ARPA x gross margin / monthly churn")
row1[2].metric("LTV : CAC", ratio(k["ltv_to_cac"]), help="Healthy SaaS: 3x or more")
row1[3].metric(
    "Payback",
    f"{k['payback_months']:.1f} mo" if k["payback_months"] else "n/a",
    help="Months of gross profit to recover CAC",
)
row2 = st.columns(4)
row2[0].metric(
    "Conversion rate", pct(k["conversion_rate"]), help="Leads created in the period that converted"
)
row2[1].metric("Monthly churn", pct(k["monthly_churn_rate"], 2), help="Average monthly logo churn")
row2[2].metric("Revenue growth", pct(k["revenue_growth"]), help="MRR change over the period")
row2[3].metric("Marketing ROI", pct(k["roi"], 0), help="(New customers x LTV - spend) / spend")
st.caption(
    f"{k['leads']:,} leads · {k['new_customers']:,} new customers · {money(k['marketing_spend_usd'])} spend · "
    f"{k['active_customers']:,} active customers · MRR {money(k['mrr_usd'])} · ARPA {money(k['arpa_usd'])}"
)

# --- Insights (rule-based) ----------------------------------------------------
by_channel = pd.DataFrame(data["by_channel"])
ranked = by_channel.dropna(subset=["ltv_to_cac"]).sort_values("ltv_to_cac", ascending=False)
if len(ranked) >= 2:
    best, worst = ranked.iloc[0], ranked.iloc[-1]
    insights = [
        f"**{best['channel']}** is the most efficient channel: LTV:CAC of {ratio(best['ltv_to_cac'])} "
        f"with CAC {money(best['cac_usd'])}.",
        f"**{worst['channel']}** is the least efficient at {ratio(worst['ltv_to_cac'])} "
        f"(CAC {money(worst['cac_usd'])}, payback {worst['payback_months'] or 0:.1f} months).",
    ]
    weak = ranked[ranked["ltv_to_cac"] < 3]
    if not weak.empty:
        insights.append(
            f"Below the 3x LTV:CAC benchmark: {', '.join(weak['channel'])}. Consider shifting budget "
            f"toward {best['channel']}."
        )
    with st.container(border=True):
        st.markdown("**💡 Insights**\n" + "\n".join(f"- {i}" for i in insights))

# --- Trends -------------------------------------------------------------------
monthly = pd.DataFrame(data["monthly"])
monthly["month"] = pd.to_datetime(monthly["month"])

left, right = st.columns(2)
with left:
    fig = px.area(
        monthly,
        x="month",
        y="mrr_usd",
        title="Monthly recurring revenue",
        labels={"mrr_usd": "MRR (USD)", "month": ""},
    )
    st.plotly_chart(fig, width="stretch")
with right:
    fig = go.Figure()
    fig.add_bar(x=monthly["month"], y=monthly["new_customers"], name="New", marker_color=C.good)
    fig.add_bar(
        x=monthly["month"], y=-monthly["churned_customers"], name="Churned", marker_color=C.bad
    )
    fig.update_layout(title="New vs churned customers", barmode="relative")
    st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)
with left:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(
        x=monthly["month"],
        y=monthly["marketing_spend_usd"],
        name="Spend",
        marker_color=C.brand_soft,
    )
    fig.add_scatter(
        x=monthly["month"],
        y=monthly["cac_usd"],
        name="CAC",
        mode="lines+markers",
        secondary_y=True,
        line_color=C.warn,
    )
    fig.update_layout(title="Marketing spend and CAC")
    fig.update_yaxes(title_text="Spend (USD)", secondary_y=False)
    fig.update_yaxes(title_text="CAC (USD)", secondary_y=True)
    st.plotly_chart(fig, width="stretch")
with right:
    fig = px.line(
        monthly,
        x="month",
        y=["conversion_rate", "churn_rate"],
        markers=True,
        title="Conversion and churn rates",
        labels={"value": "", "month": "", "variable": ""},
    )
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    st.caption("The latest months' conversion reads low because those leads are still deciding.")

# --- Channels -----------------------------------------------------------------
st.subheader("Channel performance")
left, right = st.columns([3, 2])
with left:
    st.dataframe(
        by_channel[
            [
                "channel",
                "new_customers",
                "marketing_spend_usd",
                "cac_usd",
                "conversion_rate",
                "ltv_usd",
                "ltv_to_cac",
                "roi",
                "payback_months",
            ]
        ].sort_values("ltv_to_cac", ascending=False),
        hide_index=True,
        width="stretch",
        column_config={
            "channel": "Channel",
            "new_customers": "Customers",
            "marketing_spend_usd": st.column_config.NumberColumn("Spend", format="$%,.0f"),
            "cac_usd": st.column_config.NumberColumn("CAC", format="$%,.0f"),
            "conversion_rate": st.column_config.NumberColumn("Conversion", format="percent"),
            "ltv_usd": st.column_config.NumberColumn("LTV", format="$%,.0f"),
            "ltv_to_cac": st.column_config.NumberColumn("LTV:CAC", format="%.1fx"),
            "roi": st.column_config.NumberColumn("ROI", format="percent"),
            "payback_months": st.column_config.NumberColumn("Payback (mo)", format="%.1f"),
        },
    )
with right:
    plot = by_channel.dropna(subset=["cac_usd", "ltv_usd"])
    fig = px.scatter(
        plot,
        x="cac_usd",
        y="ltv_usd",
        size="new_customers",
        color="channel",
        text="channel",
        title="CAC vs LTV (bubble = customers)",
        labels={"cac_usd": "CAC", "ltv_usd": "LTV"},
    )
    if not plot.empty:
        top = max(plot["cac_usd"].max(), plot["ltv_usd"].max() / 3)
        fig.add_scatter(
            x=[0, top],
            y=[0, 3 * top],
            mode="lines",
            line={"dash": "dot", "color": "grey"},
            name="LTV = 3 x CAC",
        )
    fig.update_traces(textposition="top center", selector={"mode": "markers+text"})
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")

with st.expander("Metric definitions"):
    st.markdown(
        """
- **CAC**: marketing spend / new customers in the period.
- **LTV**: ARPA x gross margin / monthly churn rate. If a channel had no churn in the period, the
  overall churn rate is used instead so LTV stays finite.
- **LTV:CAC**: 3x or more is the usual SaaS benchmark.
- **Conversion rate**: leads created in the period that have converted so far.
- **Monthly churn**: customers lost in a month / customers active at the start of that month, averaged.
- **Revenue growth**: MRR at the end of the period vs MRR just before it started.
- **ROI**: projected lifetime gross profit of new customers vs the spend to acquire them.
- **Payback**: months of gross profit per customer needed to earn back CAC.
"""
    )
st.download_button(
    "⬇️ Download monthly data (CSV)",
    monthly.to_csv(index=False).encode(),
    "gtm_monthly.csv",
    "text/csv",
)
