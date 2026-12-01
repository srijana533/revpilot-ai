"""Module 2: customer segmentation."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from revpilot.ui.common import (
    APIError,
    money,
    pct,
    post,
    request,
    require_data,
    setup_page,
    show_error,
)

setup_page(
    "Customer Segmentation",
    "",
    "Upload a customer list (or use the demo data) and get named segments with a "
    "recommended action for each.",
)
require_data()

with st.expander("CSV format"):
    st.markdown(
        """
| Column | Required | Example |
|---|---|---|
| `industry` | yes | Software |
| `employee_count` (or *Company Size*) | yes | 120 |
| `annual_revenue_usd` (or *Revenue*) | yes | 25000000 |
| `country` (or *Location*) | yes | India |
| `previous_purchases_usd` (or *Previous Purchases*) | yes | 14500 |
| `engagement_score` 0-100, or `engagement_level` Low/Medium/High | yes | 72 |
| `customer_id`, `company_name` | optional | |

Headers are case-insensitive. Rows with invalid values are skipped and listed.
"""
    )
    try:
        sample = request("GET", "/api/v1/segmentation/sample.csv").content
        st.download_button(
            "Download sample CSV (demo customers)", sample, "customers_sample.csv", "text/csv"
        )
    except APIError:
        pass

c1, c2 = st.columns([2, 1])
source = c1.radio(
    "Data source", ["Demo customers from the database", "Upload a CSV"], horizontal=True
)
auto = c2.toggle("Choose number of segments automatically", value=True)
k = None if auto else c2.slider("Number of segments", 2, 10, 4)

upload = st.file_uploader("Customer CSV", type=["csv"]) if source == "Upload a CSV" else None
run = st.button(
    "Segment customers", type="primary", disabled=source == "Upload a CSV" and upload is None
)

if run:
    with st.spinner("Clustering customers..."):
        try:
            params = {"k": k} if k else {}
            if upload is not None:
                files = {"file": (upload.name, upload.getvalue(), "text/csv")}
                st.session_state["segments"] = post(
                    "/api/v1/segmentation/upload", files=files, params=params, timeout=120
                )
            else:
                st.session_state["segments"] = post(
                    "/api/v1/segmentation/database", params=params, timeout=120
                )
        except APIError as exc:
            st.session_state.pop("segments", None)
            show_error(exc)

result = st.session_state.get("segments")
if not result:
    st.stop()

st.divider()
m = st.columns(4)
m[0].metric("Customers segmented", f"{result['rows_used']:,}")
m[1].metric("Segments", result["k"])
m[2].metric(
    "Silhouette score",
    f"{result['silhouette']:.2f}",
    help="Cluster separation from -1 to 1, estimated on up to 2,000 customers. "
    "Above 0.25 means meaningful structure.",
)
m[3].metric("Rows skipped", result["dropped_rows"])
if result["warnings"]:
    with st.expander(f"⚠️ {result['dropped_rows']} rows skipped"):
        for w in result["warnings"]:
            st.caption(w)

segments = pd.DataFrame(result["segments"])
colors = px.colors.qualitative.Set2
color_map = {name: colors[i % len(colors)] for i, name in enumerate(segments["segment"])}

st.subheader("Segments")
for _, s in segments.iterrows():
    with st.container(border=True):
        a, b, c, d = st.columns([3, 1, 1, 1])
        a.markdown(f"**{s['segment']}**  \n{s['description']}")
        b.metric(
            "Customers", f"{s['customers']:,}", pct(s["share"], 0) + " of total", delta_color="off"
        )
        c.metric("Avg purchases", money(s["avg_purchases_usd"]))
        d.metric("Avg engagement", f"{s['avg_engagement']:.0f}/100")
        st.caption(
            f"{s['recommended_action']}  ·  Typical: {s['top_industry']}, {s['top_country']}, "
            f"{s['median_employees']:.0f} employees"
        )

assignments = pd.DataFrame(result["assignments"])
left, right = st.columns(2)
with left:
    fig = px.bar(
        segments,
        x="segment",
        y=["share", "purchase_share"],
        barmode="group",
        labels={"value": "Share", "segment": "", "variable": ""},
        title="Share of customers vs share of revenue",
    )
    fig.for_each_trace(
        lambda t: t.update(name={"share": "Customers", "purchase_share": "Revenue"}[t.name])
    )
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
with right:
    plot = assignments.sample(min(len(assignments), 4_000), random_state=0)
    plot = plot.assign(purchases=np.log10(plot["previous_purchases_usd"] + 1))
    fig = px.scatter(
        plot,
        x="engagement_score",
        y="purchases",
        color="segment",
        color_discrete_map=color_map,
        opacity=0.6,
        hover_data=["company_name", "industry", "employee_count"],
        labels={"engagement_score": "Engagement score", "purchases": "Purchases (log10 $)"},
        title="Engagement vs spend",
    )
    st.plotly_chart(fig, width="stretch")

st.subheader("Customers by segment")
pick = st.multiselect(
    "Show segments", segments["segment"].tolist(), default=segments["segment"].tolist()[:1]
)
view = assignments[assignments["segment"].isin(pick)] if pick else assignments
st.dataframe(
    view,
    hide_index=True,
    width="stretch",
    column_config={
        "annual_revenue_usd": st.column_config.NumberColumn("Revenue", format="$%,.0f"),
        "previous_purchases_usd": st.column_config.NumberColumn("Purchases", format="$%,.0f"),
        "engagement_score": st.column_config.ProgressColumn(
            "Engagement", min_value=0, max_value=100, format="%.0f"
        ),
    },
)
st.download_button(
    "Download all assignments (CSV)",
    assignments.to_csv(index=False).encode(),
    "customer_segments.csv",
    "text/csv",
)
