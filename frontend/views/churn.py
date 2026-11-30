"""Churn risk and retention on real IBM Telco data."""

import pandas as pd
import plotly.express as px
import streamlit as st

from revpilot.ui.common import (
    APIError,
    badge,
    cached_get,
    data_banner,
    datasets,
    header,
    metric,
    money,
    pct,
    post,
    show_error,
)

header(
    "Churn & Retention",
    "🛟",
    "Who is likely to leave, why, how much revenue is at stake, and the retention play most likely to work "
    "for each customer.",
)
ds = next((d for d in datasets("churn") if d["key"] == "telco"), None)
if ds is None:
    st.warning("The Telco churn dataset isn't loaded. Run `revpilot-ingest telco`.")
    st.stop()
data_banner(ds)

try:
    model = cached_get("/api/v1/scoring/churn/model")
    actions = cached_get("/api/v1/decisions/actions", (("module", "churn"), ("limit", 1000)))[
        "sections"
    ]["churn"]
    drivers = cached_get("/api/v1/scoring/churn/drivers")
except (APIError, KeyError) as exc:
    show_error(
        exc
        if isinstance(exc, APIError)
        else APIError("No churn scores yet. Run `revpilot-ingest telco`.")
    )
    st.stop()

m, s = model["metrics"], actions["summary"]
c = st.columns(5)
metric(
    c[0], "High-risk customers", f"{s['high_risk']:,}", "model", "Churn probability of 50% or more"
)
metric(c[1], "Medium risk", f"{s['medium_risk']:,}", "model", "25-50%")
metric(
    c[2],
    "Monthly revenue at risk",
    money(s["monthly_revenue_at_risk"]),
    "model",
    "Sum over current customers of churn probability × monthly charges",
)
metric(
    c[3],
    "Worth a retention offer",
    f"{s['worth_contacting']:,}",
    "estimate",
    actions["value_basis"],
)
metric(
    c[4],
    "Model ROC AUC",
    f"{m['roc_auc']:.3f}",
    "model",
    f"{m['validation']}; benchmark {m['benchmark_roc_auc']:.3f}",
)

tab_drivers, tab_list, tab_plays, tab_sim, tab_model = st.tabs(
    [
        "🔍 Why customers leave",
        "📋 At-risk customers",
        "🛟 Retention plays",
        "🧪 Try a customer",
        "📈 Model",
    ]
)

with tab_drivers:
    d = pd.DataFrame(drivers["drivers"])
    fig = px.bar(
        d.sort_values("revenue_at_risk"),
        x="revenue_at_risk",
        y="driver",
        orientation="h",
        color="customers",
        color_continuous_scale="Purples",
        title=f"Biggest risk factor of each high/medium-risk customer · {badge('model')}",
        labels={"revenue_at_risk": "Monthly revenue at risk (USD)", "driver": ""},
    )
    st.plotly_chart(fig, width="stretch")
    if not d.empty:
        top = d.iloc[0]
        st.info(
            f"**{top['driver']}** is the top risk factor for {top['customers']:,} customers "
            f"({money(top['revenue_at_risk'])}/month at risk). Address it first."
        )

with tab_list:
    bands = st.multiselect(
        "Risk band",
        ["H", "M", "L"],
        default=["H", "M"],
        format_func={"H": "High", "M": "Medium", "L": "Low"}.get,
    )
    items = [i for i in actions["items"] if i["risk_band"] in bands]
    rows = pd.DataFrame(
        [
            {
                "customer": i["label"],
                "risk": i["probability"],
                "band": i["risk_band"],
                "monthly": i["monthly_value"],
                "at_risk": i["revenue_at_risk"],
                "play": i["action"],
                "risk_after": i["risk_after_action"],
                "net_value": i["expected_net_value"],
                "contract": i["attributes"].get("contract"),
                "tenure": i["attributes"].get("tenure_months"),
                "internet": i["attributes"].get("internet_service"),
                "why": "; ".join(i["why"]),
            }
            for i in items
        ]
    )
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=460,
        column_config={
            "risk": st.column_config.ProgressColumn(
                "🟣 Churn risk", min_value=0, max_value=1, format="percent"
            ),
            "monthly": st.column_config.NumberColumn("🟢 Monthly charges", format="$%.2f"),
            "at_risk": st.column_config.NumberColumn("🟣 Expected loss / month", format="$%.2f"),
            "risk_after": st.column_config.NumberColumn("🟣 Risk after play", format="percent"),
            "net_value": st.column_config.NumberColumn("🟠 Net value of offer", format="$%,.0f"),
            "tenure": "Tenure (mo)",
            "why": "Top risk factors",
        },
    )
    st.download_button(
        "⬇️ Download (CSV)", rows.to_csv(index=False).encode(), "churn_risk.csv", "text/csv"
    )
    st.caption(
        "Scores are out-of-fold: no customer was scored by a model trained on their own outcome. "
        "Only current customers (not yet churned) are listed."
    )

with tab_plays:
    plays = pd.DataFrame(s["by_action"])
    if not plays.empty:
        left, right = st.columns(2)
        fig = px.pie(
            plays,
            names="action",
            values="customers",
            hole=0.5,
            title="Customers per recommended play",
        )
        left.plotly_chart(fig, width="stretch")
        fig = px.bar(
            plays,
            x="action",
            y="revenue_at_risk",
            title="Monthly revenue at risk per play",
            labels={"revenue_at_risk": "USD", "action": ""},
        )
        fig.update_traces(marker_color="#4f46e5")
        right.plotly_chart(fig, width="stretch")
    st.markdown(
        f"**Expected net value of contacting the {s['worth_contacting']:,} customers worth it:** "
        f"{money(s['expected_net_value_of_campaign'])} {badge('estimate')}"
    )
    st.caption(
        "Assumptions (edit in Data → Datasets & Assumptions): "
        + ", ".join(f"{k} = {v:g}" for k, v in actions["assumptions_used"].items())
    )
    for note in actions["notes"]:
        st.caption(f"ℹ️ {note}")

with tab_sim:
    fields = {f["name"]: f for f in model["input_schema"]}
    with st.form("churn_form"):
        cols = st.columns(4)
        values = {}
        for i, (name, f) in enumerate(fields.items()):
            col = cols[i % 4]
            if f["type"] == "category":
                options = f["options"]
                default = options.index("Month-to-month") if "Month-to-month" in options else 0
                values[name] = col.selectbox(f["label"], options, index=default)
            else:
                values[name] = col.number_input(
                    f["label"], min_value=0.0, value=float(round(f["max"] / 4, 1))
                )
        submitted = st.form_submit_button("Predict churn risk", type="primary")
    if submitted:
        try:
            res = post("/api/v1/scoring/churn/score", json={"rows": [values]})["results"][0]
        except APIError as exc:
            show_error(exc)
            st.stop()
        act = res["recommended_action"]
        c = st.columns(3)
        metric(c[0], "Churn risk", pct(res["probability"]), "model")
        metric(c[1], "Recommended play", act["action"], "model")
        metric(
            c[2],
            "Risk if accepted",
            pct(act["risk_after"]),
            "model",
            "Association in historical data, not a proven effect",
        )
        st.dataframe(pd.DataFrame(res["reasons"]), hide_index=True, width="stretch")

with tab_model:
    lift = pd.DataFrame(m["lift_by_decile"])
    fig = px.bar(
        lift,
        x="decile",
        y="rate",
        title=f"Actual churn rate by risk decile · {badge('model')}",
        labels={"decile": "Risk decile (10 = highest)", "rate": "Churn rate"},
    )
    fig.add_hline(y=m["base_rate"], line_dash="dot", annotation_text="average")
    fig.update_yaxes(tickformat=".0%")
    fig.update_traces(marker_color="#dc2626")
    st.plotly_chart(fig, width="stretch")
    cal = pd.DataFrame(m["calibration"])
    fig = px.line(
        cal, x="predicted", y="actual", markers=True, title="Calibration: predicted vs actual churn"
    )
    fig.add_scatter(
        x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dot", "color": "#94a3b8"}, name="Perfect"
    )
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
