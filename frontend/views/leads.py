"""Lead scoring on real X Education data."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from revpilot.ui.common import (
    APIError,
    badge,
    cached_get,
    data_banner,
    datasets,
    header,
    metric,
    pct,
    post,
    show_error,
)

header(
    "Lead Scoring",
    "📇",
    "Which leads will convert, and why. Trained and validated on 9,240 real X Education leads.",
)
ds = next((d for d in datasets("leads") if d["key"] == "xeducation"), None)
if ds is None:
    st.warning(
        "X Education isn't loaded. Run `revpilot-ingest xeducation`. "
        "(The synthetic version is under Synthetic demo → Demo Lead Scoring.)"
    )
    st.stop()
data_banner(ds)

try:
    model = cached_get("/api/v1/scoring/leads/model")
except APIError as exc:
    show_error(exc)
    st.stop()
m = model["metrics"]

c = st.columns(5)
metric(
    c[0],
    "ROC AUC",
    f"{m['roc_auc']:.3f}",
    "model",
    "0.5 = random, 1.0 = perfect ranking. Out-of-fold.",
)
metric(
    c[1],
    "Top 10% convert at",
    pct(m["top_decile_rate"]),
    "model",
    f"Average is {pct(m['base_rate'])}",
)
metric(c[2], "Lift in top 10%", f"{m['top_decile_lift']:.1f}x", "model")
metric(c[3], "Calibration (Brier)", f"{m['brier_score']:.3f}", "model", "Lower is better")
metric(
    c[4],
    "Benchmark AUC",
    f"{m['benchmark_roc_auc']:.3f}",
    "model",
    "Gradient boosting, for comparison",
)
st.caption(
    f"Logistic regression with spline terms · {m['validation']} on {m['rows']:,} leads · trained "
    f"{model['trained_at'][:16].replace('T', ' ')} UTC. Sales-recorded columns (Tags, Lead Quality, "
    "Last Activity) are excluded: they're filled in after contact and would leak the outcome."
)

tab_pipe, tab_new, tab_perf = st.tabs(["📋 Open leads", "✏️ Score a lead", "📈 Model performance"])

with tab_pipe:
    a, b = st.columns([1, 3])
    grades = a.multiselect("Grades", ["A", "B", "C", "D"], default=["A", "B"])
    limit = a.selectbox("Show", [25, 100, 500], index=1)
    try:
        ents = cached_get(
            "/api/v1/scoring/leads/entities",
            tuple([("limit", limit)] + [("grades", g) for g in grades]),
        )
    except APIError as exc:
        show_error(exc)
        st.stop()
    counts = ents["grade_counts"]
    b.markdown(" ".join(f"**{g}**: {counts.get(g, 0):,}" for g in "ABCD") + " open leads by grade")
    rows = pd.DataFrame(
        [
            {
                "lead": i["label"],
                "probability": i["probability"],
                "score": i["score"],
                "grade": i["grade"],
                "source": i["attributes"].get("lead_source"),
                "origin": i["attributes"].get("lead_origin"),
                "occupation": i["attributes"].get("occupation"),
                "top_reason": next(
                    (f"{r['label']}: {r['value']} ({r['impact']:+.1f})" for r in i["reasons"]), ""
                ),
            }
            for i in ents["items"]
        ]
    )
    sel = st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=380,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "probability": st.column_config.ProgressColumn(
                "🟣 P(enrol)", min_value=0, max_value=1, format="percent"
            ),
            "score": st.column_config.NumberColumn("Score", format="%.0f"),
            "top_reason": "Biggest factor",
        },
    )
    if ents["items"]:
        chosen = (
            ents["items"][sel.selection.rows[0]] if sel and sel.selection.rows else ents["items"][0]
        )
        reasons = pd.DataFrame(chosen["reasons"]).iloc[::-1]
        reasons["text"] = reasons["label"] + ": " + reasons["value"].astype(str)
        fig = go.Figure(
            go.Bar(
                x=reasons["impact"],
                y=reasons["text"],
                orientation="h",
                marker_color=["#16a34a" if v > 0 else "#dc2626" for v in reasons["impact"]],
                text=[f"{v:+.1f} pts" for v in reasons["impact"]],
                textposition="outside",
            )
        )
        fig.update_layout(
            title=f"Why lead {chosen['label']} scores {chosen['score']:.0f} ({pct(chosen['probability'])})",
            height=80 + 45 * len(reasons),
            xaxis_title="Effect vs average lead (percentage points)",
        )
        st.plotly_chart(fig, width="stretch")
    st.caption(
        "ℹ️ The dataset has no dates, so 'open' means not yet enrolled; some may be old leads."
    )

with tab_new:
    fields = model["input_schema"]
    with st.form("lead_form"):
        cols = st.columns(3)
        values = {}
        for i, f in enumerate(fields):
            col = cols[i % 3]
            if f["type"] == "category":
                values[f["name"]] = col.selectbox(f["label"], f["options"])
            elif f["type"] == "number":
                values[f["name"]] = col.number_input(
                    f["label"],
                    min_value=0.0,
                    max_value=float(max(f["max"], 1)) * 3,
                    value=float(min(f["max"], 3)),
                )
            else:
                values[f["name"]] = col.checkbox(f["label"])
        submitted = st.form_submit_button("Score lead", type="primary")
    if submitted:
        try:
            res = post("/api/v1/scoring/leads/score", json={"rows": [values]})["results"][0]
        except APIError as exc:
            show_error(exc)
            st.stop()
        c = st.columns(3)
        metric(c[0], "Enrolment probability", pct(res["probability"]), "model")
        metric(c[1], "Score (percentile)", f"{res['score']:.0f} / 100", "model")
        metric(c[2], "Grade", res["grade"], "model")
        st.dataframe(pd.DataFrame(res["reasons"]), hide_index=True, width="stretch")

with tab_perf:
    left, right = st.columns(2)
    lift = pd.DataFrame(m["lift_by_decile"])
    fig = px.bar(
        lift,
        x="decile",
        y="rate",
        title=f"Enrolment rate by score decile · {badge('model')}",
        labels={"decile": "Score decile (10 = best)", "rate": "Enrolment rate"},
    )
    fig.add_hline(y=m["base_rate"], line_dash="dot", annotation_text="average")
    fig.update_yaxes(tickformat=".0%")
    fig.update_traces(marker_color="#4f46e5")
    left.plotly_chart(fig, width="stretch")
    gains = pd.DataFrame(m["gains"])
    fig = go.Figure()
    fig.add_scatter(
        x=gains["share_contacted"],
        y=gains["share_captured"],
        name="Model",
        line={"color": "#4f46e5", "width": 3},
    )
    fig.add_scatter(x=[0, 1], y=[0, 1], name="Random", line={"dash": "dot", "color": "#94a3b8"})
    fig.update_layout(
        title="Share of enrolments captured by calling the top x% of leads",
        xaxis={"tickformat": ".0%", "title": "Leads contacted"},
        yaxis={"tickformat": ".0%", "title": "Enrolments captured"},
    )
    right.plotly_chart(fig, width="stretch")
    at30 = next(
        (g["share_captured"] for g in m["gains"] if abs(g["share_contacted"] - 0.3) < 1e-6), None
    )
    if at30:
        st.success(
            f"Calling the top 30% of leads by score reaches {pct(at30)} of all enrolments "
            "(out-of-fold, so this is what you'd expect on new leads)."
        )
    coef = pd.DataFrame(model["top_coefficients"]).iloc[::-1]
    fig = px.bar(
        coef,
        x="coefficient",
        y="column",
        orientation="h",
        color=coef["coefficient"] > 0,
        color_discrete_map={True: "#16a34a", False: "#dc2626"},
        title="Strongest signals (log-odds)",
    )
    fig.update_layout(showlegend=False, yaxis_title="", height=520)
    st.plotly_chart(fig, width="stretch")
