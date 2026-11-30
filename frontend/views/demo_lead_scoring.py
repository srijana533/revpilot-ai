"""Module 3: lead scoring (demo data)."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from revpilot.ui.common import APIError, get, pct, post, require_data, setup_page, show_error

setup_page(
    "Lead Scoring",
    "🎯",
    "Every lead gets a 0-100 score (its percentile among past leads), a conversion "
    "probability, a grade and the reasons behind it.",
)
st.info(
    "This page uses synthetic demo data. "
    "For lead scoring on real X Education data, open **Analyse → Lead Scoring**.",
    icon="ℹ️",
)
require_data()

CHANNELS = ["Paid Search", "Paid Social", "Organic/SEO", "Outbound", "Referral", "Events"]
INDUSTRIES = [
    "Software",
    "Fintech",
    "Marketing Agency",
    "E-commerce",
    "Healthcare",
    "Education",
    "Manufacturing",
    "Logistics",
]
REGIONS = ["NA", "EMEA", "APAC", "LATAM"]
GRADE_COLORS = {"A": "🟢", "B": "🟡", "C": "🟠", "D": "🔴"}

try:
    model = get("/api/v1/leads/model")
except APIError as exc:
    show_error(exc)
    if exc.status == 503 and st.button("Train the model now", type="primary"):
        with st.spinner("Training..."):
            post("/api/v1/leads/model/retrain", timeout=180)
        st.rerun()
    st.stop()


def reasons_chart(reasons: list[dict], title: str = "Why this score") -> go.Figure:
    df = pd.DataFrame(reasons).iloc[::-1]
    df["text"] = df.apply(lambda r: f"{r['label']}: {r['value']}", axis=1)
    fig = go.Figure(
        go.Bar(
            x=df["impact"],
            y=df["text"],
            orientation="h",
            marker_color=["#2e7d32" if v > 0 else "#c62828" for v in df["impact"]],
            text=[f"{v:+.1f} pts" for v in df["impact"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        height=60 + 45 * len(df),
        margin={"l": 10, "r": 40, "t": 40, "b": 10},
        xaxis_title="Effect on conversion probability (percentage points)",
    )
    return fig


def show_lead(lead: dict) -> None:
    a, b, c = st.columns(3)
    a.metric("Lead score", f"{lead['score']:.0f} / 100")
    b.metric("Grade", f"{GRADE_COLORS[lead['grade']]} {lead['grade']}")
    c.metric(
        "Conversion probability",
        pct(lead["conversion_probability"]),
        f"{(lead['conversion_probability'] - model['baseline_probability']) * 100:+.1f} pts vs average",
    )
    st.plotly_chart(reasons_chart(lead["reasons"]), width="stretch")


pipeline_tab, single_tab, batch_tab, model_tab = st.tabs(
    ["📋 Open pipeline", "✏️ Score a lead", "📁 Batch score CSV", "📈 Model performance"]
)

with pipeline_tab:
    f1, f2, f3 = st.columns(3)
    channel = f1.selectbox("Channel", ["All", *CHANNELS])
    min_score = f2.slider("Minimum score", 0, 100, 0, 5)
    limit = f3.selectbox("Show top", [25, 50, 100, 250, 500], index=2)
    try:
        data = get(
            "/api/v1/leads/open",
            limit=limit,
            min_score=min_score,
            channel=None if channel == "All" else channel,
        )
    except APIError as exc:
        show_error(exc)
        st.stop()

    leads = data["leads"]
    if not leads:
        st.info("No open leads match these filters.")
    else:
        df = pd.DataFrame(leads)
        grade_counts = df["grade"].value_counts()
        cols = st.columns(4)
        for col, g in zip(cols, "ABCD", strict=True):
            col.metric(f"{GRADE_COLORS[g]} Grade {g}", int(grade_counts.get(g, 0)))
        st.caption(
            "Open pipeline = leads from the last 90 days that haven't converted yet. "
            "Click a row to see why it scored that way."
        )
        table = df.assign(
            top_reason=df["reasons"].map(lambda r: f"{r[0]['label']} ({r[0]['impact']:+.1f})")
        )
        selection = st.dataframe(
            table[
                [
                    "company_name",
                    "score",
                    "grade",
                    "conversion_probability",
                    "industry",
                    "size_band",
                    "channel",
                    "created_on",
                    "top_reason",
                ]
            ],
            hide_index=True,
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "company_name": "Company",
                "score": st.column_config.ProgressColumn(
                    "Score", min_value=0, max_value=100, format="%.0f"
                ),
                "conversion_probability": st.column_config.NumberColumn(
                    "P(convert)", format="percent"
                ),
                "size_band": "Employees",
                "created_on": "Created",
                "top_reason": "Biggest factor",
            },
        )
        rows = selection.selection.rows if selection else []
        chosen = leads[rows[0]] if rows else leads[0]
        st.markdown(f"#### {chosen['company_name']}")
        show_lead(chosen)
        st.download_button(
            "⬇️ Download scored pipeline (CSV)",
            table.drop(columns=["reasons"]).to_csv(index=False).encode(),
            "scored_pipeline.csv",
            "text/csv",
        )

with single_tab:
    with st.form("lead_form"):
        a, b, c = st.columns(3)
        name = a.text_input("Company name", "Acme Corp")
        industry = b.selectbox("Industry", INDUSTRIES)
        region = c.selectbox("Region", REGIONS)
        employees = a.number_input("Employees", 1, 1_000_000, 120)
        revenue = b.number_input("Annual revenue (USD)", 0, 10**12, 25_000_000, step=1_000_000)
        lead_channel = c.selectbox("Acquisition channel", CHANNELS)
        visits = a.number_input("Website visits", 0, 100_000, 8)
        opens = b.number_input("Email opens", 0, 100_000, 4)
        downloads = c.number_input("Content downloads", 0, 10_000, 1)
        demo = a.checkbox("Requested a demo")
        trial = b.checkbox("Started a trial")
        go_score = st.form_submit_button("Score lead", type="primary")
    if go_score:
        payload = {
            "company_name": name,
            "industry": industry,
            "region": region,
            "employee_count": employees,
            "annual_revenue_usd": revenue,
            "channel": lead_channel,
            "website_visits": visits,
            "email_opens": opens,
            "content_downloads": downloads,
            "demo_requested": demo,
            "trial_started": trial,
        }
        try:
            show_lead(post("/api/v1/leads/score", json={"leads": [payload]})["leads"][0])
        except APIError as exc:
            show_error(exc)

with batch_tab:
    template = pd.DataFrame(
        [
            {
                "company_name": "Example Ltd",
                "industry": "Software",
                "employee_count": 80,
                "annual_revenue_usd": 12_000_000,
                "region": "EMEA",
                "channel": "Paid Search",
                "website_visits": 6,
                "email_opens": 3,
                "content_downloads": 1,
                "demo_requested": False,
                "trial_started": False,
            }
        ]
    )
    st.download_button(
        "⬇️ Download CSV template", template.to_csv(index=False).encode(), "leads_template.csv"
    )
    st.caption(
        f"Allowed channels: {', '.join(CHANNELS)}. Regions: {', '.join(REGIONS)}. Up to 5,000 rows."
    )
    upload = st.file_uploader("Leads CSV", type=["csv"], key="batch")
    if upload is not None:
        try:
            raw = pd.read_csv(upload)
        except Exception as exc:  # show any parse error to the user
            st.error(f"Could not read the CSV: {exc}")
            st.stop()
        if len(raw) > 5_000:
            st.error("Please upload at most 5,000 rows.")
            st.stop()
        missing = [c for c in template.columns if c not in raw.columns and c != "company_name"]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
            st.stop()
        records = raw.where(raw.notna(), None).to_dict("records")
        scored: list[dict] = []
        try:
            with st.spinner("Scoring..."):
                for start in range(0, len(records), 1_000):
                    scored += post(
                        "/api/v1/leads/score", json={"leads": records[start : start + 1_000]}
                    )["leads"]
        except APIError as exc:
            show_error(exc)
            st.stop()
        out = raw.assign(
            score=[s["score"] for s in scored],
            grade=[s["grade"] for s in scored],
            conversion_probability=[s["conversion_probability"] for s in scored],
            top_reasons=[
                "; ".join(f"{r['label']} {r['impact']:+.1f}" for r in s["reasons"][:3])
                for s in scored
            ],
        ).sort_values("score", ascending=False)
        st.dataframe(out, hide_index=True, width="stretch")
        st.download_button(
            "⬇️ Download scores", out.to_csv(index=False).encode(), "lead_scores.csv", "text/csv"
        )

with model_tab:
    m = model["metrics"]
    cols = st.columns(5)
    cols[0].metric("ROC AUC", f"{m['roc_auc']:.3f}", help="0.5 = random, 1.0 = perfect ranking")
    cols[1].metric("PR AUC", f"{m['pr_auc']:.3f}", help=f"Base rate is {m['test_base_rate']:.1%}")
    cols[2].metric(
        "Top-10% lift",
        f"{m['top_decile_lift']:.1f}x",
        help="Conversion rate of the top-scored 10% vs average",
    )
    cols[3].metric(
        "Brier score", f"{m['brier_score']:.3f}", help="Calibration error; lower is better"
    )
    cols[4].metric(
        "Benchmark AUC", f"{m['benchmark_roc_auc']:.3f}", help="Gradient boosting, for comparison"
    )
    st.caption(
        f"Logistic regression trained on {m['training_leads']:,} leads "
        f"({m['train_period'][0]} to {m['train_period'][1]}), tested on the next "
        f"{m['test_leads']:,} leads ({m['test_period'][0]} to {m['test_period'][1]}). "
        f"A lead counts as converted if it bought within {m['conversion_window_days']} days. "
        f"Trained {model['trained_at'][:16].replace('T', ' ')} UTC."
    )

    left, right = st.columns(2)
    lift = pd.DataFrame(m["lift_by_decile"])
    fig = px.bar(
        lift,
        x="decile",
        y="conversion_rate",
        title="Conversion rate by score decile (test set)",
        labels={"decile": "Score decile (10 = best)", "conversion_rate": "Conversion rate"},
    )
    fig.add_hline(y=m["test_base_rate"], line_dash="dot", annotation_text="average")
    fig.update_yaxes(tickformat=".0%")
    left.plotly_chart(fig, width="stretch")

    coef = pd.DataFrame(model["top_coefficients"]).iloc[::-1]
    fig = px.bar(
        coef,
        x="coefficient",
        y="column",
        orientation="h",
        title="Strongest signals (log-odds)",
        color=coef["coefficient"] > 0,
        color_discrete_map={True: "#2e7d32", False: "#c62828"},
    )
    fig.update_layout(showlegend=False, yaxis_title="", height=480)
    right.plotly_chart(fig, width="stretch")

    st.info(
        "Why logistic regression? Its scores break down exactly into per-feature reasons that "
        "sales reps can act on. In this data it also beats the gradient-boosting benchmark."
        if m["roc_auc"] >= m["benchmark_roc_auc"]
        else "Logistic regression is used for explainability; the benchmark shows the accuracy trade-off."
    )
    if st.button("🔄 Retrain on latest data"):
        with st.spinner("Retraining..."):
            try:
                post("/api/v1/leads/model/retrain", timeout=180)
                st.success("Model retrained.")
                st.rerun()
            except APIError as exc:
                show_error(exc)
