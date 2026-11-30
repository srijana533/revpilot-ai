"""Action Centre: the ranked list of what to do this week."""

import pandas as pd
import streamlit as st

from revpilot.ui.common import APIError, badge, cached_get, header, metric, money, pct, show_error

header(
    "Action Centre",
    "⚡",
    "Ranked actions from every model: which leads to call, which customers to save and how, and where "
    "the budget should go.",
)

try:
    data = cached_get("/api/v1/decisions/actions", (("limit", 500),))
except APIError as exc:
    show_error(exc)
    st.stop()
sections = data["sections"]
if not sections:
    st.info(
        "No scored leads or customers yet. Load real data with `revpilot-ingest xeducation telco`."
    )
    st.stop()

churn, leads = sections.get("churn"), sections.get("leads")

st.subheader("This week")
c = st.columns(4)
if churn:
    s = churn["summary"]
    metric(
        c[0],
        "Customers worth a retention offer",
        f"{s['worth_contacting']:,}",
        "model",
        "Expected value of saving them exceeds the offer cost",
    )
    metric(
        c[1],
        "Monthly revenue at risk",
        money(s["monthly_revenue_at_risk"], currency=churn["currency"]),
        "model",
        "Sum of churn probability × monthly charges over current customers",
    )
    metric(
        c[2],
        "Expected net value of the campaign",
        money(s["expected_net_value_of_campaign"], currency=churn["currency"]),
        "estimate",
        "Uses the save-rate, offer-cost, retained-months and margin assumptions",
    )
if leads:
    s = leads["summary"]
    metric(
        c[3],
        "Leads to call now (grade A/B)",
        f"{s['call_now']:,}",
        "model",
        f"Expected about {s['expected_enrolments_from_calls']:.0f} enrolments",
    )

tab_names = (
    (["🛟 Save customers"] if churn else []) + (["📞 Call leads"] if leads else []) + ["🎯 Budget"]
)
tabs = dict(zip(tab_names, st.tabs(tab_names), strict=True))

if churn:
    with tabs["🛟 Save customers"]:
        st.caption(
            f"Telco customers · {badge('model')} churn probability (out-of-fold) · "
            f"{badge('estimate')} net value = {churn['value_basis']}"
        )
        by_action = pd.DataFrame(churn["summary"]["by_action"])
        if not by_action.empty:
            st.markdown("**Recommended retention plays**")
            st.dataframe(
                by_action,
                hide_index=True,
                width="stretch",
                column_config={
                    "action": "Play",
                    "customers": "Customers",
                    "revenue_at_risk": st.column_config.NumberColumn(
                        "Monthly revenue at risk", format="$%,.0f"
                    ),
                },
            )
        only_save = st.toggle("Only customers worth contacting", value=True)
        items = [i for i in churn["items"] if not only_save or i["action_type"] == "save"]
        rows = pd.DataFrame(
            [
                {
                    "customer": i["label"],
                    "risk": i["probability"],
                    "band": i["risk_band"],
                    "risk_after": i["risk_after_action"],
                    "action": i["action"],
                    "monthly": i["monthly_value"],
                    "net_value": i["expected_net_value"],
                    "why": "; ".join(i["why"]),
                    "contract": i["attributes"].get("contract"),
                    "tenure": i["attributes"].get("tenure_months"),
                }
                for i in items
            ]
        )
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            height=420,
            column_config={
                "risk": st.column_config.ProgressColumn(
                    "🟣 Churn risk", min_value=0, max_value=1, format="percent"
                ),
                "band": "Band",
                "risk_after": st.column_config.NumberColumn(
                    "🟣 Risk after play",
                    format="percent",
                    help="Model estimate if the play is accepted (association, not proven effect)",
                ),
                "action": "Recommended play",
                "monthly": st.column_config.NumberColumn("🟢 Monthly charges", format="$%.2f"),
                "net_value": st.column_config.NumberColumn(
                    "🟠 Expected net value", format="$%,.0f"
                ),
                "why": "Top risk factors",
                "tenure": "Tenure (months)",
            },
        )
        st.download_button(
            "⬇️ Save list (CSV)", rows.to_csv(index=False).encode(), "retention_list.csv", "text/csv"
        )
        for note in churn["notes"]:
            st.caption(f"ℹ️ {note}")

if leads:
    with tabs["📞 Call leads"]:
        st.caption(
            f"X Education leads not yet enrolled · {badge('model')} enrolment probability (out-of-fold)"
        )
        grades = st.multiselect("Grades", ["A", "B", "C", "D"], default=["A", "B"])
        rows = pd.DataFrame(
            [
                {
                    "lead": i["label"],
                    "probability": i["probability"],
                    "grade": i["grade"],
                    "action": i["action"],
                    "why": "; ".join(i["why"]),
                    "source": i["attributes"].get("lead_source"),
                    "occupation": i["attributes"].get("occupation"),
                }
                for i in leads["items"]
                if i["grade"] in grades
            ]
        )
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            height=420,
            column_config={
                "lead": "Lead #",
                "probability": st.column_config.ProgressColumn(
                    "🟣 P(enrol)", min_value=0, max_value=1, format="percent"
                ),
                "why": "Why it scores high",
            },
        )
        st.download_button(
            "⬇️ Call list (CSV)", rows.to_csv(index=False).encode(), "call_list.csv", "text/csv"
        )
        for note in leads["notes"]:
            st.caption(f"ℹ️ {note}")

with tabs["🎯 Budget"]:
    try:
        econ = cached_get("/api/v1/marketing/performance", (("dataset", "olist"),))
        ch = pd.DataFrame(econ["channels"])
        ch = ch[(ch["leads"] >= 50) & ~ch["channel"].isin(["unknown", "other"])]
        best = ch.sort_values("ltv_to_cac", ascending=False).head(3)
        worst = ch.sort_values("ltv_to_cac").head(2)
        st.markdown(
            "**Olist channels** " + badge("estimate") + " (LTV:CAC uses cost-per-lead assumptions)"
        )
        for _, r in best.iterrows():
            st.markdown(
                f"- ⬆️ **{r['channel']}**: LTV:CAC {r['ltv_to_cac']:.2f}x, converts {pct(r['conversion_rate'])}"
            )
        for _, r in worst.iterrows():
            st.markdown(
                f"- ⬇️ **{r['channel']}**: LTV:CAC {r['ltv_to_cac']:.2f}x; breaks even below "
                f"{money(r['breakeven_cpl'], currency='BRL')} per lead"
            )
    except APIError:
        st.caption("Load the Olist dataset to see channel actions.")
    st.page_link("views/budget.py", label="Optimise the budget split", icon="🎯")
    st.page_link("views/marketing.py", label="Generate a marketing plan", icon="🚀")
