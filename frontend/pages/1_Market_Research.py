"""Module 1: AI market research."""

import pandas as pd
import streamlit as st

from revpilot.ui.common import AI_TIMEOUT, APIError, get, post, request, setup_page, show_error

setup_page(
    "AI Market Research",
    "🔎",
    "Competitors, pricing, positioning, target industries and segments, researched live "
    "with Gemini and Google Search.",
)

try:
    status = get("/api/v1/ai/status")
except APIError as exc:
    show_error(exc)
    st.stop()

if not status["configured"]:
    st.warning(
        "AI features are off because no Gemini API key is set. Add `GEMINI_API_KEY` to "
        "`.env` and restart the API. A free key is available at "
        "https://aistudio.google.com/apikey. Saved reports are still viewable below."
    )


def render(report: dict) -> None:
    r = report["output"]
    meta = [f"Model: `{report['model']}`"]
    meta.append("🌐 Grounded in Google Search" if report["grounded"] else "⚠️ Not web-grounded")
    if report.get("cached"):
        meta.append("served from cache")
    if report.get("input_tokens"):
        meta.append(f"{report['input_tokens']:,} in / {report['output_tokens']:,} out tokens")
    if report.get("latency_ms"):
        meta.append(f"{report['latency_ms'] / 1000:.1f}s")
    st.caption(" · ".join(meta))
    for warning in report.get("warnings", []):
        st.warning(warning)

    st.subheader(f"Market research: {report['title']}")
    st.write(r["product_summary"])

    left, right = st.columns([2, 1])
    left.markdown("**Market overview**")
    left.write(r["market_overview"])
    right.markdown("**Market size**")
    right.info(r["market_size_estimate"])

    st.subheader("Competitors")
    competitors = pd.DataFrame(r["competitors"])
    st.dataframe(
        competitors[["name", "pricing_model", "price_points", "target_customers", "positioning"]],
        hide_index=True,
        width="stretch",
        column_config={
            "name": "Competitor",
            "pricing_model": "Pricing model",
            "price_points": "Prices",
            "target_customers": "Targets",
            "positioning": "Positioning",
        },
    )
    for c in r["competitors"]:
        with st.expander(f"{c['name']}: strengths and weaknesses"):
            if c["website"]:
                st.markdown(f"[{c['website']}]({c['website']})")
            st.write(c["description"])
            a, b = st.columns(2)
            a.markdown("**Strengths**\n" + "\n".join(f"- {s}" for s in c["strengths"]))
            b.markdown("**Weaknesses**\n" + "\n".join(f"- {w}" for w in c["weaknesses"]))

    st.subheader("Pricing landscape")
    st.write(r["pricing_landscape"])

    a, b = st.columns(2)
    with a:
        st.subheader("Target industries")
        fit_icon = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}
        for i in r["target_industries"]:
            st.markdown(
                f"{fit_icon.get(i['fit'], '')} **{i['industry']}** ({i['fit']} fit): {i['rationale']}"
            )
    with b:
        st.subheader("Customer segments")
        for s in r["customer_segments"]:
            with st.expander(s["name"]):
                st.write(s["description"])
                st.markdown("**Pain points**\n" + "\n".join(f"- {p}" for p in s["pain_points"]))
                st.markdown(
                    "**Buying triggers**\n" + "\n".join(f"- {t}" for t in s["buying_triggers"])
                )

    a, b, c = st.columns(3)
    a.markdown("**Opportunities**\n" + "\n".join(f"- {o}" for o in r["opportunities"]))
    b.markdown("**Risks**\n" + "\n".join(f"- {x}" for x in r["risks"]))
    c.markdown("**Key takeaways**\n" + "\n".join(f"- {k}" for k in r["key_takeaways"]))

    if report["sources"]:
        with st.expander(f"Sources ({len(report['sources'])})"):
            for s in report["sources"]:
                st.markdown(f"- [{s['title']}]({s['url']})")

    d1, d2, _ = st.columns([1, 1, 4])
    for col, fmt, mime, label in (
        (d1, "md", "text/markdown", "⬇️ Markdown"),
        (d2, "pdf", "application/pdf", "⬇️ PDF"),
    ):
        try:
            response = request(
                "GET", f"/api/v1/ai/reports/{report['id']}/export", params={"format": fmt}
            )
            col.download_button(
                label, response.content, f"market-research-{report['id']}.{fmt}", mime
            )
        except APIError as exc:
            col.caption(f"Export failed: {exc}")


with st.form("research_form"):
    product = st.text_input(
        "Product or company name", placeholder="e.g. Notion, or your product's name"
    )
    description = st.text_area(
        "Short description (optional, recommended for new products)",
        placeholder="An AI meeting assistant that turns calls into action items for remote teams.",
    )
    c1, c2 = st.columns([2, 1])
    market = c1.text_input("Market", value="Global")
    refresh = c2.checkbox("Ignore cached result", help="Reports are cached for 24 hours")
    submitted = st.form_submit_button(
        "Run research", type="primary", disabled=not status["configured"]
    )

if submitted:
    if len(product.strip()) < 2:
        st.error("Enter a product or company name.")
    else:
        with st.spinner("Researching competitors and pricing (this can take 30-90 seconds)..."):
            try:
                st.session_state["research"] = post(
                    "/api/v1/ai/market-research",
                    timeout=AI_TIMEOUT,
                    json={"product": product, "description": description, "market": market},
                    params={"refresh": refresh},
                )
            except APIError as exc:
                show_error(exc)

with st.sidebar:
    st.subheader("Saved reports")
    try:
        history = get("/api/v1/ai/reports", kind="market_research", limit=20)
    except APIError:
        history = []
    if not history:
        st.caption("No reports yet.")
    for item in history:
        if st.button(f"{item['title']} · {item['created_at'][:10]}", key=f"r{item['id']}"):
            st.session_state["research"] = get(f"/api/v1/ai/reports/{item['id']}")

if "research" in st.session_state:
    st.divider()
    render(st.session_state["research"])
