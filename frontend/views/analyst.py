"""AI Analyst: ask questions in plain English; answers come from RevPilot's calculations."""

import json

import streamlit as st

from revpilot.ui.common import AI_TIMEOUT, APIError, cached_get, get, header, post, show_error

header(
    "AI Analyst",
    "💬",
    "Ask about your channels, revenue, budget, churn or leads. The AI calls RevPilot's calculations and "
    "quotes only their results; every answer shows the calculations it used.",
)

try:
    status = get("/api/v1/ai/status")
    examples = cached_get("/api/v1/analyst/examples")
except APIError as exc:
    show_error(exc)
    st.stop()

if not status["configured"]:
    st.warning(
        "The AI Analyst needs a Gemini API key: set `GEMINI_API_KEY` in `.env` and restart the API "
        "(free key at https://aistudio.google.com/apikey)."
    )

history = st.session_state.setdefault("analyst_history", [])

with st.sidebar:
    st.subheader("Try asking")
    for ex in examples:
        if st.button(ex, key=f"ex_{hash(ex)}", disabled=not status["configured"]):
            st.session_state["analyst_pending"] = ex
    if history and st.button("Clear conversation"):
        history.clear()
        st.rerun()

for turn in history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant", avatar="🧭"):
        st.markdown(turn["answer"])
        calls = turn["tool_calls"]
        if calls:
            names = ", ".join(f"`{c['name']}`" for c in calls)
            with st.expander(f"📊 Calculated from {len(calls)} RevPilot call(s): {names}"):
                for c in calls:
                    st.markdown(f"**{c['name']}**(`{json.dumps(c['args'])}`)")
                    if c["error"]:
                        st.error(c["error"])
                    else:
                        st.json(c["result"], expanded=False)
        else:
            st.caption("🤖 No calculations were used for this answer; treat it as general advice.")
        st.caption(f"{turn['model']} · {turn['latency_ms'] / 1000:.1f}s")

question = st.chat_input("Ask a question about your GTM data", disabled=not status["configured"])
question = question or st.session_state.pop("analyst_pending", None)
if question:
    with st.spinner("Running calculations..."):
        try:
            history.append(
                post("/api/v1/analyst/ask", json={"question": question}, timeout=AI_TIMEOUT)
            )
        except APIError as exc:
            show_error(exc)
            st.stop()
    st.rerun()
