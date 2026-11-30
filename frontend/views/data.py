"""Datasets & Assumptions: provenance, data quality, and the editable inputs behind estimates."""

import pandas as pd
import streamlit as st

from revpilot.ui.common import APIError, badge, datasets, header, request, show_error

header(
    "Datasets & Assumptions",
    "🗄️",
    "Where every number comes from, known data issues, and the assumptions behind CAC, LTV and ROI. "
    "Change an assumption here and every page updates.",
)

rows = datasets()
summary = pd.DataFrame(
    [
        {
            "dataset": d["title"],
            "type": "Real" if d["kind"] == "real" else "Synthetic",
            "used for": ", ".join(d["modules"]),
            "currency": d["currency"],
            "rows": sum(d["rows"].values()),
            "license": d["license"],
        }
        for d in rows
    ]
)
st.dataframe(summary, hide_index=True, width="stretch")

for d in rows:
    kind = "📊 Real data" if d["kind"] == "real" else "🧪 Synthetic demo"
    with st.expander(f"{kind} · {d['title']} ({d['currency']})", expanded=d["key"] == "olist"):
        st.write(d.get("description", ""))
        meta = []
        if d.get("source_url"):
            meta.append(f"[Source on Kaggle]({d['source_url']})")
        meta.append(f"License: {d['license']}")
        if d.get("loaded_at"):
            meta.append(f"Loaded {d['loaded_at'][:16].replace('T', ' ')} UTC")
        st.caption(" · ".join(meta))
        st.markdown("**Rows loaded:** " + ", ".join(f"{k} {v:,}" for k, v in d["rows"].items()))
        if d["quality_notes"]:
            st.markdown("**Data quality notes**")
            for note in d["quality_notes"]:
                st.markdown(f"- {note}")

        if not d["assumptions"]:
            st.caption("No estimation assumptions for this dataset.")
            continue
        st.markdown(
            f"**Assumptions** {badge('assumption')}: not in the data; they drive every "
            f"{badge('estimate')} number for this dataset."
        )
        with st.form(f"assume_{d['key']}"):
            changed = {}
            cols = st.columns(3)
            for i, a in enumerate(d["assumptions"]):
                fmt = "%.2f" if a["unit"] == "ratio" else "%.0f"
                step = 0.01 if a["unit"] == "ratio" else 1.0 if a["unit"] == "months" else 10.0
                label = a["label"] + ("" if a["is_default"] else " ✏️")
                unit = d["currency"] if a["unit"] == "currency" else a["unit"]
                value = cols[i % 3].number_input(
                    f"{label} ({unit})",
                    min_value=float(a["minimum"]),
                    max_value=float(a["maximum"]),
                    value=float(a["value"]),
                    step=step,
                    format=fmt,
                    help=a["description"] + f" Default: {a['default']:g}.",
                )
                if abs(value - a["value"]) > 1e-9:
                    changed[a["key"]] = value
            save, reset = st.columns([1, 5])
            do_save = save.form_submit_button("Save", type="primary")
            do_reset = reset.form_submit_button("Restore defaults")
        if do_save:
            if not changed:
                st.info("Nothing changed.")
            else:
                try:
                    request("PUT", f"/api/v1/datasets/{d['key']}/assumptions", json=changed)
                    st.cache_data.clear()
                    st.success(
                        f"Saved {len(changed)} assumption(s). All pages now use the new values."
                    )
                    st.rerun()
                except APIError as exc:
                    show_error(exc)
        if do_reset:
            try:
                request("DELETE", f"/api/v1/datasets/{d['key']}/assumptions")
                st.cache_data.clear()
                st.rerun()
            except APIError as exc:
                show_error(exc)

st.divider()
st.markdown(
    "**Legend** · 🟢 Actual: counted from the data · 🟡 Assumption: set here · 🟠 Estimate: data + assumptions · "
    "🔵 Projection: forward-looking · 🟣 Model: machine-learning prediction · 🤖 AI suggestion: written by AI"
)
