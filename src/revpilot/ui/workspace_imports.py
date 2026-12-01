"""Import inspection, configurable mapping, confirmation, and history."""

import hashlib
import json

import streamlit as st

from revpilot.ui.common import APIError, show_error
from revpilot.ui.theme import page_header
from revpilot.ui.workspace_session import path, private, selected

KINDS = {
    "leads": "Leads",
    "customers": "Customers",
    "revenue": "Revenue",
    "sales": "Sales transactions",
    "marketing_spend": "Marketing expenditure",
    "campaigns": "Campaign performance",
    "subscriptions": "Subscriptions",
    "churn": "Customer churn",
    "product_usage": "Product usage",
}


def integrations_page() -> None:
    page_header(
        "Data & Integrations", "", "Upload company datasets and review provider availability."
    )
    company = selected()
    if company is None:
        st.info("Create or select a company workspace to use private imports and analytics.")
        st.page_link("views/settings.py", label="Open account settings")
        return
    try:
        uploads, providers = st.tabs(["File imports", "Connectors"])
        with uploads:
            import_panel(company)
        with providers:
            st.caption(
                "CSV and Excel imports are available. External connectors await configuration."
            )
            st.dataframe(
                [
                    {
                        "Provider": item["name"],
                        "Category": item["category"],
                        "Status": "Awaiting configuration",
                        "Last sync": "—",
                    }
                    for item in private("GET", path(company, "/integrations"))
                ],
                hide_index=True,
            )
    except APIError as exc:
        show_error(exc)


def import_panel(company: dict) -> None:
    prefix = f"company_import_{company['id']}"
    manager = company["role"] in {"owner", "admin"}
    if manager:
        kind = st.selectbox(
            "Dataset type", list(KINDS), format_func=KINDS.__getitem__, key=prefix + "_kind"
        )
        schema = private("GET", path(company, "/import-types"))[kind]
        template = private("GET", path(company, f"/imports/template/{kind}"))
        st.download_button("Download CSV template", template, f"{kind}.csv", "text/csv")
        revision = st.session_state.get(prefix + "_revision", 0)
        uploaded = st.file_uploader(
            "CSV or Excel file · 5 MB maximum",
            type=["csv", "xlsx"],
            key=f"{prefix}_file_{revision}",
        )
        flash = st.session_state.pop(prefix + "_flash", None)
        if flash:
            st.success(flash)
        if uploaded:
            data = uploaded.getvalue()
            if len(data) > 5 * 1024 * 1024:
                st.error("Choose a file no larger than 5 MB.")
            else:
                _mapping(company, kind, schema, uploaded.name, data, prefix)
    else:
        st.caption("An owner or admin can import and delete datasets.")
    st.subheader("Import history")
    history = private("GET", path(company, "/imports"))
    if not history:
        st.info("No files have been imported into this workspace.")
        return
    st.dataframe(
        [
            {
                "File": row["filename"],
                "Dataset": KINDS[row["kind"]],
                "Imported": row["imported"],
                "Rejected": row["rejected"],
                "Skipped": row["skipped"],
                "Imported at": row["created_at"],
                "Status": "Deleted" if row["deleted_at"] else "Active",
            }
            for row in history
        ],
        hide_index=True,
    )
    active = {row["id"]: row["filename"] for row in history if not row["deleted_at"]}
    if active and manager:
        with st.expander("Delete imported data"):
            item = st.selectbox(
                "Import to delete", list(active), format_func=active.__getitem__, index=None
            )
            sure = st.checkbox("Remove these rows from company analytics.")
            if st.button("Delete import", disabled=not item or not sure):
                private("DELETE", path(company, f"/imports/item/{item}"))
                st.rerun()


def _mapping(
    company: dict, kind: str, schema: list[dict], filename: str, data: bytes, prefix: str
) -> None:
    upload_id = f"{prefix}_{kind}_{hashlib.sha256(data).hexdigest()}"
    endpoint = path(company, f"/imports/{kind}")
    if st.session_state.get(prefix + "_id") != upload_id:
        with st.spinner("Inspecting columns…"):
            result = private(
                "POST", endpoint + "/inspect", params={"filename": filename}, content=data
            )
        st.session_state[prefix + "_id"] = upload_id
        st.session_state[prefix + "_inspect"] = result
        st.session_state.pop(prefix + "_preview", None)
    inspected = st.session_state[prefix + "_inspect"]
    st.caption(f"{inspected['row_count']:,} nonblank data rows detected.")
    st.dataframe(
        [dict(zip(inspected["headers"], row, strict=False)) for row in inspected["sample"]],
        hide_index=True,
    )
    choices = [None, *inspected["headers"]]
    mapped = {}
    with st.expander("Map columns", expanded=True):
        for column in schema:
            name = column["name"]
            matched = inspected["mapping"].get(name)
            source = st.selectbox(
                f"{name}{' (required)' if column['required'] else ''}",
                choices,
                format_func=lambda item: item if item is not None else "Leave unmapped",
                index=choices.index(matched),
                key=upload_id + "_" + name,
            )
            if source is not None:
                mapped[name] = source
    encoded = json.dumps(mapped, sort_keys=True)
    body = {"filename": filename, "mapping": encoded}
    if st.button("Validate and preview", type="primary"):
        with st.spinner("Validating import…"):
            result = private("POST", endpoint + "/preview", params=body, content=data)
        st.session_state[prefix + "_preview"] = (encoded, result)
    snapshot = st.session_state.get(prefix + "_preview")
    if not snapshot or snapshot[0] != encoded:
        return
    result = snapshot[1]
    st.caption(
        f"{result['accepted']:,} accepted · {result['rejected']:,} rejected · "
        f"{result['skipped']:,} duplicate"
    )
    if result["errors"]:
        st.dataframe(result["errors"], hide_index=True)
    if result["sample"]:
        st.dataframe(result["sample"], hide_index=True)
    if st.button("Confirm import", type="primary", disabled=result["accepted"] == 0):
        with st.spinner("Importing validated rows…"):
            saved = private(
                "POST",
                endpoint + "/confirm",
                content=data,
                params={**body, "token": result["preview_token"]},
            )
        st.session_state.pop(prefix + "_preview", None)
        st.session_state[prefix + "_revision"] = st.session_state.get(prefix + "_revision", 0) + 1
        st.session_state[prefix + "_flash"] = (
            f"Imported {saved['imported']:,} rows. "
            f"Rejected {saved['rejected']:,}, skipped {saved['skipped']:,}."
        )
        st.rerun()
