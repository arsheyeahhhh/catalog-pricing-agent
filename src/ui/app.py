"""Decoupled 3-tab Streamlit operator UI communicating exclusively with FastAPI over HTTP."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
HTTP_TIMEOUT_SECONDS = 60.0


def _fetch_health(base_url: str) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.get("/api/v1/health")
        response.raise_for_status()
        return response.json()


def _process_invoice(base_url: str, filename: str, content: bytes, mime_type: str) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.post(
            "/api/v1/invoices/process",
            files={"file": (filename, content, mime_type or "application/octet-stream")},
        )
        response.raise_for_status()
        return response.json()


def _fetch_review_queue(
    base_url: str,
    *,
    status: str = "pending",
    catalog_status: str | None = None,
    q: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    params: dict[str, Any] = {"status": status, "limit": limit, "offset": offset}
    if catalog_status and catalog_status != "ALL":
        params["catalog_status"] = catalog_status
    if q and q.strip():
        params["q"] = q.strip()
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.get("/api/v1/review-queue", params=params)
        response.raise_for_status()
        return response.json()


def _approve_review_item(base_url: str, item_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.post(f"/api/v1/review-queue/{item_id}/approve", json=payload)
        response.raise_for_status()
        return response.json()


def _reject_review_item(base_url: str, item_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.post(f"/api/v1/review-queue/{item_id}/reject", json=payload)
        response.raise_for_status()
        return response.json()


def _bulk_review_action(base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.post("/api/v1/review-queue/bulk-action", json=payload)
        response.raise_for_status()
        return response.json()


def _deduplicate_review_queue(base_url: str) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.post("/api/v1/review-queue/deduplicate")
        response.raise_for_status()
        return response.json()


def _archive_resolved_queue(base_url: str) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.post("/api/v1/review-queue/archive-resolved", params={"confirm": "true"})
        response.raise_for_status()
        return response.json()


def _archive_review_queue(base_url: str) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.delete("/api/v1/review-queue", params={"mode": "archive"})
        response.raise_for_status()
        return response.json()


def _fetch_csv_export(base_url: str, scope: str = "line_items") -> bytes:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.get("/api/v1/exports/csv", params={"scope": scope})
        response.raise_for_status()
        return response.content


def _fetch_xlsx_export(base_url: str, payload: dict[str, Any] | None = None) -> bytes:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        if payload is not None:
            response = client.post("/api/v1/exports/xlsx", json=payload)
        else:
            response = client.get("/api/v1/exports/xlsx")
        response.raise_for_status()
        return response.content


def _fetch_audit_log(base_url: str, fmt: str = "json") -> httpx.Response:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.get("/api/v1/audit-log", params={"format": fmt})
        response.raise_for_status()
        return response


def _clean_chart_label(raw_label: str, max_len: int = 32) -> str:
    label = " ".join(raw_label.split())
    if len(label) <= max_len:
        return label
    clipped = label[:max_len].rsplit(" ", 1)[0].strip()
    return f"{clipped or label[:max_len - 1]}…"


def main() -> None:
    st.set_page_config(
        page_title="Catalog & Pricing Intelligence Agent",
        layout="wide",
    )
    st.title("Catalog & Pricing Intelligence Agent")
    st.caption(f"Connected API: `{API_BASE_URL}`")

    with st.sidebar:
        st.header("Service Health")
        if st.button("Refresh Status", use_container_width=True):
            st.rerun()
        try:
            health = _fetch_health(API_BASE_URL)
            q_counts = health.get("queue_counts") or {}
            st.success(f"API Status: {health.get('status', 'unknown').upper()}")
            st.metric("Master Catalog SKUs", health.get("catalog_count", 0))
            st.metric("Indexed Vectors", health.get("index_count", 0))
            st.metric("Pending Review Queue", q_counts.get("pending", health.get("review_queue_count", 0)))
            c1, c2, c3 = st.columns(3)
            c1.metric("Approved", q_counts.get("approved", 0))
            c2.metric("Cataloged", q_counts.get("cataloged", 0))
            c3.metric("Rejected", q_counts.get("rejected", 0))

            telemetry = health.get("compute_telemetry") or {}
            if telemetry:
                st.divider()
                st.subheader("Compute & AI Routing")
                gpu_ok = bool(telemetry.get("gpu_available"))
                device_name = telemetry.get("device_name", "CPU")
                st.caption(
                    f"**Device:** `{device_name}` | **GPU Active:** `{'Yes' if gpu_ok else 'No'}`"
                )
                if telemetry.get("fallback_reason"):
                    st.caption(f"**Fallback Reason:** `{telemetry['fallback_reason']}`")
                stages = telemetry.get("stages") or []
                if stages:
                    st.dataframe(
                        [
                            {
                                "stage": s.get("stage"),
                                "device": s.get("device"),
                                "provider": s.get("provider"),
                                "fallback": s.get("fallback_reason") or "—",
                            }
                            for s in stages
                        ],
                        hide_index=True,
                        use_container_width=True,
                    )
        except httpx.HTTPError as exc:
            st.error(f"API unreachable: {exc}")

    process_tab, review_tab, exports_tab = st.tabs(
        ["Process Document", "Review Queue", "Exports & Audit"]
    )

    # ------------------------------------------------------------------ Tab 1
    with process_tab:
        st.subheader("Upload Any Bill, Invoice, Receipt, or Spreadsheet")
        uploaded = st.file_uploader(
            "Choose CSV, TXT, PDF, XLSX, XLS, PNG, JPG, or JPEG",
            type=["csv", "txt", "pdf", "xlsx", "xls", "png", "jpg", "jpeg"],
        )
        if uploaded is not None and st.button("Process Invoice", type="primary"):
            with st.spinner("Sending document to FastAPI service..."):
                try:
                    result = _process_invoice(
                        API_BASE_URL,
                        uploaded.name,
                        uploaded.getvalue(),
                        uploaded.type or "application/octet-stream",
                    )
                except httpx.HTTPStatusError as exc:
                    st.session_state.pop("last_invoice_result", None)
                    st.session_state["last_upload_error"] = (
                        f"API error ({exc.response.status_code}): {exc.response.text}"
                    )
                    st.rerun()
                except httpx.HTTPError as exc:
                    st.session_state.pop("last_invoice_result", None)
                    st.session_state["last_upload_error"] = f"Request failed: {exc}"
                    st.rerun()
                else:
                    st.session_state.pop("last_upload_error", None)
                    st.session_state["last_invoice_result"] = result
                    st.rerun()

        last_err = st.session_state.get("last_upload_error")
        if last_err:
            st.error(last_err)

        result = st.session_state.get("last_invoice_result")
        if result:
            doc_type = result.get("document_type", "catalog_invoice")
            currency = result.get("currency", "INR")
            parse_status = result.get("parse_status", "OK")
            catalog_mode = result.get("catalog_applicability", "CATALOG_APPLICABLE")
            batch_id = result.get("batch_id")
            warnings = result.get("warnings", [])

            if batch_id:
                st.caption(f"Batch ID: `{batch_id}` | File: `{result.get('filename')}`")

            if result.get("parser_stage") == "llm_fallback":
                llm_status = result.get("llm_verification_status") or "LLM_UNVERIFIED"
                llm_diff = result.get("llm_reconciliation_diff")
                diff_text = f"`{llm_diff}`" if llm_diff is not None else "`N/A`"
                if llm_status == "LLM_VERIFIED":
                    st.info(
                        f"**Extracted by LLM: verified** — reconciliation diff: {diff_text}"
                    )
                else:
                    st.warning(
                        f"**Extracted by LLM: unverified** — reconciliation diff: {diff_text} "
                        "(all rows routed to review queue)"
                    )

            meta1, meta2, meta3, meta4 = st.columns(4)
            meta1.metric("Document Type", doc_type)
            meta2.metric("Currency", currency)
            meta3.metric("Parse Status", parse_status)
            meta4.metric("Catalog Mode", catalog_mode)

            if warnings:
                st.warning("Parse warnings:\n" + "\n".join(f"- {w}" for w in warnings))

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Lines", result.get("total_items", 0))
            col2.metric("Approved", result.get("approved_count", 0))
            col3.metric("Anomalies Flagged", result.get("anomaly_flagged_count", 0))
            col4.metric("Queued (This Batch)", result.get("review_queued_count", 0))

            analytics = result.get("analytics") or {}
            analysis_mode = result.get("analysis_mode") or (analytics.get("profile") or {}).get(
                "analysis_mode", "invoice_reconciliation"
            )
            has_time_axis = bool(
                result.get("has_time_axis")
                if "has_time_axis" in result
                else (analytics.get("profile") or {}).get("has_time_axis", False)
            )
            if not has_time_axis:
                st.info(
                    "**Static snapshot** — no date/time column detected; "
                    "analytics are not time-series (no trends or forecasts)."
                )

            reconciliation = analytics.get("reconciliation") or {}
            if analysis_mode == "supply_chain_telemetry":
                st.markdown("### Financial Reconciliation")
                st.info("Not applicable (operational export)")
                category_summary = analytics.get("category_summary") or []
                if category_summary:
                    st.markdown("### Category Summary (Product Type)")
                    st.dataframe(category_summary, hide_index=True, use_container_width=True)
                supplier_summary = analytics.get("supplier_summary") or []
                if supplier_summary:
                    st.markdown("### Supplier Summary")
                    st.dataframe(supplier_summary, hide_index=True, use_container_width=True)
            elif reconciliation:
                st.markdown("### Financial Reconciliation")
                r1, r2, r3 = st.columns(3)
                r1.metric("Computed Line Sum", reconciliation.get("computed_line_sum"))
                r2.metric("Reported Subtotal", reconciliation.get("reported_subtotal"))
                r3.metric(
                    "Reported Tax / Disc",
                    f"{reconciliation.get('reported_tax')} / {reconciliation.get('reported_discount')}",
                )
                grand_val = reconciliation.get("reported_grand_total")
                rec_status = reconciliation.get("status", "INSUFFICIENT_DATA")
                status_text = f"**Grand Total Status:**\n`{grand_val}` — **{rec_status}**"
                if rec_status == "RECONCILED":
                    st.success(status_text)
                elif rec_status == "DISCREPANCY":
                    st.error(status_text)
                else:
                    st.info(status_text)

            spend_by_vendor = analytics.get("spend_by_vendor") or []
            if spend_by_vendor and analysis_mode != "supply_chain_telemetry":
                st.markdown("### Spend by Vendor / Brand")
                chart_data: dict[str, float] = {}
                for entry in spend_by_vendor[:12]:
                    raw_label = str(entry.get("label") or "").strip()
                    if raw_label and entry.get("total_spend") is not None:
                        clean_label = _clean_chart_label(raw_label, max_len=32)
                        chart_data[clean_label] = chart_data.get(clean_label, 0.0) + float(
                            entry["total_spend"]
                        )
                if chart_data:
                    st.bar_chart(chart_data, horizontal=True)
                st.dataframe(spend_by_vendor, hide_index=True, use_container_width=True)

            numeric_stats = analytics.get("numeric_stats") or []
            if numeric_stats:
                st.markdown("### Item-Level Numeric Summary (Decimal)")
                st.dataframe(numeric_stats, hide_index=True, use_container_width=True)

            summary_rollups = analytics.get("summary_rollups") or []
            if summary_rollups:
                st.markdown("### Summary-Sheet Rollups (Separate from Line Items)")
                st.dataframe(summary_rollups, hide_index=True, use_container_width=True)

            items = result.get("items", [])
            if items:
                st.markdown("### Extracted Lines & Resolution Status")
                st.caption(
                    f"Showing {len(items)} extracted line(s) from this batch. "
                    "Items routed to human review can be edited, approved, promoted, or rejected in the **Review Queue** tab."
                )
                st.dataframe(
                    [
                        {
                            "brand": item.get("product", {}).get("brand"),
                            "product_name": item.get("product", {}).get("product_name"),
                            "raw_product_name": item.get("product", {}).get("raw_product_name")
                            or item.get("product", {}).get("product_name"),
                            "source_sku_code": (item.get("product", {}).get("source_identifiers") or {}).get(
                                "source_sku_code"
                            ),
                            "source_order_id": (item.get("product", {}).get("source_identifiers") or {}).get(
                                "source_order_id"
                            ),
                            "unit_cost": item.get("product", {}).get("unit_cost"),
                            "decision": item.get("resolution", {}).get("decision"),
                            "confidence": item.get("resolution", {}).get("confidence"),
                            "final_status": item.get("final_status"),
                            "review_reasons": ", ".join(
                                item.get("resolution", {}).get("review_reasons", [])
                            ),
                        }
                        for item in items
                    ],
                    hide_index=True,
                    use_container_width=True,
                )

            anomalies = result.get("anomalies", [])
            if anomalies:
                st.markdown("### Flagged Pricing Anomalies")
                for entry in anomalies:
                    flags = ", ".join(entry.get("anomaly_flags", []))
                    st.warning(
                        f"**{entry.get('sku_id')}** — {entry.get('product_name')} | "
                        f"Flags: `{flags}` | Cost Change: `{entry.get('cost_change_pct')}%` | "
                        f"Gross Margin: `{entry.get('gross_margin_pct')}%`"
                    )

    # ------------------------------------------------------------------ Tab 2
    with review_tab:
        st.subheader("Interactive Human-in-the-Loop Review Workbench")
        f1, f2, f3, f4 = st.columns([2, 2, 3, 1])
        status_filter = f1.selectbox(
            "Status",
            options=["pending", "approved", "rejected", "all"],
            index=0,
        )
        catalog_filter = f2.selectbox(
            "Catalog Status",
            options=["ALL", "CATALOG_GAP", "PARSE_ERROR", "CATALOG_NOT_APPLICABLE"],
            index=0,
        )
        search_q = f3.text_input("Search brand, product, or item ID", value="")
        page_limit = int(f4.selectbox("Page size", options=[20, 50, 100], index=1))

        page_offset = int(st.number_input("Offset", min_value=0, step=page_limit, value=0))

        try:
            queue = _fetch_review_queue(
                API_BASE_URL,
                status=status_filter,
                catalog_status=catalog_filter,
                q=search_q,
                limit=page_limit,
                offset=page_offset,
            )
        except httpx.HTTPError as exc:
            st.error(f"Could not load review queue: {exc}")
        else:
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Pending", queue.get("pending_count", 0))
            mc2.metric("Approved", queue.get("approved_count", 0))
            mc3.metric("Cataloged", queue.get("cataloged_count", 0))
            mc4.metric("Rejected", queue.get("rejected_count", 0))

            m_col1, m_col2, m_col3 = st.columns(3)
            with m_col1:
                if st.button("Deduplicate Queue", use_container_width=True):
                    try:
                        summary = _deduplicate_review_queue(API_BASE_URL)
                        st.success(
                            f"Removed {summary.get('removed_duplicates', 0)} duplicate(s) "
                            f"({summary.get('after_count', 0)} remaining)."
                        )
                        st.rerun()
                    except httpx.HTTPError as exc:
                        st.error(f"Deduplication failed: {exc}")
            with m_col2:
                confirm_resolved = st.checkbox("Confirm archive resolved", key="confirm_archive_resolved")
                if st.button("Archive Resolved", disabled=not confirm_resolved, use_container_width=True):
                    try:
                        summary = _archive_resolved_queue(API_BASE_URL)
                        st.success(
                            f"Archived {summary.get('affected_count', 0)} resolved item(s)."
                        )
                        st.rerun()
                    except httpx.HTTPError as exc:
                        st.error(f"Archive resolved failed: {exc}")
            with m_col3:
                confirm_stale = st.checkbox("Confirm archive ALL", key="confirm_archive_all")
                if st.button("Archive Stale Queue", disabled=not confirm_stale, use_container_width=True):
                    try:
                        summary = _archive_review_queue(API_BASE_URL)
                        st.success(
                            f"Archived {summary.get('affected_count', 0)} item(s) to `{summary.get('archive_path')}`."
                        )
                        st.rerun()
                    except httpx.HTTPError as exc:
                        st.error(f"Archive failed: {exc}")

            corrupted = queue.get("corrupted_files", [])
            if corrupted:
                st.warning(f"Skipped malformed review queue files: {', '.join(corrupted)}")

            items = queue.get("items", [])
            if not items:
                st.info("No review-queue items match the current filter.")
            else:
                st.caption(f"Showing {len(items)} item(s) (offset={page_offset}, status={status_filter}).")

                with st.expander("Bulk Actions (Selected Items)", expanded=False):
                    available_ids = [str(e.get("item_id") or e.get("item_key") or e.get("filename")) for e in items]
                    selected_ids = st.multiselect("Select Item IDs", options=available_ids)
                    b_reviewer = st.text_input("Bulk Reviewer", value="operator", key="bulk_reviewer")
                    b_note = st.text_input("Bulk Note / Rejection Reason", value="", key="bulk_note")
                    b_promote = st.checkbox("Promote to Master Catalog (on Bulk Approve)", key="bulk_promote")
                    b_confirm = st.checkbox("I confirm this bulk action", key="bulk_confirm")
                    bc1, bc2 = st.columns(2)
                    if bc1.button("Bulk Approve", disabled=not (selected_ids and b_confirm), use_container_width=True):
                        try:
                            resp = _bulk_review_action(
                                API_BASE_URL,
                                {
                                    "action": "approve",
                                    "item_ids": selected_ids,
                                    "reviewer": b_reviewer,
                                    "note": b_note or None,
                                    "promote_to_catalog": b_promote,
                                },
                            )
                            st.success(f"Approved {len(resp.get('succeeded', []))} item(s).")
                            st.rerun()
                        except httpx.HTTPError as exc:
                            st.error(f"Bulk approve failed: {exc}")
                    if bc2.button("Bulk Reject", disabled=not (selected_ids and b_confirm), use_container_width=True):
                        try:
                            resp = _bulk_review_action(
                                API_BASE_URL,
                                {
                                    "action": "reject",
                                    "item_ids": selected_ids,
                                    "reviewer": b_reviewer,
                                    "note": b_note,
                                },
                            )
                            st.success(f"Rejected {len(resp.get('succeeded', []))} item(s).")
                            st.rerun()
                        except httpx.HTTPError as exc:
                            st.error(f"Bulk reject failed: {exc}")

                for entry in items:
                    item_id = str(entry.get("item_id") or entry.get("item_key") or entry.get("filename"))
                    product = entry.get("product") or {}
                    resolution = entry.get("resolution") or {}
                    status_tag = str(entry.get("status") or "pending").upper()
                    cat_tag = str(entry.get("catalog_status") or "CATALOG_GAP")
                    title = (
                        f"[{status_tag} | {cat_tag}] {product.get('brand', 'Unknown')} — "
                        f"{product.get('product_name', 'Unknown')} "
                        f"(conf={resolution.get('confidence', 0)}, seen={entry.get('occurrence_count', 1)}x)"
                    )
                    with st.expander(title):
                        st.caption(
                            f"Item ID: `{item_id}` | Batch: `{entry.get('batch_id') or '—'}` | "
                            f"Promoted SKU: `{entry.get('promoted_sku_id') or '—'}` | "
                            f"Reasons: `{', '.join(resolution.get('review_reasons') or []) or '—'}`"
                        )
                        e1, e2, e3 = st.columns(3)
                        brand_val = e1.text_input("Brand", value=str(product.get("brand") or ""), key=f"br_{item_id}")
                        name_val = e2.text_input(
                            "Product Name", value=str(product.get("product_name") or ""), key=f"pn_{item_id}"
                        )
                        variant_val = e3.text_input(
                            "Variant / Shade",
                            value=str(product.get("variant_or_shade") or ""),
                            key=f"vr_{item_id}",
                        )
                        e4, e5, e6 = st.columns(3)
                        cost_val = e4.text_input(
                            "Unit Cost (Decimal)", value=str(product.get("unit_cost") or ""), key=f"uc_{item_id}"
                        )
                        mrp_val = e5.text_input(
                            "MRP (Decimal, optional)", value=str(product.get("mrp") or ""), key=f"mrp_{item_id}"
                        )
                        reviewer_val = e6.text_input("Reviewer", value="operator", key=f"rv_{item_id}")
                        note_val = st.text_input(
                            "Reviewer Note / Rejection Reason",
                            value=str(entry.get("reviewer_note") or ""),
                            key=f"nt_{item_id}",
                        )

                        a1, a2, a3 = st.columns(3)
                        if a1.button("Approve", key=f"app_{item_id}", use_container_width=True):
                            try:
                                _approve_review_item(
                                    API_BASE_URL,
                                    item_id,
                                    {
                                        "brand": brand_val,
                                        "product_name": name_val,
                                        "variant_or_shade": variant_val,
                                        "unit_cost": cost_val or None,
                                        "mrp": mrp_val or None,
                                        "reviewer": reviewer_val,
                                        "reviewer_note": note_val or None,
                                        "promote_to_catalog": False,
                                    },
                                )
                                st.success(f"Approved `{item_id}`.")
                                st.rerun()
                            except httpx.HTTPError as exc:
                                st.error(f"Approve failed: {exc}")
                        if a2.button(
                            "Approve & Add to Master Catalog",
                            key=f"prom_{item_id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            try:
                                _approve_review_item(
                                    API_BASE_URL,
                                    item_id,
                                    {
                                        "brand": brand_val,
                                        "product_name": name_val,
                                        "variant_or_shade": variant_val,
                                        "unit_cost": cost_val or None,
                                        "mrp": mrp_val or None,
                                        "reviewer": reviewer_val,
                                        "reviewer_note": note_val or None,
                                        "promote_to_catalog": True,
                                    },
                                )
                                st.success(f"Approved and promoted `{item_id}` into master catalog.")
                                st.rerun()
                            except httpx.HTTPError as exc:
                                st.error(f"Promote failed: {exc}")
                        if a3.button("Reject", key=f"rej_{item_id}", use_container_width=True):
                            if not note_val.strip():
                                st.warning("Please enter a rejection reason in the note field above.")
                            else:
                                try:
                                    _reject_review_item(
                                        API_BASE_URL,
                                        item_id,
                                        {"reason": note_val, "reviewer": reviewer_val},
                                    )
                                    st.success(f"Rejected `{item_id}`.")
                                    st.rerun()
                                except httpx.HTTPError as exc:
                                    st.error(f"Reject failed: {exc}")

    # ------------------------------------------------------------------ Tab 3
    with exports_tab:
        st.subheader("Exports & Human-Review Audit Log")
        st.markdown("#### Excel Workbook (6/7 Sheets)")
        last_result = st.session_state.get("last_invoice_result")
        try:
            xlsx_bytes = _fetch_xlsx_export(API_BASE_URL, payload=last_result)
            st.download_button(
                "Download Full Analytics Workbook (.xlsx)",
                data=xlsx_bytes,
                file_name="catalog_analytics.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
            )
        except httpx.HTTPError as exc:
            st.warning(f"Excel export unavailable: {exc}")

        st.markdown("#### Scoped CSV Downloads")
        scopes = [
            ("line_items", "Line Items CSV"),
            ("analytics_summary", "Analytics Summary CSV"),
            ("brand_summary", "Brand Summary CSV"),
            ("category_summary", "Category Summary CSV"),
            ("supplier_summary", "Supplier Summary CSV"),
            ("document_profile", "Document Profile CSV"),
            ("numeric_summary", "Numeric Stats CSV"),
            ("review_queue", "Review Queue CSV"),
        ]
        cols = st.columns(3)
        for idx, (scope_key, label) in enumerate(scopes):
            with cols[idx % 3]:
                try:
                    data = _fetch_csv_export(API_BASE_URL, scope=scope_key)
                    st.download_button(
                        label,
                        data=data,
                        file_name=f"{scope_key}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                except httpx.HTTPError as exc:
                    st.warning(f"{label} unavailable: {exc}")

        st.divider()
        st.markdown("#### Human-Review Audit Log")
        try:
            audit_json_resp = _fetch_audit_log(API_BASE_URL, fmt="json")
            audit_payload = audit_json_resp.json()
            audit_csv_resp = _fetch_audit_log(API_BASE_URL, fmt="csv")
            ac1, ac2 = st.columns(2)
            ac1.download_button(
                "Download Audit Log (JSON)",
                data=audit_json_resp.content,
                file_name="audit_log.json",
                mime="application/json",
                use_container_width=True,
            )
            ac2.download_button(
                "Download Audit Log (CSV)",
                data=audit_csv_resp.content,
                file_name="audit_log.csv",
                mime="text/csv",
                use_container_width=True,
            )
            events = audit_payload.get("events") or []
            if events:
                st.dataframe(events, hide_index=True, use_container_width=True)
            else:
                st.info("No human-review audit events recorded yet.")
        except httpx.HTTPError as exc:
            st.warning(f"Audit log unavailable: {exc}")


if __name__ == "__main__":
    main()
