"""Decoupled Streamlit operator UI communicating exclusively with FastAPI over HTTP."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
HTTP_TIMEOUT_SECONDS = 60.0


def _fetch_health(base_url: str) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.get("/health")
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


def _fetch_review_queue(base_url: str) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.get("/api/v1/review-queue")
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


def _deduplicate_review_queue(base_url: str) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.post("/api/v1/review-queue/deduplicate")
        response.raise_for_status()
        return response.json()


def _archive_review_queue(base_url: str) -> dict[str, Any]:
    with httpx.Client(base_url=base_url, timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = client.delete("/api/v1/review-queue", params={"mode": "archive"})
        response.raise_for_status()
        return response.json()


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
            st.success(f"API Status: {health.get('status', 'unknown').upper()}")
            st.metric("Master Catalog SKUs", health.get("catalog_count", 0))
            st.metric("Indexed Vectors", health.get("index_count", 0))
            st.metric("Pending Review Queue", health.get("review_queue_count", 0))
        except httpx.HTTPError as exc:
            st.error(f"API unreachable: {exc}")

    process_tab, review_tab = st.tabs(["Process Invoice", "Review Queue"])

    with process_tab:
        st.subheader("Upload Supplier Invoice or Order Image")
        uploaded = st.file_uploader(
            "Choose a CSV, TXT, PDF, PNG, JPG, or JPEG file",
            type=["csv", "txt", "pdf", "png", "jpg", "jpeg"],
        )
        if uploaded is not None and st.button("Process Invoice", type="primary"):
            with st.spinner("Sending invoice to FastAPI service..."):
                try:
                    result = _process_invoice(
                        API_BASE_URL,
                        uploaded.name,
                        uploaded.getvalue(),
                        uploaded.type or "application/octet-stream",
                    )
                except httpx.HTTPStatusError as exc:
                    st.error(f"API error ({exc.response.status_code}): {exc.response.text}")
                except httpx.HTTPError as exc:
                    st.error(f"Request failed: {exc}")
                else:
                    st.session_state["last_invoice_result"] = result
                    st.rerun()

        result = st.session_state.get("last_invoice_result")
        if result:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Lines", result.get("total_items", 0))
            col2.metric("Approved", result.get("approved_count", 0))
            col3.metric("Anomalies Flagged", result.get("anomaly_flagged_count", 0))
            col4.metric("Queued for Review", result.get("review_queued_count", 0))

            exp_col1, exp_col2 = st.columns(2)
            with exp_col1:
                try:
                    csv_bytes = _fetch_csv_export(API_BASE_URL, scope="line_items")
                    st.download_button(
                        "Download Line Items CSV",
                        data=csv_bytes,
                        file_name="line_items.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                except httpx.HTTPError as exc:
                    st.warning(f"CSV export unavailable: {exc}")
            with exp_col2:
                try:
                    xlsx_bytes = _fetch_xlsx_export(API_BASE_URL, payload=result)
                    st.download_button(
                        "Download Analytics Excel (.xlsx)",
                        data=xlsx_bytes,
                        file_name="catalog_analytics.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
                except httpx.HTTPError as exc:
                    st.warning(f"Excel export unavailable: {exc}")

            items = result.get("items", [])
            if items:
                st.markdown("### Extracted Lines & Modality Metadata")
                st.dataframe(
                    [
                        {
                            "brand": item.get("product", {}).get("brand"),
                            "product_name": item.get("product", {}).get("product_name"),
                            "source_modality": item.get("product", {}).get("source_modality"),
                            "ocr_confidence": item.get("product", {}).get("ocr_confidence"),
                            "decision": item.get("resolution", {}).get("decision"),
                            "confidence": item.get("resolution", {}).get("confidence"),
                            "final_status": item.get("final_status"),
                        }
                        for item in items
                    ],
                    use_container_width=True,
                )

            matched_skus = result.get("matched_skus", [])
            st.markdown("### Matched SKUs & Deterministic Pricing")
            if matched_skus:
                st.dataframe(matched_skus, use_container_width=True)
            else:
                st.info("No auto-matched SKUs in this upload.")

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

            queued = result.get("review_queue_entries", [])
            if queued:
                st.markdown("### Routed to Human Review Queue")
                st.dataframe(
                    [
                        {
                            "file": q.get("filename"),
                            "brand": q.get("product", {}).get("brand"),
                            "product_name": q.get("product", {}).get("product_name"),
                            "source_modality": q.get("product", {}).get("source_modality"),
                            "ocr_confidence": q.get("product", {}).get("ocr_confidence"),
                            "decision": q.get("resolution", {}).get("decision"),
                            "confidence": q.get("resolution", {}).get("confidence"),
                            "reasons": ", ".join(
                                q.get("resolution", {}).get("review_reasons", [])
                            ),
                        }
                        for q in queued
                    ],
                    use_container_width=True,
                )

    with review_tab:
        st.subheader("Pending Human Review Queue")
        try:
            queue = _fetch_review_queue(API_BASE_URL)
        except httpx.HTTPError as exc:
            st.error(f"Could not load review queue: {exc}")
        else:
            st.metric("Pending Items", queue.get("count", 0))
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                if st.button("Deduplicate Queue", use_container_width=True):
                    try:
                        summary = _deduplicate_review_queue(API_BASE_URL)
                        st.success(
                            f"Deduplicated: removed {summary.get('removed_duplicates', 0)} "
                            f"duplicate(s) ({summary.get('after_count', 0)} remaining)."
                        )
                        st.rerun()
                    except httpx.HTTPError as exc:
                        st.error(f"Deduplication failed: {exc}")
            with m_col2:
                if st.button("Archive Stale Queue", use_container_width=True):
                    try:
                        summary = _archive_review_queue(API_BASE_URL)
                        st.success(
                            f"Archived {summary.get('affected_count', 0)} item(s) to "
                            f"`{summary.get('archive_path')}`."
                        )
                        st.rerun()
                    except httpx.HTTPError as exc:
                        st.error(f"Archive failed: {exc}")

            q_col1, q_col2 = st.columns(2)
            with q_col1:
                try:
                    review_csv = _fetch_csv_export(API_BASE_URL, scope="review_queue")
                    st.download_button(
                        "Download Review Queue CSV",
                        data=review_csv,
                        file_name="review_queue.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                except httpx.HTTPError as exc:
                    st.warning(f"Review CSV export unavailable: {exc}")
            with q_col2:
                try:
                    full_xlsx = _fetch_xlsx_export(API_BASE_URL)
                    st.download_button(
                        "Download Full Analytics Excel (.xlsx)",
                        data=full_xlsx,
                        file_name="catalog_analytics.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
                except httpx.HTTPError as exc:
                    st.warning(f"Excel export unavailable: {exc}")

            corrupted = queue.get("corrupted_files", [])
            if corrupted:
                st.warning(f"Skipped malformed review queue files: {', '.join(corrupted)}")

            items = queue.get("items", [])
            if not items:
                st.info("Review queue is empty.")
            else:
                for entry in items:
                    product = entry.get("product", {})
                    resolution = entry.get("resolution", {})
                    best = resolution.get("best_match") or {}
                    title = (
                        f"{product.get('brand', 'Unknown')} — {product.get('product_name', 'Unknown')} "
                        f"[{product.get('source_modality', 'native_text')} | "
                        f"{resolution.get('decision', 'NEEDS_REVIEW')} | "
                        f"conf={resolution.get('confidence', 0)}]"
                    )
                    with st.expander(title):
                        st.json(
                            {
                                "filename": entry.get("filename"),
                                "created_at": entry.get("created_at"),
                                "source_modality": product.get("source_modality"),
                                "ocr_confidence": product.get("ocr_confidence"),
                                "best_candidate_sku": best.get("sku_id"),
                                "review_reasons": resolution.get("review_reasons", []),
                                "product": product,
                            }
                        )


if __name__ == "__main__":
    main()
