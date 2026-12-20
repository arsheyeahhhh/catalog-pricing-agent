"""Deterministic UTF-8 CSV and 4-sheet Excel (.xlsx) analytics exporters."""

from __future__ import annotations

import csv
import io
from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

MONEY_QUANT = Decimal("0.01")
RATIO_QUANT = Decimal("0.0001")
NO_MRP_MARGIN_LABEL = "N/A (no MRP in source)"

LINE_ITEMS_COLUMNS: list[str] = [
    "sku_id",
    "best_candidate_sku",
    "brand",
    "product_name",
    "raw_product_name",
    "source_sku_code",
    "source_order_id",
    "variant_or_shade",
    "net_weight_value",
    "net_weight_unit",
    "pack_quantity",
    "source_modality",
    "ocr_confidence",
    "extraction_confidence",
    "resolution_decision",
    "resolution_confidence",
    "final_status",
    "effective_unit_cost",
    "cost_source",
    "baseline_unit_cost",
    "effective_mrp",
    "mrp_missing",
    "catalog_unit_mrp",
    "gross_margin_ratio",
    "gross_margin_pct",
    "cost_change_pct",
    "margin_drift_pct",
    "anomaly_flags",
    "review_reasons",
]

ANALYTICS_SUMMARY_COLUMNS: list[str] = ["metric", "value"]

BRAND_SUMMARY_COLUMNS: list[str] = [
    "brand",
    "line_count",
    "total_unit_cost",
    "avg_unit_cost",
    "avg_confidence",
    "missing_variant_count",
    "queued_count",
    "top_review_reason",
]

CATEGORY_SUMMARY_COLUMNS: list[str] = [
    "group_key",
    "sku_count",
    "revenue_sum",
    "costs_sum",
    "units_sold_sum",
    "stock_sum",
    "avg_defect_rate",
]

SUPPLIER_SUMMARY_COLUMNS: list[str] = list(CATEGORY_SUMMARY_COLUMNS)

DOCUMENT_PROFILE_COLUMNS: list[str] = ["field", "value"]

NUMERIC_SUMMARY_COLUMNS: list[str] = [
    "column",
    "unit",
    "count",
    "sum",
    "min",
    "median",
    "mean",
    "max",
]

REVIEW_QUEUE_COLUMNS: list[str] = [
    "item_id",
    "filename",
    "status",
    "batch_id",
    "occurrence_count",
    "created_at",
    "updated_at",
    "reviewed_at",
    "reviewer",
    "reviewer_note",
    "promoted_sku_id",
    "brand",
    "product_name",
    "variant_or_shade",
    "source_modality",
    "ocr_confidence",
    "decision",
    "catalog_status",
    "confidence",
    "best_candidate_sku",
    "unit_cost",
    "mrp",
    "review_reasons",
]

_PARSE_ERROR_REASONS = {
    "handwritten_requires_review",
    "low_ocr_confidence",
    "parse_error",
    "ocr_failed",
    "unparseable_invoice",
}

_TWO_DP_COLUMNS = {
    "effective_unit_cost",
    "baseline_unit_cost",
    "effective_mrp",
    "catalog_unit_mrp",
    "gross_margin_pct",
    "cost_change_pct",
    "margin_drift_pct",
    "unit_cost",
    "mrp",
    "total_unit_cost",
    "avg_unit_cost",
    "revenue_sum",
    "costs_sum",
    "units_sold_sum",
    "stock_sum",
    "sum",
    "min",
    "median",
    "mean",
    "max",
}
_FOUR_DP_COLUMNS = {
    "gross_margin_ratio",
    "ocr_confidence",
    "extraction_confidence",
    "resolution_confidence",
    "confidence",
    "avg_confidence",
    "avg_defect_rate",
}
_FOUR_DP_SUMMARY_METRICS = {"avg_resolution_confidence"}


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="python")
    raise TypeError(f"Unsupported record type for export: {type(obj).__name__}")


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _round_two(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def _round_four(value: Decimal) -> Decimal:
    return value.quantize(RATIO_QUANT, rounding=ROUND_HALF_UP)


def _format_csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, Decimal):
        return format(value, "f")
    return str(value)


def build_line_items_rows(processed_items: Sequence[Any]) -> list[dict[str, Any]]:
    """Flatten processed workflow items into analytics-ready line-item rows."""
    rows: list[dict[str, Any]] = []
    for raw_item in processed_items:
        item = _as_dict(raw_item)
        product = _as_dict(item.get("product"))
        resolution = _as_dict(item.get("resolution"))
        best_match = _as_dict(resolution.get("best_match"))
        pricing = _as_dict(item.get("pricing"))

        anomaly_flags = pricing.get("anomaly_flags") or []
        review_reasons = resolution.get("review_reasons") or []

        matched_cost = _to_decimal(pricing.get("effective_unit_cost"))
        extracted_cost = _to_decimal(product.get("unit_cost"))
        if matched_cost is not None:
            effective_unit_cost: Decimal | None = _round_two(matched_cost)
            cost_source = "matched_pricing"
        elif extracted_cost is not None:
            effective_unit_cost = _round_two(extracted_cost)
            cost_source = "extracted_fallback"
        else:
            effective_unit_cost = None
            cost_source = "missing"

        effective_mrp = _to_decimal(pricing.get("effective_mrp"))
        product_mrp = _to_decimal(product.get("mrp"))
        mrp_missing = effective_mrp is None and product_mrp is None

        identifiers = _as_dict(product.get("source_identifiers"))
        decision = resolution.get("decision")
        matched_sku_id = pricing.get("sku_id") or best_match.get("sku_id") if decision == "MATCH" else None
        candidate_sku_id = best_match.get("sku_id") if decision == "NEEDS_REVIEW" else None
        rows.append(
            {
                "sku_id": matched_sku_id,
                "best_candidate_sku": candidate_sku_id,
                "brand": product.get("brand"),
                "product_name": product.get("product_name"),
                "raw_product_name": product.get("raw_product_name") or product.get("product_name"),
                "source_sku_code": identifiers.get("source_sku_code"),
                "source_order_id": identifiers.get("source_order_id"),
                "variant_or_shade": product.get("variant_or_shade"),
                "net_weight_value": _to_decimal(product.get("net_weight_value")),
                "net_weight_unit": product.get("net_weight_unit"),
                "pack_quantity": product.get("pack_quantity"),
                "source_modality": product.get("source_modality", "native_text"),
                "ocr_confidence": _to_decimal(product.get("ocr_confidence")),
                "extraction_confidence": _to_decimal(product.get("extraction_confidence")),
                "resolution_decision": resolution.get("decision"),
                "resolution_confidence": _to_decimal(resolution.get("confidence")),
                "final_status": item.get("final_status"),
                "effective_unit_cost": effective_unit_cost,
                "cost_source": cost_source,
                "baseline_unit_cost": _to_decimal(pricing.get("baseline_unit_cost")),
                "effective_mrp": effective_mrp,
                "mrp_missing": mrp_missing,
                "catalog_unit_mrp": _to_decimal(pricing.get("catalog_unit_mrp")),
                "gross_margin_ratio": _to_decimal(pricing.get("gross_margin_ratio")),
                "gross_margin_pct": _to_decimal(pricing.get("gross_margin_pct")),
                "cost_change_pct": _to_decimal(pricing.get("cost_change_pct")),
                "margin_drift_pct": _to_decimal(pricing.get("margin_drift_pct")),
                "anomaly_flags": ";".join(str(f) for f in anomaly_flags),
                "review_reasons": ";".join(str(r) for r in review_reasons),
            }
        )
    return rows


def _review_dedup_key(entry: Mapping[str, Any], product: Mapping[str, Any]) -> str:
    explicit = entry.get("item_key")
    if explicit:
        return str(explicit)
    return "|".join(
        str(product.get(field) or "").strip().lower()
        for field in (
            "brand",
            "product_name",
            "variant_or_shade",
            "net_weight_value",
            "net_weight_unit",
            "pack_quantity",
            "unit_cost",
            "mrp",
            "source_modality",
        )
    )


def _classify_catalog_status(
    product: Mapping[str, Any],
    reasons: Sequence[Any],
    *,
    catalog_applicability: str = "CATALOG_APPLICABLE",
) -> str:
    reason_set = {str(r).strip().lower() for r in reasons if r}
    brand = str(product.get("brand") or "").strip()
    product_name = str(product.get("product_name") or "").strip()
    if not brand or not product_name or (reason_set & _PARSE_ERROR_REASONS):
        return "PARSE_ERROR"
    if catalog_applicability == "CATALOG_NOT_APPLICABLE":
        return "CATALOG_NOT_APPLICABLE"
    return "CATALOG_GAP"


def build_review_queue_rows(
    review_queue_items: Sequence[Any],
    *,
    catalog_applicability: str = "CATALOG_APPLICABLE",
) -> list[dict[str, Any]]:
    """Flatten pending review-queue entries into deduplicated export rows."""
    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for raw_entry in review_queue_items:
        entry = _as_dict(raw_entry)
        product = _as_dict(entry.get("product"))
        dedup_key = _review_dedup_key(entry, product)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        resolution = _as_dict(entry.get("resolution"))
        best_match = _as_dict(resolution.get("best_match"))
        reasons = resolution.get("review_reasons") or []

        rows.append(
            {
                "item_id": entry.get("item_id") or entry.get("item_key"),
                "filename": entry.get("filename"),
                "status": entry.get("status") or "pending",
                "batch_id": entry.get("batch_id"),
                "occurrence_count": int(entry.get("occurrence_count") or 1),
                "created_at": entry.get("created_at"),
                "updated_at": entry.get("updated_at") or entry.get("created_at"),
                "reviewed_at": entry.get("reviewed_at"),
                "reviewer": entry.get("reviewer"),
                "reviewer_note": entry.get("reviewer_note"),
                "promoted_sku_id": entry.get("promoted_sku_id"),
                "brand": product.get("brand"),
                "product_name": product.get("product_name"),
                "variant_or_shade": product.get("variant_or_shade"),
                "source_modality": product.get("source_modality", "native_text"),
                "ocr_confidence": _to_decimal(product.get("ocr_confidence")),
                "decision": resolution.get("decision"),
                "catalog_status": str(
                    entry.get("catalog_status")
                    or _classify_catalog_status(
                        product,
                        reasons,
                        catalog_applicability=str(
                            product.get("catalog_applicability") or catalog_applicability
                        ),
                    )
                ),
                "confidence": _to_decimal(resolution.get("confidence")),
                "best_candidate_sku": best_match.get("sku_id") if resolution.get("decision") == "NEEDS_REVIEW" else None,
                "unit_cost": _to_decimal(product.get("unit_cost")),
                "mrp": _to_decimal(product.get("mrp")),
                "review_reasons": ";".join(str(r) for r in reasons),
            }
        )
    return rows


build_entity_summary_rows = None  # initialized right after build_brand_summary_rows


def build_brand_summary_rows(processed_items: Sequence[Any]) -> list[dict[str, Any]]:
    """Aggregate deterministic per-brand metrics across processed invoice lines."""
    line_rows = build_line_items_rows(processed_items)
    grouped: dict[str, dict[str, Any]] = {}

    for row in line_rows:
        display_brand = str(row.get("brand") or "Unknown").strip() or "Unknown"
        group_key = display_brand.lower()
        bucket = grouped.setdefault(
            group_key,
            {
                "brand": display_brand,
                "line_count": 0,
                "costs": [],
                "confidences": [],
                "missing_variant_count": 0,
                "queued_count": 0,
                "reasons": Counter(),
            },
        )
        bucket["line_count"] += 1
        if row["effective_unit_cost"] is not None:
            bucket["costs"].append(row["effective_unit_cost"])
        if row["resolution_confidence"] is not None:
            bucket["confidences"].append(row["resolution_confidence"])
        if not str(row.get("variant_or_shade") or "").strip():
            bucket["missing_variant_count"] += 1
        if row.get("final_status") == "REVIEW_QUEUED":
            bucket["queued_count"] += 1
        for reason in str(row.get("review_reasons") or "").split(";"):
            cleaned = reason.strip()
            if cleaned:
                bucket["reasons"][cleaned] += 1

    summary_rows: list[dict[str, Any]] = []
    for bucket in grouped.values():
        costs: list[Decimal] = bucket["costs"]
        confs: list[Decimal] = bucket["confidences"]
        total_cost = _round_two(sum(costs, Decimal("0.00")))
        avg_cost = _round_two(sum(costs, Decimal("0")) / Decimal(len(costs))) if costs else Decimal("0.00")
        avg_conf = _round_four(sum(confs, Decimal("0")) / Decimal(len(confs))) if confs else Decimal("0.0000")

        reasons_counter: Counter[str] = bucket["reasons"]
        top_reason = ""
        if reasons_counter:
            top_reason = min(reasons_counter.items(), key=lambda pair: (-pair[1], pair[0]))[0]

        summary_rows.append(
            {
                "brand": bucket["brand"],
                "line_count": bucket["line_count"],
                "total_unit_cost": total_cost,
                "avg_unit_cost": avg_cost,
                "avg_confidence": avg_conf,
                "missing_variant_count": bucket["missing_variant_count"],
                "queued_count": bucket["queued_count"],
                "top_review_reason": top_reason,
            }
        )

    summary_rows.sort(key=lambda r: (-r["total_unit_cost"], r["brand"].lower()))
    return summary_rows


build_entity_summary_rows = build_brand_summary_rows


def build_document_profile_rows(universal_analytics: Any) -> list[dict[str, Any]]:
    """Flatten document profile and reconciliation summary into field/value rows."""
    if universal_analytics is None:
        return []
    data = _as_dict(universal_analytics)
    profile = _as_dict(data.get("profile"))
    reconciliation = _as_dict(data.get("reconciliation"))
    quality_flags = data.get("quality_flags") or []

    return [
        {"field": "filename", "value": profile.get("filename")},
        {"field": "file_format", "value": profile.get("file_format")},
        {"field": "document_type", "value": profile.get("document_type")},
        {"field": "source_modality", "value": profile.get("source_modality")},
        {"field": "parser_stage", "value": profile.get("parser_stage")},
        {"field": "parse_status", "value": profile.get("parse_status")},
        {"field": "catalog_applicability", "value": profile.get("catalog_applicability")},
        {"field": "analysis_mode", "value": profile.get("analysis_mode", "invoice_reconciliation")},
        {"field": "has_time_axis", "value": bool(profile.get("has_time_axis", False))},
        {"field": "currency", "value": profile.get("currency")},
        {"field": "vendor_name", "value": profile.get("vendor_name")},
        {"field": "sheet_names", "value": ";".join(str(s) for s in (profile.get("sheet_names") or []))},
        {"field": "page_count", "value": profile.get("page_count")},
        {"field": "row_count", "value": profile.get("row_count")},
        {"field": "date_min", "value": profile.get("date_min")},
        {"field": "date_max", "value": profile.get("date_max")},
        {"field": "computed_line_sum", "value": _to_decimal(reconciliation.get("computed_line_sum"))},
        {"field": "reported_subtotal", "value": _to_decimal(reconciliation.get("reported_subtotal"))},
        {"field": "reported_tax", "value": _to_decimal(reconciliation.get("reported_tax"))},
        {"field": "reported_discount", "value": _to_decimal(reconciliation.get("reported_discount"))},
        {"field": "reported_grand_total", "value": _to_decimal(reconciliation.get("reported_grand_total"))},
        {"field": "expected_grand_total", "value": _to_decimal(reconciliation.get("expected_grand_total"))},
        {"field": "reconciliation_diff", "value": _to_decimal(reconciliation.get("reconciliation_diff"))},
        {"field": "reconciliation_status", "value": reconciliation.get("status")},
        {"field": "quality_flags", "value": ";".join(str(f) for f in quality_flags)},
        {"field": "warnings", "value": ";".join(str(w) for w in (profile.get("warnings") or []))},
    ]


def build_numeric_summary_rows(universal_analytics: Any) -> list[dict[str, Any]]:
    """Flatten exact Decimal item-level numeric column statistics into export rows."""
    if universal_analytics is None:
        return []
    data = _as_dict(universal_analytics)
    stats = data.get("numeric_stats") or []
    rows: list[dict[str, Any]] = []
    for raw_stat in stats:
        stat = _as_dict(raw_stat)
        rows.append(
            {
                "column": stat.get("column"),
                "unit": stat.get("unit", "currency"),
                "count": stat.get("count"),
                "sum": _to_decimal(stat.get("sum")),
                "min": _to_decimal(stat.get("min")),
                "median": _to_decimal(stat.get("median")),
                "mean": _to_decimal(stat.get("mean")),
                "max": _to_decimal(stat.get("max")),
            }
        )
    return rows


def build_sheet_rollup_rows(universal_analytics: Any) -> list[dict[str, Any]]:
    """Flatten skipped summary/analytics sheet numeric rollups separately from item stats."""
    if universal_analytics is None:
        return []
    data = _as_dict(universal_analytics)
    rollups = data.get("summary_rollups") or []
    rows: list[dict[str, Any]] = []
    for raw_stat in rollups:
        stat = _as_dict(raw_stat)
        rows.append(
            {
                "column": stat.get("column"),
                "unit": stat.get("unit", "currency"),
                "count": stat.get("count"),
                "sum": _to_decimal(stat.get("sum")),
                "min": _to_decimal(stat.get("min")),
                "median": _to_decimal(stat.get("median")),
                "mean": _to_decimal(stat.get("mean")),
                "max": _to_decimal(stat.get("max")),
            }
        )
    return rows


def _build_operational_summary_rows(universal_analytics: Any, field_name: str) -> list[dict[str, Any]]:
    if universal_analytics is None:
        return []
    data = _as_dict(universal_analytics)
    entries = data.get(field_name) or []
    rows: list[dict[str, Any]] = []
    for raw in entries:
        entry = _as_dict(raw)
        rows.append(
            {
                "group_key": entry.get("group_key"),
                "sku_count": int(entry.get("sku_count") or 0),
                "revenue_sum": _to_decimal(entry.get("revenue_sum")),
                "costs_sum": _to_decimal(entry.get("costs_sum")),
                "units_sold_sum": _to_decimal(entry.get("units_sold_sum")),
                "stock_sum": _to_decimal(entry.get("stock_sum")),
                "avg_defect_rate": _to_decimal(entry.get("avg_defect_rate")),
            }
        )
    return rows


def build_category_summary_rows(universal_analytics: Any) -> list[dict[str, Any]]:
    """Flatten operational category_summary rows grouped by Product type."""
    return _build_operational_summary_rows(universal_analytics, "category_summary")


def build_supplier_summary_rows(universal_analytics: Any) -> list[dict[str, Any]]:
    """Flatten operational supplier_summary rows grouped by Supplier name."""
    return _build_operational_summary_rows(universal_analytics, "supplier_summary")


def build_analytics_summary_rows(
    processed_items: Sequence[Any],
    review_queue_items: Sequence[Any],
    *,
    batch_id: str | None = None,
) -> list[dict[str, Any]]:
    """Compute deterministic Decimal KPIs across processed lines and pending review queue."""
    line_rows = build_line_items_rows(processed_items)
    dedup_queue_rows = build_review_queue_rows(review_queue_items)

    total_items = len(line_rows)
    matched_count = sum(1 for row in line_rows if row["resolution_decision"] == "MATCH")
    approved_count = sum(1 for row in line_rows if row["final_status"] == "APPROVED")
    anomaly_flagged_count = sum(1 for row in line_rows if row["final_status"] == "ANOMALY_FLAGGED")
    review_queued_count = sum(1 for row in line_rows if row["final_status"] == "REVIEW_QUEUED")
    pending_entries = [
        row for row in dedup_queue_rows if str(row.get("status") or "pending").lower() == "pending"
    ]
    cumulative_pending_count = len(pending_entries)
    if batch_id:
        pending_count = sum(1 for row in pending_entries if str(row.get("batch_id") or "") == batch_id)
    else:
        pending_count = review_queued_count
    pending_review_queue_count = cumulative_pending_count
    unmatched_catalog_gap_count = sum(
        1
        for row in line_rows
        if row["resolution_decision"] == "NEW_SKU" and row["final_status"] != "ANALYTICS_ONLY"
    )

    effective_costs = [row["effective_unit_cost"] for row in line_rows if row["effective_unit_cost"] is not None]
    queued_costs = [
        row["effective_unit_cost"]
        for row in line_rows
        if row["final_status"] == "REVIEW_QUEUED" and row["effective_unit_cost"] is not None
    ]
    baseline_costs = [row["baseline_unit_cost"] for row in line_rows if row["baseline_unit_cost"] is not None]
    margins = [row["gross_margin_pct"] for row in line_rows if row["gross_margin_pct"] is not None]
    cost_changes = [row["cost_change_pct"] for row in line_rows if row["cost_change_pct"] is not None]
    res_confs = [row["resolution_confidence"] for row in line_rows if row["resolution_confidence"] is not None]

    total_effective_cost = _round_two(sum(effective_costs, Decimal("0.00")))
    total_queued_cost = _round_two(sum(queued_costs, Decimal("0.00")))
    avg_queued_cost = (
        _round_two(sum(queued_costs, Decimal("0")) / Decimal(len(queued_costs)))
        if queued_costs
        else Decimal("0.00")
    )
    total_baseline_cost = _round_two(sum(baseline_costs, Decimal("0.00")))
    avg_resolution_confidence = (
        _round_four(sum(res_confs, Decimal("0")) / Decimal(len(res_confs)))
        if res_confs
        else Decimal("0.0000")
    )
    avg_gross_margin_pct: Decimal | str = (
        _round_two(sum(margins, Decimal("0")) / Decimal(len(margins)))
        if margins
        else NO_MRP_MARGIN_LABEL
    )
    avg_cost_change_pct = (
        _round_two(sum(cost_changes, Decimal("0")) / Decimal(len(cost_changes))) if cost_changes else None
    )

    missing_mrp_count = sum(1 for row in line_rows if row["mrp_missing"])
    cost_spike_count = sum(1 for row in line_rows if "cost_spike" in row["anomaly_flags"].split(";"))
    low_margin_count = sum(1 for row in line_rows if "low_gross_margin" in row["anomaly_flags"].split(";"))

    return [
        {"metric": "total_items", "value": total_items},
        {"metric": "matched_count", "value": matched_count},
        {"metric": "approved_count", "value": approved_count},
        {"metric": "anomaly_flagged_count", "value": anomaly_flagged_count},
        {"metric": "review_queued_count", "value": review_queued_count},
        {"metric": "unmatched_catalog_gap_count", "value": unmatched_catalog_gap_count},
        {"metric": "pending_count", "value": pending_count},
        {"metric": "cumulative_pending_count", "value": cumulative_pending_count},
        {"metric": "pending_review_queue_count", "value": pending_review_queue_count},
        {"metric": "total_effective_unit_cost", "value": total_effective_cost},
        {"metric": "total_queued_unit_cost", "value": total_queued_cost},
        {"metric": "avg_queued_unit_cost", "value": avg_queued_cost},
        {"metric": "total_baseline_unit_cost", "value": total_baseline_cost},
        {"metric": "avg_resolution_confidence", "value": avg_resolution_confidence},
        {"metric": "avg_gross_margin_pct", "value": avg_gross_margin_pct},
        {"metric": "avg_cost_change_pct", "value": avg_cost_change_pct},
        {"metric": "missing_mrp_count", "value": missing_mrp_count},
        {"metric": "cost_spike_count", "value": cost_spike_count},
        {"metric": "low_margin_count", "value": low_margin_count},
    ]


def export_to_csv_bytes(
    rows: Sequence[Mapping[str, Any]],
    *,
    columns: Sequence[str],
) -> bytes:
    """Serialize rows into UTF-8 BOM CSV bytes preserving exact Decimal string representations."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({col: _format_csv_cell(row.get(col)) for col in columns})
    return buffer.getvalue().encode("utf-8-sig")


def _write_sheet(ws: Any, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    header_font = Font(bold=True)
    ws.append(list(columns))
    for col_idx in range(1, len(columns) + 1):
        ws.cell(row=1, column=col_idx).font = header_font

    for row_idx, row in enumerate(rows, start=2):
        metric_name = str(row.get("metric") or "")
        for col_idx, col_name in enumerate(columns, start=1):
            value = row.get(col_name)
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            if isinstance(value, Decimal):
                if col_name == "value" and metric_name in _FOUR_DP_SUMMARY_METRICS:
                    cell.number_format = "0.0000"
                elif col_name in _TWO_DP_COLUMNS or col_name == "value":
                    cell.number_format = "0.00"
                elif col_name in _FOUR_DP_COLUMNS:
                    cell.number_format = "0.0000"

    ws.freeze_panes = "A2"
    for col_idx, col_name in enumerate(columns, start=1):
        max_len = len(str(col_name))
        for row in rows:
            cell_val = row.get(col_name)
            if cell_val is not None:
                max_len = max(max_len, len(_format_csv_cell(cell_val)))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 3, 12), 45)


def export_to_xlsx_bytes(
    processed_items: Sequence[Any],
    review_queue_items: Sequence[Any],
    *,
    universal_analytics: Any = None,
    batch_id: str | None = None,
) -> bytes:
    """Build Excel workbook (telemetry mode omits brand_summary and adds supplier/category summaries)."""
    workbook = Workbook()
    catalog_applicability = "CATALOG_APPLICABLE"
    analysis_mode = "invoice_reconciliation"
    if universal_analytics is not None:
        profile = _as_dict(_as_dict(universal_analytics).get("profile"))
        catalog_applicability = str(profile.get("catalog_applicability") or "CATALOG_APPLICABLE")
        analysis_mode = str(profile.get("analysis_mode") or "invoice_reconciliation")

    line_ws = workbook.active
    line_ws.title = "line_items"
    _write_sheet(line_ws, LINE_ITEMS_COLUMNS, build_line_items_rows(processed_items))

    summary_ws = workbook.create_sheet(title="analytics_summary")
    _write_sheet(
        summary_ws,
        ANALYTICS_SUMMARY_COLUMNS,
        build_analytics_summary_rows(processed_items, review_queue_items, batch_id=batch_id),
    )

    if analysis_mode == "supply_chain_telemetry":
        supplier_ws = workbook.create_sheet(title="supplier_summary")
        _write_sheet(
            supplier_ws,
            SUPPLIER_SUMMARY_COLUMNS,
            build_supplier_summary_rows(universal_analytics),
        )
        category_ws = workbook.create_sheet(title="category_summary")
        _write_sheet(
            category_ws,
            CATEGORY_SUMMARY_COLUMNS,
            build_category_summary_rows(universal_analytics),
        )
    else:
        brand_ws = workbook.create_sheet(title="brand_summary")
        _write_sheet(brand_ws, BRAND_SUMMARY_COLUMNS, build_brand_summary_rows(processed_items))

    queue_ws = workbook.create_sheet(title="review_queue")
    _write_sheet(
        queue_ws,
        REVIEW_QUEUE_COLUMNS,
        build_review_queue_rows(review_queue_items, catalog_applicability=catalog_applicability),
    )

    if universal_analytics is not None:
        profile_ws = workbook.create_sheet(title="document_profile")
        _write_sheet(
            profile_ws,
            DOCUMENT_PROFILE_COLUMNS,
            build_document_profile_rows(universal_analytics),
        )
        numeric_ws = workbook.create_sheet(title="numeric_summary")
        _write_sheet(
            numeric_ws,
            NUMERIC_SUMMARY_COLUMNS,
            build_numeric_summary_rows(universal_analytics),
        )
        rollup_rows = build_sheet_rollup_rows(universal_analytics)
        if rollup_rows:
            rollup_ws = workbook.create_sheet(title="sheet_rollups")
            _write_sheet(rollup_ws, NUMERIC_SUMMARY_COLUMNS, rollup_rows)

    out = io.BytesIO()
    workbook.save(out)
    return out.getvalue()


__all__ = [
    "ANALYTICS_SUMMARY_COLUMNS",
    "BRAND_SUMMARY_COLUMNS",
    "CATEGORY_SUMMARY_COLUMNS",
    "DOCUMENT_PROFILE_COLUMNS",
    "LINE_ITEMS_COLUMNS",
    "NO_MRP_MARGIN_LABEL",
    "NUMERIC_SUMMARY_COLUMNS",
    "REVIEW_QUEUE_COLUMNS",
    "SUPPLIER_SUMMARY_COLUMNS",
    "build_analytics_summary_rows",
    "build_brand_summary_rows",
    "build_category_summary_rows",
    "build_document_profile_rows",
    "build_entity_summary_rows",
    "build_line_items_rows",
    "build_numeric_summary_rows",
    "build_review_queue_rows",
    "build_sheet_rollup_rows",
    "build_supplier_summary_rows",
    "export_to_csv_bytes",
    "export_to_xlsx_bytes",
]
