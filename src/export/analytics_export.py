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
    "brand",
    "product_name",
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

REVIEW_QUEUE_COLUMNS: list[str] = [
    "filename",
    "occurrence_count",
    "created_at",
    "updated_at",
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
}
_FOUR_DP_COLUMNS = {
    "gross_margin_ratio",
    "ocr_confidence",
    "extraction_confidence",
    "resolution_confidence",
    "confidence",
    "avg_confidence",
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

        rows.append(
            {
                "sku_id": pricing.get("sku_id") or best_match.get("sku_id"),
                "brand": product.get("brand"),
                "product_name": product.get("product_name"),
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


def _classify_catalog_status(product: Mapping[str, Any], reasons: Sequence[Any]) -> str:
    reason_set = {str(r).strip().lower() for r in reasons if r}
    brand = str(product.get("brand") or "").strip()
    product_name = str(product.get("product_name") or "").strip()
    if not brand or not product_name or (reason_set & _PARSE_ERROR_REASONS):
        return "PARSE_ERROR"
    return "CATALOG_GAP"


def build_review_queue_rows(review_queue_items: Sequence[Any]) -> list[dict[str, Any]]:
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
                "filename": entry.get("filename"),
                "occurrence_count": int(entry.get("occurrence_count") or 1),
                "created_at": entry.get("created_at"),
                "updated_at": entry.get("updated_at") or entry.get("created_at"),
                "brand": product.get("brand"),
                "product_name": product.get("product_name"),
                "variant_or_shade": product.get("variant_or_shade"),
                "source_modality": product.get("source_modality", "native_text"),
                "ocr_confidence": _to_decimal(product.get("ocr_confidence")),
                "decision": resolution.get("decision"),
                "catalog_status": _classify_catalog_status(product, reasons),
                "confidence": _to_decimal(resolution.get("confidence")),
                "best_candidate_sku": best_match.get("sku_id"),
                "unit_cost": _to_decimal(product.get("unit_cost")),
                "mrp": _to_decimal(product.get("mrp")),
                "review_reasons": ";".join(str(r) for r in reasons),
            }
        )
    return rows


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


def build_analytics_summary_rows(
    processed_items: Sequence[Any],
    review_queue_items: Sequence[Any],
) -> list[dict[str, Any]]:
    """Compute deterministic Decimal KPIs across processed lines and pending review queue."""
    line_rows = build_line_items_rows(processed_items)
    dedup_queue_rows = build_review_queue_rows(review_queue_items)

    total_items = len(line_rows)
    matched_count = sum(1 for row in line_rows if row["resolution_decision"] == "MATCH")
    approved_count = sum(1 for row in line_rows if row["final_status"] == "APPROVED")
    anomaly_flagged_count = sum(1 for row in line_rows if row["final_status"] == "ANOMALY_FLAGGED")
    review_queued_count = sum(1 for row in line_rows if row["final_status"] == "REVIEW_QUEUED")
    pending_review_queue_count = len(dedup_queue_rows)
    unmatched_catalog_gap_count = sum(1 for row in line_rows if row["resolution_decision"] == "NEW_SKU")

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
) -> bytes:
    """Build a 4-sheet Excel workbook (line_items, analytics_summary, brand_summary, review_queue)."""
    workbook = Workbook()

    line_ws = workbook.active
    line_ws.title = "line_items"
    _write_sheet(line_ws, LINE_ITEMS_COLUMNS, build_line_items_rows(processed_items))

    summary_ws = workbook.create_sheet(title="analytics_summary")
    _write_sheet(
        summary_ws,
        ANALYTICS_SUMMARY_COLUMNS,
        build_analytics_summary_rows(processed_items, review_queue_items),
    )

    brand_ws = workbook.create_sheet(title="brand_summary")
    _write_sheet(brand_ws, BRAND_SUMMARY_COLUMNS, build_brand_summary_rows(processed_items))

    queue_ws = workbook.create_sheet(title="review_queue")
    _write_sheet(queue_ws, REVIEW_QUEUE_COLUMNS, build_review_queue_rows(review_queue_items))

    out = io.BytesIO()
    workbook.save(out)
    return out.getvalue()


__all__ = [
    "ANALYTICS_SUMMARY_COLUMNS",
    "BRAND_SUMMARY_COLUMNS",
    "LINE_ITEMS_COLUMNS",
    "NO_MRP_MARGIN_LABEL",
    "REVIEW_QUEUE_COLUMNS",
    "build_analytics_summary_rows",
    "build_brand_summary_rows",
    "build_line_items_rows",
    "build_review_queue_rows",
    "export_to_csv_bytes",
    "export_to_xlsx_bytes",
]
