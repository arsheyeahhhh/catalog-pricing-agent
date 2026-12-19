"""Deterministic UTF-8 CSV and multi-sheet Excel (.xlsx) analytics exporters."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

MONEY_QUANT = Decimal("0.01")
RATIO_QUANT = Decimal("0.0001")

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
    "baseline_unit_cost",
    "effective_mrp",
    "catalog_unit_mrp",
    "gross_margin_ratio",
    "gross_margin_pct",
    "cost_change_pct",
    "margin_drift_pct",
    "anomaly_flags",
    "review_reasons",
]

ANALYTICS_SUMMARY_COLUMNS: list[str] = ["metric", "value"]

REVIEW_QUEUE_COLUMNS: list[str] = [
    "filename",
    "created_at",
    "brand",
    "product_name",
    "variant_or_shade",
    "source_modality",
    "ocr_confidence",
    "decision",
    "confidence",
    "best_candidate_sku",
    "unit_cost",
    "mrp",
    "review_reasons",
]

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
}
_FOUR_DP_COLUMNS = {
    "gross_margin_ratio",
    "ocr_confidence",
    "extraction_confidence",
    "resolution_confidence",
    "confidence",
}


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
                "effective_unit_cost": _to_decimal(pricing.get("effective_unit_cost")),
                "baseline_unit_cost": _to_decimal(pricing.get("baseline_unit_cost")),
                "effective_mrp": _to_decimal(pricing.get("effective_mrp")),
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


def build_review_queue_rows(review_queue_items: Sequence[Any]) -> list[dict[str, Any]]:
    """Flatten pending review-queue entries into export rows."""
    rows: list[dict[str, Any]] = []
    for raw_entry in review_queue_items:
        entry = _as_dict(raw_entry)
        product = _as_dict(entry.get("product"))
        resolution = _as_dict(entry.get("resolution"))
        best_match = _as_dict(resolution.get("best_match"))
        reasons = resolution.get("review_reasons") or []

        rows.append(
            {
                "filename": entry.get("filename"),
                "created_at": entry.get("created_at"),
                "brand": product.get("brand"),
                "product_name": product.get("product_name"),
                "variant_or_shade": product.get("variant_or_shade"),
                "source_modality": product.get("source_modality", "native_text"),
                "ocr_confidence": _to_decimal(product.get("ocr_confidence")),
                "decision": resolution.get("decision"),
                "confidence": _to_decimal(resolution.get("confidence")),
                "best_candidate_sku": best_match.get("sku_id"),
                "unit_cost": _to_decimal(product.get("unit_cost")),
                "mrp": _to_decimal(product.get("mrp")),
                "review_reasons": ";".join(str(r) for r in reasons),
            }
        )
    return rows


def build_analytics_summary_rows(
    processed_items: Sequence[Any],
    review_queue_items: Sequence[Any],
) -> list[dict[str, Any]]:
    """Compute deterministic Decimal KPIs across processed lines and pending review queue."""
    line_rows = build_line_items_rows(processed_items)

    total_items = len(line_rows)
    matched_count = sum(1 for row in line_rows if row["resolution_decision"] == "MATCH")
    approved_count = sum(1 for row in line_rows if row["final_status"] == "APPROVED")
    anomaly_flagged_count = sum(1 for row in line_rows if row["final_status"] == "ANOMALY_FLAGGED")
    review_queued_count = sum(1 for row in line_rows if row["final_status"] == "REVIEW_QUEUED")
    pending_review_queue_count = len(review_queue_items)

    effective_costs = [row["effective_unit_cost"] for row in line_rows if row["effective_unit_cost"] is not None]
    baseline_costs = [row["baseline_unit_cost"] for row in line_rows if row["baseline_unit_cost"] is not None]
    margins = [row["gross_margin_pct"] for row in line_rows if row["gross_margin_pct"] is not None]
    cost_changes = [row["cost_change_pct"] for row in line_rows if row["cost_change_pct"] is not None]

    total_effective_cost = _round_two(sum(effective_costs, Decimal("0.00")))
    total_baseline_cost = _round_two(sum(baseline_costs, Decimal("0.00")))
    avg_gross_margin_pct = (
        _round_two(sum(margins, Decimal("0")) / Decimal(len(margins))) if margins else None
    )
    avg_cost_change_pct = (
        _round_two(sum(cost_changes, Decimal("0")) / Decimal(len(cost_changes))) if cost_changes else None
    )

    missing_mrp_count = sum(1 for row in line_rows if "missing_mrp" in row["anomaly_flags"].split(";"))
    cost_spike_count = sum(1 for row in line_rows if "cost_spike" in row["anomaly_flags"].split(";"))
    low_margin_count = sum(1 for row in line_rows if "low_gross_margin" in row["anomaly_flags"].split(";"))

    return [
        {"metric": "total_items", "value": total_items},
        {"metric": "matched_count", "value": matched_count},
        {"metric": "approved_count", "value": approved_count},
        {"metric": "anomaly_flagged_count", "value": anomaly_flagged_count},
        {"metric": "review_queued_count", "value": review_queued_count},
        {"metric": "pending_review_queue_count", "value": pending_review_queue_count},
        {"metric": "total_effective_unit_cost", "value": total_effective_cost},
        {"metric": "total_baseline_unit_cost", "value": total_baseline_cost},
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
        for col_idx, col_name in enumerate(columns, start=1):
            value = row.get(col_name)
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            if isinstance(value, Decimal):
                if col_name in _TWO_DP_COLUMNS or col_name == "value":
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
    """Build a 3-sheet Excel workbook (line_items, analytics_summary, review_queue)."""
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

    queue_ws = workbook.create_sheet(title="review_queue")
    _write_sheet(queue_ws, REVIEW_QUEUE_COLUMNS, build_review_queue_rows(review_queue_items))

    out = io.BytesIO()
    workbook.save(out)
    return out.getvalue()


__all__ = [
    "ANALYTICS_SUMMARY_COLUMNS",
    "LINE_ITEMS_COLUMNS",
    "REVIEW_QUEUE_COLUMNS",
    "build_analytics_summary_rows",
    "build_line_items_rows",
    "build_review_queue_rows",
    "export_to_csv_bytes",
    "export_to_xlsx_bytes",
]
