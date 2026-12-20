"""Document-agnostic deterministic Decimal analytics and reconciliation engine."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.ingestion.models import AnalysisMode, ParsedDocument

MONEY_QUANT = Decimal("0.01")
RATIO_QUANT = Decimal("0.0001")
RECONCILIATION_TOLERANCE = Decimal("0.05")

CatalogApplicability = Literal["CATALOG_APPLICABLE", "CATALOG_NOT_APPLICABLE"]
ReconciliationStatus = Literal["RECONCILED", "DISCREPANCY", "INSUFFICIENT_DATA"]


class DocumentProfile(BaseModel):
    """High-level metadata profile for any uploaded bill, invoice, receipt, or spreadsheet."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    file_format: str
    document_type: str
    source_modality: str
    parser_stage: str
    parse_status: str
    warnings: list[str] = Field(default_factory=list)
    sheet_names: list[str] = Field(default_factory=list)
    page_count: int | None = None
    row_count: int = 0
    currency: str = "INR"
    vendor_name: str | None = None
    date_min: str | None = None
    date_max: str | None = None
    catalog_applicability: CatalogApplicability
    analysis_mode: AnalysisMode = "invoice_reconciliation"
    has_time_axis: bool = False


class SpendRollupEntry(BaseModel):
    """Deterministic spend rollup bucket for a vendor, brand, category, or line item."""

    model_config = ConfigDict(extra="forbid")

    label: str
    line_count: int
    total_spend: Decimal
    avg_spend: Decimal
    share_pct: Decimal


class ReconciliationSummary(BaseModel):
    """Deterministic subtotal, tax, discount, and grand-total reconciliation."""

    model_config = ConfigDict(extra="forbid")

    currency: str = "INR"
    computed_line_sum: Decimal
    reported_subtotal: Decimal | None = None
    reported_tax: Decimal | None = None
    reported_discount: Decimal | None = None
    reported_grand_total: Decimal | None = None
    expected_grand_total: Decimal | None = None
    reconciliation_diff: Decimal | None = None
    status: ReconciliationStatus


class NumericColumnStat(BaseModel):
    """Exact Decimal descriptive statistics for a numeric column."""

    model_config = ConfigDict(extra="forbid")

    column: str
    unit: Literal["currency", "ratio", "pct", "count", "units", "days"] = "currency"
    count: int
    sum: Decimal | None = None
    min: Decimal
    median: Decimal
    mean: Decimal
    max: Decimal


class OperationalGroupSummary(BaseModel):
    """Exact Decimal rollup for supply-chain telemetry grouped by category or supplier."""

    model_config = ConfigDict(extra="forbid")

    group_key: str
    sku_count: int
    revenue_sum: Decimal = Decimal("0.00")
    costs_sum: Decimal = Decimal("0.00")
    units_sold_sum: Decimal = Decimal("0.00")
    stock_sum: Decimal = Decimal("0.00")
    avg_defect_rate: Decimal | None = None


class UniversalAnalytics(BaseModel):
    """Combined document-agnostic analytics generated for every upload."""

    model_config = ConfigDict(extra="forbid")

    profile: DocumentProfile
    spend_by_vendor: list[SpendRollupEntry] = Field(default_factory=list)
    spend_by_category: list[SpendRollupEntry] = Field(default_factory=list)
    top_line_items: list[SpendRollupEntry] = Field(default_factory=list)
    category_summary: list[OperationalGroupSummary] = Field(default_factory=list)
    supplier_summary: list[OperationalGroupSummary] = Field(default_factory=list)
    reconciliation: ReconciliationSummary
    numeric_stats: list[NumericColumnStat] = Field(default_factory=list)
    summary_rollups: list[NumericColumnStat] = Field(default_factory=list)
    quality_flags: list[str] = Field(default_factory=list)


def _round_money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def _round_four(value: Decimal) -> Decimal:
    return value.quantize(RATIO_QUANT, rounding=ROUND_HALF_UP)


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="python")
    return {}


_ID_NON_ALPHA_RE = re.compile(r"[^a-z0-9]+")
_ID_EXACT_HEADERS = {
    "s_no",
    "sl_no",
    "sr_no",
    "sno",
    "row",
    "row_no",
    "row_num",
    "index",
    "seq",
    "line_no",
    "item_no",
    "item_num",
    "item_number",
    "order_id",
    "order_no",
    "order_num",
    "order_number",
    "invoice_no",
    "invoice_id",
    "po_no",
    "po_number",
    "warehouse_code",
    "cwh",
    "nd_code",
    "sku_id",
    "sku_code",
    "hsn_code",
}
_ID_TOKENS = {
    "sku",
    "hsn",
    "sac",
    "ean",
    "upc",
    "gtin",
    "isbn",
    "barcode",
    "code",
    "gstin",
    "awb",
    "tracking",
    "pin",
    "pincode",
    "zip",
    "zipcode",
    "phone",
    "mobile",
    "serial",
}


def _is_identifier_column(column: str) -> bool:
    """Return True for SKU/HSN/Item#/order/barcode/code columns excluded from numeric stats."""
    raw = column.rsplit(".", 1)[-1].strip() if "." in column and not column.strip().lower().startswith(("s.no", "sl.no", "sr.no")) else column.strip()
    if not raw or raw in {"#", "№", "No.", "no."}:
        return True
    if "#" in raw and any(tok in raw.lower() for tok in ("item", "order", "inv", "bill", "po", "ref", "sr", "sl", "s.no", "sno")):
        return True
    norm = _ID_NON_ALPHA_RE.sub("_", raw.lower()).strip("_")
    if not norm or norm in _ID_EXACT_HEADERS:
        return True
    tokens = set(norm.split("_"))
    if tokens & _ID_TOKENS:
        return True
    return norm.endswith(("_id", "_no", "_num", "_number", "_code")) and not norm.startswith("line_")


def _infer_numeric_unit(
    column: str, values: Sequence[Decimal]
) -> Literal["currency", "ratio", "pct", "count", "units", "days"]:
    col_l = column.rsplit(".", 1)[-1].strip().lower()
    # 1. Explicit duration columns (days)
    if any(
        tok in col_l
        for tok in ("lead time", "lead_time", "shipping time", "shipping_time", "manufacturing lead")
    ):
        return "days"
    # 2. Explicit percentage / ratio / defect rate columns (sum suppressed downstream)
    if any(
        tok in col_l
        for tok in (
            "defect rate",
            "defect_rate",
            "margin",
            "discount_pct",
            "tax_rate",
            "rate_pct",
            "percent",
            "pct",
            "%",
            "ratio",
            "share",
        )
    ):
        if values and all(Decimal("0") <= v <= Decimal("1") for v in values) and (
            "ratio" in col_l or any(Decimal("0") < v < Decimal("1") for v in values)
        ):
            return "ratio"
        return "pct"
    # 3. Operational quantity / inventory unit columns
    if any(
        tok in col_l
        for tok in (
            "availability",
            "stock level",
            "stock_level",
            "order quantit",
            "order_quantit",
            "production volume",
            "production_volume",
            "products sold",
            "products_sold",
            "units sold",
            "units_sold",
        )
    ):
        return "units"
    # 4. Explicit currency / monetary columns
    if any(
        tok in col_l
        for tok in ("price", "revenue", "manufacturing cost", "shipping cost", "costs", "amount", "total", "mrp")
    ):
        return "currency"
    # 5. General count fallback
    if any(tok in col_l for tok in ("qty", "quantity", "count", "units", "pack", "serial", "row", "line", "nos", "hours")):
        return "count"
    return "currency"


def compute_decimal_stats(column: str, values: Sequence[Decimal]) -> NumericColumnStat:
    """Compute exact Decimal count, min, median, mean, max (and sum for additive units only)."""
    ordered = sorted(values)
    count = len(ordered)
    total = sum(ordered, Decimal("0"))
    mean = total / Decimal(count)
    mid = count // 2
    if count % 2 == 1:
        median = ordered[mid]
    else:
        median = (ordered[mid - 1] + ordered[mid]) / Decimal("2")

    unit = _infer_numeric_unit(column, ordered)
    quant = _round_four if unit == "ratio" else _round_money
    sum_value: Decimal | None = None if unit in {"ratio", "pct"} else quant(total)
    return NumericColumnStat(
        column=column,
        unit=unit,
        count=count,
        sum=sum_value,
        min=quant(ordered[0]),
        median=quant(median),
        mean=quant(mean),
        max=quant(ordered[-1]),
    )


def _build_rollup(buckets: dict[str, list[Decimal]], grand_sum: Decimal) -> list[SpendRollupEntry]:
    entries: list[SpendRollupEntry] = []
    for label, amounts in buckets.items():
        total = _round_money(sum(amounts, Decimal("0")))
        avg = _round_money(total / Decimal(len(amounts)))
        share = (
            _round_money((total / grand_sum) * Decimal("100"))
            if grand_sum > Decimal("0")
            else Decimal("0.00")
        )
        entries.append(
            SpendRollupEntry(
                label=label,
                line_count=len(amounts),
                total_spend=total,
                avg_spend=avg,
                share_pct=share,
            )
        )
    entries.sort(key=lambda e: (-e.total_spend, e.label.lower()))
    return entries


def _build_operational_group_summary(
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    key_field: str,
) -> list[OperationalGroupSummary]:
    buckets: dict[str, dict[str, Any]] = {}
    for row in raw_rows:
        label = str(row.get(key_field) or "Unknown").strip() or "Unknown"
        bucket = buckets.setdefault(
            label,
            {
                "sku_codes": set(),
                "row_count": 0,
                "revenue_sum": Decimal("0"),
                "costs_sum": Decimal("0"),
                "units_sold_sum": Decimal("0"),
                "stock_sum": Decimal("0"),
                "defect_rates": [],
            },
        )
        bucket["row_count"] += 1
        sku_code = row.get("source_sku_code")
        if sku_code:
            bucket["sku_codes"].add(str(sku_code))
        for src_key, dst_key in (
            ("revenue", "revenue_sum"),
            ("costs", "costs_sum"),
            ("units_sold", "units_sold_sum"),
            ("stock", "stock_sum"),
        ):
            val = row.get(src_key)
            if val is not None:
                bucket[dst_key] += Decimal(str(val))
        defect = row.get("defect_rate")
        if defect is not None:
            bucket["defect_rates"].append(Decimal(str(defect)))

    summaries: list[OperationalGroupSummary] = []
    for label, b in buckets.items():
        sku_count = len(b["sku_codes"]) if b["sku_codes"] else b["row_count"]
        defects: list[Decimal] = b["defect_rates"]
        avg_defect = (
            _round_four(sum(defects, Decimal("0")) / Decimal(len(defects)))
            if defects
            else None
        )
        summaries.append(
            OperationalGroupSummary(
                group_key=label,
                sku_count=sku_count,
                revenue_sum=_round_money(b["revenue_sum"]),
                costs_sum=_round_money(b["costs_sum"]),
                units_sold_sum=_round_money(b["units_sold_sum"]),
                stock_sum=_round_money(b["stock_sum"]),
                avg_defect_rate=avg_defect,
            )
        )
    summaries.sort(key=lambda s: (-s.revenue_sum, s.group_key.lower()))
    return summaries


def _determine_catalog_applicability(
    doc: ParsedDocument,
    processed_items: Sequence[Any],
) -> CatalogApplicability:
    if doc.analysis_mode == "supply_chain_telemetry":
        return "CATALOG_NOT_APPLICABLE"
    if doc.document_type in {"catalog_invoice", "order_summary"} or doc.is_catalog_like:
        return "CATALOG_APPLICABLE"
    for raw_item in processed_items:
        item = _as_dict(raw_item)
        resolution = _as_dict(item.get("resolution"))
        if resolution.get("decision") == "MATCH":
            return "CATALOG_APPLICABLE"
    return "CATALOG_NOT_APPLICABLE"


def _build_reconciliation(doc: ParsedDocument, computed_line_sum: Decimal) -> ReconciliationSummary:
    totals = doc.summary_totals
    sub = _round_money(totals.subtotal) if totals.subtotal is not None else None
    tax = _round_money(totals.tax_amount) if totals.tax_amount is not None else None
    disc = _round_money(totals.discount_amount) if totals.discount_amount is not None else None
    grand = _round_money(totals.grand_total) if totals.grand_total is not None else None

    expected_grand: Decimal | None = None
    diff: Decimal | None = None
    status: ReconciliationStatus = "INSUFFICIENT_DATA"

    base_sub = sub if sub is not None else (computed_line_sum if computed_line_sum > Decimal("0") else None)
    if base_sub is not None and (tax is not None or disc is not None or grand is not None):
        expected_grand = _round_money(
            base_sub + (tax or Decimal("0.00")) - (disc or Decimal("0.00"))
        )

    if grand is not None and expected_grand is not None:
        diff = _round_money(grand - expected_grand)
        status = "RECONCILED" if abs(diff) <= RECONCILIATION_TOLERANCE else "DISCREPANCY"
    elif sub is not None and computed_line_sum > Decimal("0"):
        diff = _round_money(sub - computed_line_sum)
        status = "RECONCILED" if abs(diff) <= RECONCILIATION_TOLERANCE else "DISCREPANCY"

    return ReconciliationSummary(
        currency=doc.currency,
        computed_line_sum=_round_money(computed_line_sum),
        reported_subtotal=sub,
        reported_tax=tax,
        reported_discount=disc,
        reported_grand_total=grand,
        expected_grand_total=expected_grand,
        reconciliation_diff=diff,
        status=status,
    )


def build_document_analytics(
    doc: ParsedDocument,
    processed_items: Sequence[Any] = (),
) -> UniversalAnalytics:
    """Build deterministic universal analytics for any parsed document."""
    catalog_applicability = _determine_catalog_applicability(doc, processed_items)
    dates = sorted(d for d in doc.date_values if d)
    if doc.summary_totals.invoice_date and doc.summary_totals.invoice_date not in dates:
        dates.append(doc.summary_totals.invoice_date)
        dates.sort()

    has_time_axis = bool(dates)
    profile = DocumentProfile(
        filename=doc.filename,
        file_format=doc.file_format,
        document_type=doc.document_type,
        source_modality=doc.source_modality,
        parser_stage=doc.parser_stage,
        parse_status=doc.parse_status,
        warnings=list(doc.warnings),
        sheet_names=list(doc.sheet_names),
        page_count=doc.page_count,
        row_count=len(doc.products) if doc.products else len(doc.raw_rows),
        currency=doc.currency,
        vendor_name=doc.vendor_name,
        date_min=dates[0] if dates else None,
        date_max=dates[-1] if dates else None,
        catalog_applicability=catalog_applicability,
        analysis_mode=doc.analysis_mode,
        has_time_axis=has_time_axis,
    )

    vendor_buckets: dict[str, list[Decimal]] = {}
    category_buckets: dict[str, list[Decimal]] = {}
    line_buckets: dict[str, list[Decimal]] = {}
    computed_line_sum = Decimal("0.00")

    if doc.raw_rows:
        for row in doc.raw_rows:
            amount = Decimal(str(row.get("line_total") or row.get("unit_cost") or "0"))
            vendor = str(row.get("brand") or doc.vendor_name or "Unknown").strip() or "Unknown"
            category = str(row.get("category") or "Uncategorized").strip() or "Uncategorized"
            item_name = str(row.get("product_name") or vendor).strip() or vendor
            vendor_buckets.setdefault(vendor, []).append(amount)
            category_buckets.setdefault(category, []).append(amount)
            line_buckets.setdefault(item_name, []).append(amount)
            computed_line_sum += amount
    else:
        for prod in doc.products:
            amount = Decimal(str(prod.unit_cost))
            vendor = prod.brand or doc.vendor_name or "Unknown"
            vendor_buckets.setdefault(vendor, []).append(amount)
            category_buckets.setdefault("Uncategorized", []).append(amount)
            line_buckets.setdefault(prod.product_name, []).append(amount)
            computed_line_sum += amount

    reconciliation = _build_reconciliation(doc, computed_line_sum)

    numeric_stats: list[NumericColumnStat] = []
    if doc.numeric_columns:
        for col_name, vals in doc.numeric_columns.items():
            if vals and not _is_identifier_column(col_name):
                numeric_stats.append(compute_decimal_stats(col_name, vals))
    elif doc.products:
        numeric_stats.append(
            compute_decimal_stats("unit_cost", [p.unit_cost for p in doc.products])
        )
        numeric_stats.append(
            compute_decimal_stats("pack_quantity", [Decimal(p.pack_quantity) for p in doc.products])
        )
        mrps = [p.mrp for p in doc.products if p.mrp is not None]
        if mrps:
            numeric_stats.append(compute_decimal_stats("mrp", mrps))

    summary_rollups: list[NumericColumnStat] = []
    for col_name, vals in doc.summary_numeric_columns.items():
        if vals:
            summary_rollups.append(compute_decimal_stats(col_name, vals))

    quality_flags: list[str] = []
    if doc.parse_status == "PARTIAL_PARSE":
        quality_flags.append("partial_parse")
    if reconciliation.status == "DISCREPANCY":
        quality_flags.append("reconciliation_discrepancy")
    if doc.products and all(p.mrp is None for p in doc.products):
        quality_flags.append("all_mrp_missing")
    if not dates:
        quality_flags.append("missing_dates")
        quality_flags.append("non_time_series")
    if doc.products and any(not p.variant_or_shade for p in doc.products):
        quality_flags.append("missing_variants")

    is_telemetry = doc.analysis_mode == "supply_chain_telemetry"
    category_summary = (
        _build_operational_group_summary(doc.raw_rows, key_field="category")
        if is_telemetry
        else []
    )
    supplier_summary = (
        _build_operational_group_summary(doc.raw_rows, key_field="supplier_name")
        if is_telemetry
        else []
    )

    return UniversalAnalytics(
        profile=profile,
        spend_by_vendor=_build_rollup(vendor_buckets, computed_line_sum),
        spend_by_category=_build_rollup(category_buckets, computed_line_sum),
        top_line_items=_build_rollup(line_buckets, computed_line_sum)[:10],
        category_summary=category_summary,
        supplier_summary=supplier_summary,
        reconciliation=reconciliation,
        numeric_stats=numeric_stats,
        summary_rollups=summary_rollups,
        quality_flags=quality_flags,
    )


__all__ = [
    "CatalogApplicability",
    "DocumentProfile",
    "NumericColumnStat",
    "OperationalGroupSummary",
    "RECONCILIATION_TOLERANCE",
    "ReconciliationStatus",
    "ReconciliationSummary",
    "SpendRollupEntry",
    "UniversalAnalytics",
    "build_document_analytics",
    "compute_decimal_stats",
]
