"""Universal CSV, .xlsx, and .xls ingestion with header-role inference and Decimal normalization."""

from __future__ import annotations

import csv
import io
import re
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from src.extraction.schemas import NormalizedProduct
from src.ingestion.errors import InvoiceParseError
from src.ingestion.models import DocumentSummaryTotals, ParsedDocument

SPREADSHEET_EXTENSIONS = {".xlsx", ".xls"}

MONEY_QUANT = Decimal("0.01")
_CURRENCY_SYMBOLS = {
    "₹": "INR",
    "rs.": "INR",
    "rs": "INR",
    "inr": "INR",
    "$": "USD",
    "usd": "USD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
}
_CURRENCY_PREFIX_RE = re.compile(r"^(?:INR|Rs\.?|USD|EUR|GBP|₹|\$|€|£)\s*", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DMY_DATE_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")
_TEXT_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*,?\s+(\d{4})\b",
    re.IGNORECASE,
)
_MONTH_MAP = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_NON_ALPHA_RE = re.compile(r"[^a-z0-9]+")
_SUMMARY_SHEET_NAME_RE = re.compile(
    r"\b(?:summary|analytics|overview|totals?|dashboard|kpi|pivot|notes?|readme)\b",
    re.IGNORECASE,
)
_NON_ITEM_ROW_RE = re.compile(
    r"(?:^(?:grand\s+total|sub[\s-]?total|totals?|order\s+fee|shipping(?:\s+fee)?|handling(?:\s+fee)?|"
    r"delivery(?:\s+fee)?|platform(?:\s+fee)?|cod\s+charge|gift\s*wrap(?:\s+charge)?|tax\s+amount|"
    r"round\s*off|net\s+payable|amount\s+due|balance\s+due|note\s*:|free\s+gift|promo\s+gift)\b"
    r"|\(\s*free\s+gift\s*\))",
    re.IGNORECASE,
)
_SEPARATOR_TEXT_RE = re.compile(r"^[\s\-=_*•·|/\\:;,.'\"()\[\]{}]+$")


def is_summary_sheet(sheet_name: str) -> bool:
    """Return True for rollup/analytics/overview sheets rather than line-item tables."""
    return bool(_SUMMARY_SHEET_NAME_RE.search(str(sheet_name or "").strip()))


# ---------------------------------------------------------------------------
# Supply-chain / operational telemetry schema detection & row parsing
# ---------------------------------------------------------------------------
_SUPPLY_CHAIN_OPERATIONAL_HEADERS = {
    "product_type",
    "sku",
    "supplier_name",
    "number_of_products_sold",
    "revenue_generated",
    "stock_levels",
    "lead_times",
    "lead_time",
    "defect_rates",
    "costs",
    "availability",
    "production_volumes",
    "manufacturing_costs",
    "manufacturing_lead_time",
    "shipping_costs",
    "shipping_times",
    "order_quantities",
}
_INVOICE_RECONCILIATION_HEADER_TOKENS = (
    "grand_total",
    "subtotal",
    "sub_total",
    "invoice",
    "mrp",
    "tax",
    "gst",
    "vat",
    "net_amount",
    "amount_due",
    "total_due",
)
_SC_TYPE_COLS = ("product_type", "product_category", "category")
_SC_SKU_COLS = ("sku", "sku_id", "sku_code", "product_id")
_SC_SUPPLIER_COLS = ("supplier_name", "supplier", "vendor_name", "vendor")
_SC_PRICE_COLS = ("price", "unit_price", "unit_cost")
_SC_REVENUE_COLS = ("revenue_generated", "revenue")
_SC_COSTS_COLS = ("costs", "total_costs", "total_cost")
_SC_UNITS_SOLD_COLS = ("number_of_products_sold", "units_sold", "quantity_sold")
_SC_STOCK_COLS = ("stock_levels", "stock_level", "stock")
_SC_DEFECT_COLS = ("defect_rates", "defect_rate")
_SC_DATE_TOKENS = ("date", "timestamp", "period", "month", "week", "year")


def detect_supply_chain_schema(headers: list[str]) -> bool:
    """Return True for operational/supply-chain exports lacking invoice reconciliation columns."""
    normalized = {_normalize_header(h) for h in headers if str(h or "").strip()}
    operational_hits = len(normalized & _SUPPLY_CHAIN_OPERATIONAL_HEADERS)
    if operational_hits < 4:
        return False
    for norm in normalized:
        if any(tok in norm for tok in _INVOICE_RECONCILIATION_HEADER_TOKENS):
            return False
    return True


def _first_header(norm_to_header: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for cand in candidates:
        if cand in norm_to_header:
            return norm_to_header[cand]
    return None


def _parse_supply_chain_rows(
    *,
    headers: list[str],
    data_rows: list[list[Any]],
    source_modality: str,
    sheet_name: str | None = None,
) -> tuple[list[NormalizedProduct], list[dict[str, Any]], dict[str, list[Decimal]], list[str], list[str]]:
    """Parse operational telemetry rows without catalog/SKU reconciliation semantics."""
    norm_to_header: dict[str, str] = {}
    for hdr in headers:
        norm = _normalize_header(hdr)
        if norm and norm not in norm_to_header:
            norm_to_header[norm] = hdr

    type_col = _first_header(norm_to_header, _SC_TYPE_COLS)
    sku_col = _first_header(norm_to_header, _SC_SKU_COLS)
    supplier_col = _first_header(norm_to_header, _SC_SUPPLIER_COLS)
    price_col = _first_header(norm_to_header, _SC_PRICE_COLS)
    revenue_col = _first_header(norm_to_header, _SC_REVENUE_COLS)
    costs_col = _first_header(norm_to_header, _SC_COSTS_COLS)
    units_col = _first_header(norm_to_header, _SC_UNITS_SOLD_COLS)
    stock_col = _first_header(norm_to_header, _SC_STOCK_COLS)
    defect_col = _first_header(norm_to_header, _SC_DEFECT_COLS)
    date_cols = [
        hdr
        for norm, hdr in norm_to_header.items()
        if any(tok in norm.split("_") for tok in _SC_DATE_TOKENS)
    ]

    products: list[NormalizedProduct] = []
    raw_rows: list[dict[str, Any]] = []
    numeric_columns: dict[str, list[Decimal]] = {}
    dates: list[str] = []
    warnings: list[str] = []
    non_item_skipped = 0
    missing_label_skipped = 0
    unpriced_skipped = 0

    for row_num, raw_vals in enumerate(data_rows, start=1):
        if _is_separator_row(raw_vals):
            continue
        padded = list(raw_vals) + [None] * max(0, len(headers) - len(raw_vals))
        row_map = {headers[i]: padded[i] for i in range(len(headers)) if headers[i]}

        product_type = str(row_map.get(type_col) or "").strip() if type_col else ""
        sku_code = str(row_map.get(sku_col) or "").strip() if sku_col else ""
        supplier = str(row_map.get(supplier_col) or "").strip() if supplier_col else ""

        if _is_non_item_row(product_type, sku_code) or _is_non_item_row(supplier, ""):
            non_item_skipped += 1
            continue
        if not product_type and not sku_code:
            missing_label_skipped += 1
            continue

        price = parse_decimal_cell(row_map.get(price_col)) if price_col else None
        if price is None or price < Decimal("0"):
            unpriced_skipped += 1
            continue

        revenue = parse_decimal_cell(row_map.get(revenue_col)) if revenue_col else None
        costs = parse_decimal_cell(row_map.get(costs_col)) if costs_col else None
        units_sold = parse_decimal_cell(row_map.get(units_col)) if units_col else None
        stock = parse_decimal_cell(row_map.get(stock_col)) if stock_col else None
        defect_rate = parse_decimal_cell(row_map.get(defect_col)) if defect_col else None

        row_date: str | None = None
        for dcol in date_cols:
            row_date = normalize_date_value(row_map.get(dcol))
            if row_date:
                dates.append(row_date)
                break

        label = " ".join(part for part in (product_type, sku_code) if part).strip()
        identifiers: dict[str, str] = {"source_row_index": str(row_num)}
        if sku_code:
            identifiers["source_sku_code"] = sku_code
        if product_type:
            identifiers["product_type"] = product_type
        if supplier:
            identifiers["supplier_name"] = supplier

        product = NormalizedProduct(
            brand=supplier or "Unknown",
            product_name=label,
            variant_or_shade=None,
            net_weight_value=Decimal("1"),
            net_weight_unit="pcs",
            pack_quantity=1,
            unit_cost=price.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP),
            mrp=None,
            extraction_confidence=0.90,
            source_modality=source_modality,  # type: ignore[arg-type]
            raw_product_name=label,
            display_name=label,
            source_identifiers=identifiers,
            catalog_applicability="CATALOG_NOT_APPLICABLE",
        )
        products.append(product)

        for col_name in headers:
            if not col_name or _is_serial_index_header(col_name) or _is_reference_id_header(col_name):
                continue
            dec = parse_decimal_cell(row_map.get(col_name))
            if dec is not None:
                numeric_columns.setdefault(col_name, []).append(dec)

        line_total = revenue if revenue is not None else product.unit_cost
        raw_rows.append(
            {
                "sheet": sheet_name,
                "brand": product.brand,
                "product_name": label,
                "category": product_type or "Uncategorized",
                "supplier_name": supplier or "Unknown",
                "source_sku_code": sku_code or None,
                "date": row_date,
                "quantity": 1,
                "unit_cost": product.unit_cost,
                "line_total": line_total.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP),
                "mrp": None,
                "tax": None,
                "discount": None,
                "revenue": revenue,
                "costs": costs,
                "units_sold": units_sold,
                "stock": stock,
                "defect_rate": defect_rate,
            }
        )

    if non_item_skipped:
        warnings.append(f"Skipped {non_item_skipped} non-item/summary row(s).")
    if missing_label_skipped:
        warnings.append(f"Skipped {missing_label_skipped} row(s) missing product type/SKU.")
    if unpriced_skipped:
        warnings.append(f"Skipped {unpriced_skipped} row(s) without a valid Price.")
    return products, raw_rows, numeric_columns, dates, warnings


def _is_separator_row(raw_vals: list[Any]) -> bool:
    non_empty = [str(v).strip() for v in raw_vals if v is not None and str(v).strip() != ""]
    if not non_empty:
        return True
    return all(_SEPARATOR_TEXT_RE.match(cell) for cell in non_empty)


def _is_non_item_row(item_text: str, brand_text: str) -> bool:
    for text in (item_text, brand_text):
        cleaned = text.strip()
        if cleaned and _NON_ITEM_ROW_RE.search(cleaned):
            return True
    return False


def _collect_numeric_columns(
    headers: list[str],
    data_rows: list[list[Any]],
) -> dict[str, list[Decimal]]:
    numeric_columns: dict[str, list[Decimal]] = {}
    for raw_vals in data_rows:
        if _is_separator_row(raw_vals):
            continue
        padded = list(raw_vals) + [None] * max(0, len(headers) - len(raw_vals))
        for idx, col_name in enumerate(headers):
            if not col_name:
                continue
            dec = parse_decimal_cell(padded[idx])
            if dec is not None:
                numeric_columns.setdefault(col_name, []).append(dec)
    return numeric_columns

COLUMN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "brand": ("brand", "vendor", "supplier", "merchant", "seller", "company", "provider", "store", "biller", "account"),
    "item": ("product_name", "product", "product_description", "description", "item_name", "item", "service", "particulars", "line_item", "charge", "memo", "plan"),
    "variant": ("variant_or_shade", "variant", "shade", "sku", "sku_id", "code", "size_variant", "option"),
    "category": ("category", "department", "dept", "group", "expense_type", "type", "class", "tag"),
    "qty": ("pack_quantity", "qty", "quantity", "count", "units", "hours", "usage", "nos"),
    "unit_price": ("unit_cost", "unit_price", "rate", "price", "cost", "fee", "charge_rate"),
    "tax": ("tax_amount", "tax_amt", "tax", "gst", "vat", "igst", "cgst", "sgst"),
    "discount": ("discount_amount", "discount", "disc", "rebate", "savings", "promo"),
    "total": ("line_total", "net_amount", "net_amt", "gross_amount", "total", "amount", "paid", "debit", "spend", "value"),
    "mrp": ("mrp", "list_price", "retail_price", "rrp"),
    "date": ("invoice_date", "bill_date", "billing_date", "order_date", "transaction_date", "txn_date", "date", "period"),
    "weight_value": ("net_weight_value", "weight_value", "net_weight"),
    "weight_unit": ("net_weight_unit", "weight_unit", "unit", "uom"),
    "size": ("size/pack", "pack/wt", "size", "weight", "pack"),
    "currency": ("currency", "curr", "ccy"),
    "extraction_confidence": ("extraction_confidence", "confidence"),
    "source_modality": ("source_modality",),
    "ocr_confidence": ("ocr_confidence",),
}


def _normalize_header(name: Any) -> str:
    return _NON_ALPHA_RE.sub("_", str(name or "").strip().lower()).strip("_")


def detect_currency_code(text: str, *, default: str = "INR") -> str:
    """Detect ISO-4217 currency code from text symbols or abbreviations."""
    if not text:
        return default
    for symbol, code in _CURRENCY_SYMBOLS.items():
        if len(symbol) == 1 and symbol in text:
            return code
    tokens = re.findall(r"\b(?:INR|USD|EUR|GBP|Rs\.?)\b", text, re.IGNORECASE)
    if tokens:
        return _CURRENCY_SYMBOLS.get(tokens[0].lower().rstrip("."), default)
    return default


def parse_decimal_cell(value: Any) -> Decimal | None:
    """Convert numeric or currency-formatted cell values to finite Decimal (never float drift)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return Decimal(str(value))

    text = str(value).strip()
    if not text or text.upper() in {"--", "-", "N/A", "NA", "TBD", "NONE", "NULL", "FREE"}:
        return None
    cleaned = _CURRENCY_PREFIX_RE.sub("", text).replace(",", "").strip()
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    if not cleaned or not re.match(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$", cleaned):
        return None
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    return dec if dec.is_finite() else None


def normalize_date_value(value: Any) -> str | None:
    """Normalize Excel dates and common text date formats to ISO YYYY-MM-DD."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()

    text = str(value).strip()
    if not text:
        return None
    iso_match = _ISO_DATE_RE.search(text)
    if iso_match:
        return iso_match.group(0)
    dmy_match = _DMY_DATE_RE.search(text)
    if dmy_match:
        day_s, month_s, year_s = dmy_match.groups()
        day_i, month_i, year_i = int(day_s), int(month_s), int(year_s)
        if 1 <= month_i <= 12 and 1 <= day_i <= 31:
            return f"{year_i:04d}-{month_i:02d}-{day_i:02d}"
    text_match = _TEXT_DATE_RE.search(text)
    if text_match:
        day_i = int(text_match.group(1))
        month_i = _MONTH_MAP[text_match.group(2).lower()]
        year_i = int(text_match.group(3))
        if 1 <= day_i <= 31:
            return f"{year_i:04d}-{month_i:02d}-{day_i:02d}"
    return None


_SERIAL_INDEX_HEADERS = {
    "s_no",
    "s_num",
    "sl_no",
    "sr_no",
    "sno",
    "sr",
    "sl",
    "row",
    "row_no",
    "row_num",
    "index",
    "idx",
    "line_no",
    "line_number",
    "item_no",
    "item_num",
    "item_number",
    "serial",
    "serial_no",
    "seq",
    "no",
}
_SERIAL_INDEX_RE = re.compile(r"^(?:s|sl|sr|item|line|row)_(?:no|num|number|id|index)$")
_REFERENCE_ID_HEADERS = {
    "order_id",
    "order_no",
    "order_num",
    "order_number",
    "awb",
    "awb_no",
    "tracking_id",
    "tracking_no",
    "invoice_no",
    "invoice_id",
    "invoice_num",
    "invoice_number",
    "warehouse_code",
    "warehouse_id",
    "cwh",
    "nd_code",
    "shipment_id",
    "delivery_id",
    "delivery_no",
    "ref_no",
    "reference_id",
    "reference_no",
    "sku_code",
    "hsn",
    "hsn_code",
    "gstin",
    "po_number",
    "po_no",
}
_OPAQUE_CODE_RE = re.compile(r"^[A-Z]{2,5}\d{6,}$")
_PRODUCT_CUE_RE = re.compile(
    r"\b(?:ml|gm|gms|kg|ltr|spf|matte|foundation|lipstick|serum|cream|kajal|liner|balm|"
    r"mascara|compact|powder|gloss|cleanser|gel|wipes|wash|primer|tint|oil|pack|lotion|"
    r"compute|plan|seat|fiber|electricity|coffee|milk|cookie|drink|water)\b",
    re.IGNORECASE,
)


def _is_serial_index_header(header: Any) -> bool:
    """Return True for serial/counter/index columns that must never map to product_name."""
    raw = str(header or "").strip()
    if not raw or raw in {"#", "№", "No.", "no."}:
        return True
    norm = _normalize_header(raw)
    return not norm or norm in _SERIAL_INDEX_HEADERS or bool(_SERIAL_INDEX_RE.match(norm))


_IDENTIFIER_TOKEN_SET = {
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


def _is_reference_id_header(header: Any) -> bool:
    """Return True for order/invoice/tracking/warehouse/barcode/SKU/HSN identifier columns."""
    raw = str(header or "").strip()
    if "#" in raw and any(tok in raw.lower() for tok in ("item", "order", "inv", "bill", "po", "ref", "sr", "sl", "s.no", "sno")):
        return True
    norm = _normalize_header(raw)
    if norm in _REFERENCE_ID_HEADERS:
        return True
    tokens = set(norm.split("_")) if norm else set()
    if tokens & _IDENTIFIER_TOKEN_SET:
        return True
    if norm.endswith(("_id", "_no", "_num", "_number", "_code")) and not norm.startswith("line_"):
        return True
    return bool(
        re.match(
            r"^(?:order|invoice|tracking|awb|shipment|delivery|warehouse|ref|cwh|nd)_?(?:id|no|num|code|number)?$",
            norm,
        )
    )


def _score_item_description_column(header: str, samples: list[str]) -> float:
    """Score a candidate column for product_name using content heuristics."""
    if not samples or _is_serial_index_header(header) or _is_reference_id_header(header):
        return -100.0

    total = len(samples)
    numeric_count = sum(1 for s in samples if parse_decimal_cell(s) is not None)
    opaque_code_count = sum(1 for s in samples if _OPAQUE_CODE_RE.match(s.strip().upper()))
    multi_word_count = sum(1 for s in samples if len(s.split()) >= 2 and parse_decimal_cell(s) is None)
    alpha_count = sum(1 for s in samples if re.search(r"[a-zA-Z]{2,}", s))
    cue_count = sum(1 for s in samples if _PRODUCT_CUE_RE.search(s))
    unique_ratio = len({s.lower() for s in samples}) / float(total)
    max_freq_ratio = max((samples.count(s) for s in set(samples)), default=0) / float(total)

    score = 0.0
    norm_hdr = _normalize_header(header)
    if norm_hdr in {"product_name", "product_description", "description", "item_name", "particulars", "service"}:
        score += 35.0
    elif any(k in norm_hdr for k in ("product", "desc", "name", "service", "particular")):
        score += 20.0

    score += (alpha_count / total) * 30.0
    score += (multi_word_count / total) * 35.0
    score += (cue_count / total) * 25.0
    score += unique_ratio * 10.0

    if numeric_count / total > 0.70:
        score -= 80.0
    if opaque_code_count / total > 0.50:
        score -= 90.0
    if total >= 3 and max_freq_ratio > 0.80:
        score -= 60.0
    return score


def _resolve_item_column_from_data(
    headers: list[str],
    data_rows: list[list[Any]],
    roles: dict[str, str],
) -> dict[str, str]:
    """Ensure roles['item'] selects the best descriptive text column, never serials or opaque codes."""
    def _col_samples(col_idx: int) -> list[str]:
        return [
            str(r[col_idx]).strip()
            for r in data_rows[:40]
            if col_idx < len(r) and r[col_idx] is not None and str(r[col_idx]).strip() != ""
        ]

    current = roles.get("item")
    current_score = -100.0
    if current and current in headers:
        current_score = _score_item_description_column(current, _col_samples(headers.index(current)))
        if current_score >= 30.0:
            return roles

    reserved = {val for role, val in roles.items() if role != "item"}
    best_header: str | None = None
    best_score = current_score
    for idx, header in enumerate(headers):
        if not header or header in reserved or _is_serial_index_header(header) or _is_reference_id_header(header):
            continue
        samples = _col_samples(idx)
        if not samples:
            continue
        score = _score_item_description_column(header, samples)
        if score > best_score:
            best_score = score
            best_header = header

    if best_header is not None and best_score > 0.0:
        updated = dict(roles)
        updated["item"] = best_header
        return updated
    return roles


def infer_column_roles(headers: list[str]) -> dict[str, str]:
    """Map canonical semantic roles to original spreadsheet/CSV column names (exact pass then substring)."""
    normalized_map = [
        (h, _normalize_header(h))
        for h in headers
        if str(h or "").strip() and not _is_serial_index_header(h)
    ]
    roles: dict[str, str] = {}
    used_headers: set[str] = set()

    for role, synonyms in COLUMN_SYNONYMS.items():
        for orig, norm in normalized_map:
            if orig in used_headers:
                continue
            if role in {"item", "brand"} and _is_reference_id_header(orig):
                continue
            if norm in synonyms:
                roles[role] = orig
                used_headers.add(orig)
                break

    for role, synonyms in COLUMN_SYNONYMS.items():
        if role in roles:
            continue
        for orig, norm in normalized_map:
            if orig in used_headers:
                continue
            if role in {"item", "brand"} and _is_reference_id_header(orig):
                continue
            if any(len(syn) >= 3 and syn in norm for syn in synonyms):
                roles[role] = orig
                used_headers.add(orig)
                break
    return roles


def detect_header_row_index(rows: list[list[Any]], *, scan_limit: int = 15) -> int:
    """Detect the header row index inside the top rows of a spreadsheet sheet."""
    best_idx = 0
    best_score = -1
    for idx, row in enumerate(rows[:scan_limit]):
        non_empty = [str(cell).strip() for cell in row if cell is not None and str(cell).strip()]
        if len(non_empty) < 2:
            continue
        roles = infer_column_roles(non_empty)
        text_cells = sum(1 for cell in non_empty if parse_decimal_cell(cell) is None)
        score = len(roles) * 10 + text_cells
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _parse_rows_to_products(
    *,
    headers: list[str],
    data_rows: list[list[Any]],
    default_brand: str,
    source_modality: str,
    default_currency: str,
    sheet_name: str | None = None,
) -> tuple[
    list[NormalizedProduct],
    list[dict[str, Any]],
    dict[str, list[Decimal]],
    list[str],
    list[str],
    Decimal,
    Decimal,
    Decimal,
    str,
]:
    roles = _resolve_item_column_from_data(headers, data_rows, infer_column_roles(headers))
    products: list[NormalizedProduct] = []
    raw_rows: list[dict[str, Any]] = []
    numeric_columns: dict[str, list[Decimal]] = {}
    dates: list[str] = []
    warnings: list[str] = []
    non_item_skipped = 0
    unpriced_skipped = 0
    missing_label_skipped = 0
    tax_total = Decimal("0")
    discount_total = Decimal("0")
    saw_tax = False
    saw_discount = False
    currency = default_currency

    for row_num, raw_vals in enumerate(data_rows, start=1):
        if _is_separator_row(raw_vals):
            continue
        padded = list(raw_vals) + [None] * max(0, len(headers) - len(raw_vals))
        row_map = {headers[i]: padded[i] for i in range(len(headers)) if headers[i]}
        if sheet_name:
            row_map["_sheet"] = sheet_name

        # Normalize date column if present.
        row_date: str | None = None
        if "date" in roles:
            row_date = normalize_date_value(row_map.get(roles["date"]))
            if row_date:
                dates.append(row_date)

        # Detect currency per row if a currency column or symbol is present.
        if "currency" in roles and row_map.get(roles["currency"]):
            currency = detect_currency_code(str(row_map[roles["currency"]]), default=currency)
        else:
            for probe_role in ("unit_price", "total", "mrp"):
                if probe_role in roles and row_map.get(roles[probe_role]) is not None:
                    currency = detect_currency_code(str(row_map[roles[probe_role]]), default=currency)

        item_text = str(row_map.get(roles["item"]) or "").strip() if "item" in roles else ""
        brand_text = str(row_map.get(roles["brand"]) or "").strip() if "brand" in roles else ""
        category_text = str(row_map.get(roles["category"]) or "").strip() if "category" in roles else ""
        variant_text = str(row_map.get(roles["variant"]) or "").strip() if "variant" in roles else ""

        if _is_non_item_row(item_text, brand_text):
            non_item_skipped += 1
            continue

        if "tax" in roles:
            tax_dec = parse_decimal_cell(row_map.get(roles["tax"]))
            if tax_dec is not None and tax_dec >= Decimal("0"):
                tax_total += tax_dec
                saw_tax = True
        if "discount" in roles:
            disc_dec = parse_decimal_cell(row_map.get(roles["discount"]))
            if disc_dec is not None and disc_dec >= Decimal("0"):
                discount_total += disc_dec
                saw_discount = True

        unit_price_dec = parse_decimal_cell(row_map.get(roles["unit_price"])) if "unit_price" in roles else None
        total_dec = parse_decimal_cell(row_map.get(roles["total"])) if "total" in roles else None
        qty_dec = parse_decimal_cell(row_map.get(roles["qty"])) if "qty" in roles else None
        mrp_dec = parse_decimal_cell(row_map.get(roles["mrp"])) if "mrp" in roles else None

        if not item_text and not brand_text:
            missing_label_skipped += 1
            continue

        if unit_price_dec is None and total_dec is None:
            unpriced_skipped += 1
            continue

        pack_qty = 1
        if qty_dec is not None and qty_dec >= Decimal("1"):
            try:
                pack_qty = int(qty_dec.to_integral_value(rounding=ROUND_HALF_UP))
            except (ValueError, InvalidOperation):
                pack_qty = 1

        if unit_price_dec is not None:
            unit_cost = unit_price_dec
        elif total_dec is not None:
            unit_cost = (total_dec / Decimal(pack_qty)).quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)
        else:
            unit_cost = Decimal("0.00")

        if unit_cost < Decimal("0"):
            warnings.append(f"Skipped row {row_num}: negative unit cost {unit_cost}.")
            continue

        if mrp_dec is not None and mrp_dec <= Decimal("0"):
            mrp_dec = None

        weight_value = Decimal("1")
        weight_unit = "pcs"
        if "weight_value" in roles:
            wv = parse_decimal_cell(row_map.get(roles["weight_value"]))
            if wv is not None and wv > Decimal("0"):
                weight_value = wv
        if "weight_unit" in roles and row_map.get(roles["weight_unit"]):
            raw_unit = str(row_map[roles["weight_unit"]]).strip().lower()
            if raw_unit in {"g", "gm", "gms", "gram", "grams", "ml", "mls", "kg", "kgs", "l", "lt", "ltr", "ltrs", "pc", "pcs", "piece", "pieces", "unit", "units", "count"}:
                weight_unit = raw_unit
        elif "size" in roles and row_map.get(roles["size"]):
            size_match = re.search(
                r"(\d+(?:\.\d+)?)\s*(usable\s+wipes|wipes|gms|gm|grams|gram|g|mls|ml|kgs|kg|ltrs|ltr|lt|l|count|pcs|pc)\b",
                str(row_map[roles["size"]]),
                re.IGNORECASE,
            )
            if size_match:
                weight_value = Decimal(size_match.group(1))
                weight_unit = size_match.group(2).lower()

        conf = 0.90
        if "extraction_confidence" in roles and row_map.get(roles["extraction_confidence"]) is not None:
            c_dec = parse_decimal_cell(row_map.get(roles["extraction_confidence"]))
            if c_dec is not None and Decimal("0") <= c_dec <= Decimal("1"):
                conf = float(c_dec)

        row_modality = source_modality
        if "source_modality" in roles and row_map.get(roles["source_modality"]):
            row_modality = str(row_map[roles["source_modality"]]).strip()

        ocr_conf: float | None = None
        if "ocr_confidence" in roles and row_map.get(roles["ocr_confidence"]) is not None:
            oc_dec = parse_decimal_cell(row_map.get(roles["ocr_confidence"]))
            if oc_dec is not None and Decimal("0") <= oc_dec <= Decimal("1"):
                ocr_conf = float(oc_dec)

        # Capture dedicated source identifiers instead of overwriting product_name.
        source_identifiers: dict[str, str] = {"source_row_index": str(row_num)}
        for hdr in headers:
            raw_cell = row_map.get(hdr)
            if raw_cell is None or str(raw_cell).strip() == "":
                continue
            norm_h = _normalize_header(hdr)
            val_str = str(raw_cell).strip()
            if norm_h in {"order_id", "order_no", "order_num", "order_number", "invoice_no", "invoice_id", "cwh", "nd_code", "warehouse_code"}:
                source_identifiers.setdefault("source_order_id", val_str)
            elif norm_h in {"sku", "sku_id", "sku_code", "code"}:
                source_identifiers.setdefault("source_sku_code", val_str)
        if variant_text and _OPAQUE_CODE_RE.match(variant_text.upper()):
            source_identifiers.setdefault("source_sku_code", variant_text)

        # Preserve line_total semantics if only total column was provided alongside unit_cost.
        normalized_brand = brand_text or default_brand or "Unknown"
        normalized_name = item_text or brand_text
        line_cost_for_rollup = total_dec if total_dec is not None else (unit_cost * Decimal(pack_qty))

        product = NormalizedProduct(
            brand=normalized_brand,
            product_name=normalized_name,
            variant_or_shade=variant_text or None,
            net_weight_value=weight_value,
            net_weight_unit=weight_unit,
            pack_quantity=pack_qty,
            unit_cost=unit_cost.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP),
            mrp=mrp_dec.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP) if mrp_dec is not None else None,
            extraction_confidence=conf,
            source_modality=row_modality,  # type: ignore[arg-type]
            ocr_confidence=ocr_conf,
            raw_product_name=item_text or normalized_name,
            display_name=normalized_name,
            source_identifiers=source_identifiers,
        )
        products.append(product)
        for col_name in headers:
            if not col_name:
                continue
            if _is_serial_index_header(col_name) or _is_reference_id_header(col_name):
                continue
            dec = parse_decimal_cell(row_map.get(col_name))
            if dec is not None:
                numeric_columns.setdefault(col_name, []).append(dec)
        raw_rows.append(
            {
                "sheet": sheet_name,
                "brand": normalized_brand,
                "product_name": normalized_name,
                "category": category_text or "Uncategorized",
                "date": row_date,
                "quantity": pack_qty,
                "unit_cost": product.unit_cost,
                "line_total": line_cost_for_rollup.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP),
                "mrp": product.mrp,
                "tax": parse_decimal_cell(row_map.get(roles["tax"])) if "tax" in roles else None,
                "discount": parse_decimal_cell(row_map.get(roles["discount"])) if "discount" in roles else None,
            }
        )

    if non_item_skipped > 0:
        warnings.insert(0, f"Skipped {non_item_skipped} non-item/summary row(s).")
    if unpriced_skipped > 0:
        warnings.insert(0, f"Skipped {unpriced_skipped} rollup/non-priced row(s).")
    if missing_label_skipped > 0:
        warnings.insert(0, f"Skipped {missing_label_skipped} row(s) missing item/brand.")

    return (
        products,
        raw_rows,
        numeric_columns,
        dates,
        warnings,
        tax_total if saw_tax else Decimal("-1"),
        discount_total if saw_discount else Decimal("-1"),
        sum((r["line_total"] for r in raw_rows), Decimal("0.00")),
        currency,
    )


def parse_spreadsheet_document(filename: str, data: bytes) -> ParsedDocument:
    """Parse multi-sheet .xlsx or .xls workbooks into a ParsedDocument."""
    ext = Path(filename or "").suffix.lower()
    if not data:
        raise InvoiceParseError("empty_file", "Uploaded spreadsheet is empty.", status_code=400)

    sheets_data: list[tuple[str, list[list[Any]]]] = []
    if ext == ".xlsx":
        try:
            wb = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
        except (BadZipFile, InvalidFileException, OSError, ValueError) as exc:
            raise InvoiceParseError(
                "corrupt_spreadsheet",
                f"Excel (.xlsx) file could not be read: {exc}",
                status_code=422,
            ) from exc
        try:
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                rows = [list(r) for r in ws.iter_rows(values_only=True)]
                sheets_data.append((sheet_name, rows))
        finally:
            wb.close()
    elif ext == ".xls":
        try:
            import xlrd  # type: ignore[import-not-found]
        except ImportError as exc:
            raise InvoiceParseError(
                "xls_dependency_missing",
                "Legacy .xls parsing requires optional package 'xlrd'. Install xlrd or upload .xlsx/.csv.",
                status_code=400,
            ) from exc
        try:
            book = xlrd.open_workbook(file_contents=data)
            for sheet_name in book.sheet_names():
                sheet = book.sheet_by_name(sheet_name)
                rows = [
                    [sheet.cell_value(r_idx, c_idx) for c_idx in range(sheet.ncols)]
                    for r_idx in range(sheet.nrows)
                ]
                sheets_data.append((sheet_name, rows))
        except Exception as exc:
            raise InvoiceParseError(
                "corrupt_spreadsheet",
                f"Legacy Excel (.xls) file could not be read: {exc}",
                status_code=422,
            ) from exc
    else:
        raise InvoiceParseError(
            "unsupported_file_type",
            f"Unsupported spreadsheet extension '{ext}'.",
            status_code=400,
        )

    sheet_names = [name for name, _ in sheets_data]
    all_products: list[NormalizedProduct] = []
    all_raw_rows: list[dict[str, Any]] = []
    all_numeric: dict[str, list[Decimal]] = {}
    all_summary_numeric: dict[str, list[Decimal]] = {}
    all_dates: list[str] = []
    all_warnings: list[str] = []
    total_tax = Decimal("0")
    total_discount = Decimal("0")
    saw_tax = False
    saw_discount = False
    is_catalog_like = False
    currency = "INR"
    default_brand = re.sub(r"[_-]+", " ", Path(filename).stem).strip() or "Unknown"

    has_non_summary_sheet = any(not is_summary_sheet(name) for name in sheet_names)
    telemetry_sheet_count = 0
    invoice_sheet_count = 0

    for sheet_name, rows in sheets_data:
        non_empty_rows = [r for r in rows if not _is_separator_row(r)]
        if len(non_empty_rows) < 2:
            continue
        header_idx = detect_header_row_index(non_empty_rows)
        raw_headers = non_empty_rows[header_idx]
        headers = [
            str(h).strip() if h is not None and str(h).strip() else f"column_{idx + 1}"
            for idx, h in enumerate(raw_headers)
        ]
        data_rows = non_empty_rows[header_idx + 1 :]
        if not data_rows:
            continue

        if has_non_summary_sheet and is_summary_sheet(sheet_name):
            summary_num_cols = _collect_numeric_columns(headers, data_rows)
            for col_name, vals in summary_num_cols.items():
                key = col_name if len(sheets_data) == 1 else f"{sheet_name}.{col_name}"
                all_summary_numeric.setdefault(key, []).extend(vals)
            all_warnings.append(
                f"[{sheet_name}] Skipped summary/rollup sheet ({len(data_rows)} rows)."
            )
            continue

        if detect_supply_chain_schema(headers):
            telemetry_sheet_count += 1
            sc_prods, sc_rows, sc_num, sc_dates, sc_warns = _parse_supply_chain_rows(
                headers=headers,
                data_rows=data_rows,
                source_modality="spreadsheet",
                sheet_name=sheet_name,
            )
            all_products.extend(sc_prods)
            all_raw_rows.extend(sc_rows)
            for col_name, vals in sc_num.items():
                key = col_name if len(sheets_data) == 1 else f"{sheet_name}.{col_name}"
                all_numeric.setdefault(key, []).extend(vals)
            all_dates.extend(sc_dates)
            all_warnings.extend(f"[{sheet_name}] {w}" for w in sc_warns)
            continue

        invoice_sheet_count += 1
        sheet_roles = infer_column_roles(headers)
        catalog_signal_count = len(
            set(sheet_roles.keys()) & {"brand", "variant", "mrp", "size", "weight_value"}
        )
        if catalog_signal_count >= 2 and ("unit_price" in sheet_roles or "mrp" in sheet_roles):
            is_catalog_like = True

        (
            prods,
            r_rows,
            num_cols,
            dates,
            warns,
            tax_sum,
            disc_sum,
            _line_sum,
            sheet_currency,
        ) = _parse_rows_to_products(
            headers=headers,
            data_rows=data_rows,
            default_brand=default_brand,
            source_modality="spreadsheet",
            default_currency=currency,
            sheet_name=sheet_name,
        )
        all_products.extend(prods)
        all_raw_rows.extend(r_rows)
        for col_name, vals in num_cols.items():
            key = col_name if len(sheets_data) == 1 else f"{sheet_name}.{col_name}"
            all_numeric.setdefault(key, []).extend(vals)
        all_dates.extend(dates)
        all_warnings.extend(f"[{sheet_name}] {w}" for w in warns)
        if tax_sum >= Decimal("0"):
            total_tax += tax_sum
            saw_tax = True
        if disc_sum >= Decimal("0"):
            total_discount += disc_sum
            saw_discount = True
        currency = sheet_currency

    if not all_products and not all_numeric and not all_summary_numeric:
        raise InvoiceParseError(
            "empty_spreadsheet",
            "Spreadsheet contained no parseable data rows or numeric columns.",
            status_code=400,
        )

    parse_status = "PARTIAL_PARSE" if (all_warnings or not all_products) else "OK"
    is_telemetry = telemetry_sheet_count > 0 and invoice_sheet_count == 0
    computed_sum = sum((r["line_total"] for r in all_raw_rows), Decimal("0.00"))
    if is_telemetry:
        # Operational exports carry no invoice totals; never fabricate a subtotal/grand total.
        totals = DocumentSummaryTotals(
            currency=currency,
            invoice_date=min(all_dates) if all_dates else None,
        )
    else:
        totals = DocumentSummaryTotals(
            currency=currency,
            invoice_date=min(all_dates) if all_dates else None,
            subtotal=computed_sum if all_raw_rows else None,
            tax_amount=total_tax.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP) if saw_tax else None,
            discount_amount=total_discount.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP) if saw_discount else None,
            grand_total=(
                (computed_sum + (total_tax if saw_tax else Decimal("0")) - (total_discount if saw_discount else Decimal("0"))).quantize(
                    MONEY_QUANT, rounding=ROUND_HALF_UP
                )
                if all_raw_rows
                else None
            ),
        )

    return ParsedDocument(
        filename=filename,
        file_format=ext.lstrip("."),
        document_type="spreadsheet",
        source_modality="spreadsheet",
        parser_stage="spreadsheet_mapped",
        parse_status=parse_status,  # type: ignore[arg-type]
        warnings=all_warnings,
        sheet_names=sheet_names,
        currency=currency,
        date_values=sorted(set(all_dates)),
        summary_totals=totals,
        products=all_products,
        raw_rows=all_raw_rows,
        numeric_columns=all_numeric,
        summary_numeric_columns=all_summary_numeric,
        is_catalog_like=False if is_telemetry else is_catalog_like,
        analysis_mode="supply_chain_telemetry" if is_telemetry else "invoice_reconciliation",
    )


def parse_csv_document(filename: str, content: str) -> ParsedDocument:
    """Parse arbitrary CSV bills/invoices/exports using header-role synonym inference."""
    reader = csv.reader(io.StringIO(content.lstrip("\ufeff")))
    rows = list(reader)
    if not rows or not any(str(c).strip() for c in rows[0]):
        raise InvoiceParseError("invalid_csv", "CSV invoice is missing a header row.", status_code=422)

    headers = [str(h).strip() or f"column_{idx + 1}" for idx, h in enumerate(rows[0])]
    data_rows = rows[1:]
    if not any(any(str(c).strip() for c in r) for r in data_rows):
        raise InvoiceParseError("empty_csv", "CSV invoice contained no data rows.", status_code=400)

    default_brand = re.sub(r"[_-]+", " ", Path(filename).stem).strip() or "Unknown"

    if detect_supply_chain_schema(headers):
        sc_prods, sc_rows, sc_num, sc_dates, sc_warns = _parse_supply_chain_rows(
            headers=headers,
            data_rows=data_rows,
            source_modality="csv",
        )
        if not sc_prods and not sc_num:
            raise InvoiceParseError(
                "invalid_csv",
                "Supply-chain CSV contained no parseable operational rows.",
                status_code=422,
            )
        sc_currency = detect_currency_code(content, default="INR")
        return ParsedDocument(
            filename=filename,
            file_format="csv",
            document_type="spreadsheet",
            source_modality="csv",
            parser_stage="spreadsheet_mapped",
            parse_status="PARTIAL_PARSE" if (sc_warns or not sc_prods) else "OK",  # type: ignore[arg-type]
            warnings=sc_warns,
            currency=sc_currency,
            date_values=sorted(set(sc_dates)),
            summary_totals=DocumentSummaryTotals(
                currency=sc_currency,
                invoice_date=min(sc_dates) if sc_dates else None,
            ),
            products=sc_prods,
            raw_rows=sc_rows,
            numeric_columns=sc_num,
            is_catalog_like=False,
            analysis_mode="supply_chain_telemetry",
        )

    (
        products,
        raw_rows,
        numeric_columns,
        dates,
        warnings,
        tax_sum,
        disc_sum,
        computed_sum,
        currency,
    ) = _parse_rows_to_products(
        headers=headers,
        data_rows=data_rows,
        default_brand=default_brand,
        source_modality="csv",
        default_currency=detect_currency_code(content, default="INR"),
    )

    if not products and not numeric_columns:
        raise InvoiceParseError(
            "invalid_csv",
            "CSV rows must contain recognizable item/vendor and numeric price/amount columns.",
            status_code=422,
        )

    roles = infer_column_roles(headers)
    is_catalog_like = "mrp" in roles or "variant" in roles or "weight_value" in roles
    doc_type = "catalog_invoice" if is_catalog_like else "general_bill"
    parse_status = "PARTIAL_PARSE" if (warnings or not products) else "OK"

    totals = DocumentSummaryTotals(
        currency=currency,
        invoice_date=min(dates) if dates else None,
        subtotal=computed_sum if raw_rows else None,
        tax_amount=tax_sum.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP) if tax_sum >= Decimal("0") else None,
        discount_amount=disc_sum.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP) if disc_sum >= Decimal("0") else None,
        grand_total=(
            (
                computed_sum
                + (tax_sum if tax_sum >= Decimal("0") else Decimal("0"))
                - (disc_sum if disc_sum >= Decimal("0") else Decimal("0"))
            ).quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)
            if raw_rows
            else None
        ),
    )

    return ParsedDocument(
        filename=filename,
        file_format="csv",
        document_type=doc_type,  # type: ignore[arg-type]
        source_modality="csv",
        parser_stage="spreadsheet_mapped",
        parse_status=parse_status,  # type: ignore[arg-type]
        warnings=warnings,
        currency=currency,
        date_values=sorted(set(dates)),
        summary_totals=totals,
        products=products,
        raw_rows=raw_rows,
        numeric_columns=numeric_columns,
    )


__all__ = [
    "COLUMN_SYNONYMS",
    "SPREADSHEET_EXTENSIONS",
    "detect_currency_code",
    "detect_header_row_index",
    "detect_supply_chain_schema",
    "infer_column_roles",
    "is_summary_sheet",
    "normalize_date_value",
    "parse_csv_document",
    "parse_decimal_cell",
    "parse_spreadsheet_document",
]
