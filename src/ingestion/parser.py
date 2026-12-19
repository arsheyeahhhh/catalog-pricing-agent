"""Deterministic invoice and order-summary parser supporting CSV, TXT, PDF, and image uploads."""

from __future__ import annotations

import csv
import io
import os
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.extraction.schemas import NormalizedProduct, SourceModality
from src.ingestion.errors import InvoiceParseError
from src.ingestion.ocr import run_ocr
from src.ingestion.preprocess import preprocess_image, render_pdf_pages_to_images

SUPPORTED_EXTENSIONS = {".csv", ".txt", ".pdf", ".png", ".jpg", ".jpeg"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DEFAULT_MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def get_max_upload_bytes() -> int:
    """Return configured upload size ceiling in bytes."""
    raw = os.getenv("MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES)).strip()
    try:
        limit = int(raw)
    except ValueError:
        return DEFAULT_MAX_UPLOAD_BYTES
    return limit if limit > 0 else DEFAULT_MAX_UPLOAD_BYTES

_CURRENCY_PREFIX_RE = re.compile(r"^(?:INR|Rs\.?|USD|EUR|GBP|₹|\$|€|£)\s*", re.IGNORECASE)
_INLINE_PRICE_RE = re.compile(r"(?:INR|Rs\.?|₹|\$|€|£)\s*([\d,]+(?:\.\d+)?)", re.IGNORECASE)
_PLAIN_NUM_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?$")
_WEIGHT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(usable\s+wipes|usable\s+wipe|wipes|wipe|gms|gm|grams|gram|g|mls|ml|kgs|kg|ltrs|ltr|lt|l|count|pcs|pc)(?:\b|(?=x\d))",
    re.IGNORECASE,
)
_PACK_RE = re.compile(
    r"(?:pk\s*of\s*|pack\s*of\s*|bundle\s*pack\s*x\s*|pack\s*x\s*|pack\s+)(\d+)\b"
    r"|(?:\bx\s*(\d+)\b(?!\s*(?:blacker|colossal|longer|stronger|more|better)))",
    re.IGNORECASE,
)
_MULTI_WORD_BRANDS = (
    "maybelline new york",
    "nykaa cosmetics",
    "l'oreal paris",
    "l'or par",
    "faces canada",
    "lacto calamine",
    "mother dairy",
    "love earth",
    "sugar pop",
    "dot & key",
    "coca-cola",
    "colorbar",
    "minimalist",
    "maybelline",
    "neutrogena",
    "sunfeast",
    "cetaphil",
    "garnier",
    "m.a.c",
    "lakme",
    "sprite",
    "plum",
    "mac",
)
_WHITESPACE_ROW_RE = re.compile(
    r"^\s*\d{1,3}\s+"
    r"\S+\s+"
    r"(?P<desc>.+?)\s+"
    r"(?P<size>\d+(?:\.\d+)?\s*(?:usable\s+wipes|wipes|gms|gm|grams|gram|g|mls|ml|kgs|kg|ltrs|ltr|lt|l|count|pcs|pc)(?:\s*\([^)]*\)|\s*x\s*\d+)?)\s+"
    r"(?P<qty>\d+)\s+"
    r"(?P<rate>(?:INR|Rs\.?|₹|\$|€|£)?\s*[\d,]+(?:\.\d+)?)\s+"
    r"(?:(?P<disc>\d+(?:\.\d+)?)\s+)?"
    r"(?P<mrp>--|-|N/A|TBD|(?:INR|Rs\.?|₹|\$|€|£)?\s*[\d,]+(?:\.\d+)?)\s+"
    r"(?P<total>(?:INR|Rs\.?|₹|\$|€|£)?\s*[\d,]+(?:\.\d+)?)\s*$",
    re.IGNORECASE,
)
_SHADE_CODE_RE = re.compile(
    r"\b(?:\d{3}|[A-Z]{2}\d{2}|\d{2}[A-Z]|W\d{2,3})(?:\s+[A-Z]{2,}(?:\s+[A-Z]{2,})?)?\b"
)
_NYKAA_SKU_RE = re.compile(r"^SKU\s*#\s*(?P<sku>[A-Z0-9_-]+)", re.IGNORECASE)
_NYKAA_HSN_RE = re.compile(r"^HSN\s*#\s*:?\s*\d+", re.IGNORECASE)
_NYKAA_PAGE_BREAK_RE = re.compile(
    r"^(?:registered\s+address|page\s+\d+\s*/\s*\d+|retail\s*/\s*tax\s+invoice|invoice\s*#|sold\s+by)",
    re.IGNORECASE,
)
_NYKAA_TABLE_START_RE = re.compile(r"product\s+description\b", re.IGNORECASE)
_NYKAA_HEADER_FRAGMENT_RE = re.compile(
    r"^(?:sale(?:\s*price)?|price|qty(?:\s+disc.*)?|disc|cgst|sgst(?:/ugst)?|igst|net(?:\s*amt)?|amt|rate\s+amt.*)$",
    re.IGNORECASE,
)
_NYKAA_HEADER_END_RE = re.compile(r"(?:rate\s+amt(?:\s+rate\s+amt)*|\bnet\s*amt\b|\bamt$)", re.IGNORECASE)
_NYKAA_INLINE_METADATA_RE = re.compile(
    r"(?:billing\s*state\s*#?|place\s+of\s*supply|buyer\s+uid|delivery\s*#|order\s*#|invoice\s*#|sold\s+by|"
    r"gstin\s*#|cin\s*-|fssai|item\(s\)\s+in|the\s+box\s*:|india\s*-\s*\d{6}|:\s*punjab|:\s*delhi|"
    r"registered\s+address|support@nykaa\.com|mumbai\s+jurisdiction)",
    re.IGNORECASE,
)
_NYKAA_METADATA_LINE_RE = re.compile(
    r"^(?:billing(?:\s*state)?|state\s*#|place\s+of(?:\s*supply)?|supply|buyer\s+uid|gstin|"
    r"delivery\s*#|order\s*#|invoice\s*#|sold\s+by|item\(s\)\s+in|the\s+box|:\s*punjab|:\s*delhi|"
    r"india\s*-\s*\d{6}|new\s+delhi|patiala|mumbai|punjab|delhi|nh-1|village)\b",
    re.IGNORECASE,
)
_NYKAA_BLEED_PREFIX_RE = re.compile(
    r"^(?:.*?(?:place\s+of\s+supply|billing\s+state\s*#?|rate\s+amt|the\s+box\s*:|:\s*delhi|:\s*punjab))\s+",
    re.IGNORECASE,
)
_NYKAA_FEE_RE = re.compile(
    r"^(?:cod\s+charge|shipping\s*&\s*platform|platform\s+fees|fees|giftwrap\s+charge|gift\s*wrap)\b",
    re.IGNORECASE,
)
_NYKAA_SUMMARY_STOP_RE = re.compile(
    r"^(?:discount\b|wallet\s*:|gv\s+value|tax\s+amount|state\s+entry\s+tax|round\s+off|grand\s+total|"
    r"refund\s+amount|declaration\s+i|customer\s+self\s+declaration)",
    re.IGNORECASE,
)
_ORDER_SUMMARY_STOP_RE = re.compile(
    r"^(?:bill\s+summary|items?\s+total|handling\s+fee|delivery\s+fee|you\s+pay|order\s+total|grand\s+total)\b",
    re.IGNORECASE,
)
_ORDER_CHROME_RE = re.compile(
    r"^(?:"
    r"https?://\S+|"
    r"order\s+details|"
    r"delivered\s+in\b|"
    r"arrived\s+at\b|"
    r"\d+\s+items?\s+in\s+order|"
    r"inclusive\s+of\s+taxes|"
    r"free\s+for\b|"
    r"now|"
    r"<|"
    r"\d+/\d+|"
    r"\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}\s*(?:am|pm)?"
    r")$",
    re.IGNORECASE,
)
_QTY_UNIT_LINE_RE = re.compile(
    r"(?P<qty>\d+)\s*(?:units?|pcs?|packs?|items?)\b",
    re.IGNORECASE,
)
_PAREN_SHADE_RE = re.compile(r"\(([^()]{2,40})\)")
_MONEY_QUANT = Decimal("0.01")


def _clean_money_value(raw: str | None) -> Decimal | None:
    """Strip supplier currency symbols/commas at the ingestion boundary into Decimal."""
    if raw is None:
        return None
    text = raw.strip()
    if not text or text.upper() in {"--", "-", "N/A", "TBD", "NONE", "NULL"}:
        return None
    cleaned = _CURRENCY_PREFIX_RE.sub("", text).replace(",", "").strip()
    if not cleaned:
        return None
    try:
        value = Decimal(cleaned)
    except InvalidOperation as exc:
        raise InvoiceParseError("invalid_money", f"Could not parse monetary value '{raw}'.", status_code=422) from exc
    if value < Decimal("0"):
        raise InvoiceParseError(
            "negative_money", f"Negative monetary value '{raw}' is not allowed.", status_code=422
        )
    return value


def _parse_pack_quantity(size_text: str, description: str) -> int:
    combined = f"{size_text} {description}"
    pack_match = _PACK_RE.search(combined)
    if pack_match:
        raw_qty = pack_match.group(1) or pack_match.group(2)
        if raw_qty:
            qty = int(raw_qty)
            if qty >= 1:
                return qty
    return 1


def _parse_size_and_pack(size_text: str, description: str) -> tuple[Decimal, str, int]:
    """Extract net weight value, unit token, and pack quantity from invoice text."""
    weight_match = _WEIGHT_RE.search(size_text) or _WEIGHT_RE.search(description)
    if not weight_match:
        return Decimal("1"), "pcs", _parse_pack_quantity(size_text, description)

    weight_value = Decimal(weight_match.group(1))
    weight_unit = " ".join(weight_match.group(2).lower().split())
    pack_qty = _parse_pack_quantity(size_text, description)
    return weight_value, weight_unit, pack_qty


def _split_brand_and_name(description: str) -> tuple[str, str]:
    normalized = " ".join(description.split()).strip(" -|,")
    lower = normalized.lower()
    for prefix in _MULTI_WORD_BRANDS:
        if lower.startswith(prefix):
            brand = normalized[: len(prefix)].strip()
            name = normalized[len(prefix) :].strip(" -|/,")
            return brand, name or normalized

    parts = normalized.split(maxsplit=1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return normalized, normalized


def _extract_variant_hint(description: str) -> str | None:
    lower = description.lower()
    if "no shade" in lower or "assorted" in lower or "any shade" in lower:
        return None

    for paren_match in _PAREN_SHADE_RE.finditer(description):
        content = paren_match.group(1).strip()
        if not _WEIGHT_RE.fullmatch(content) and not re.search(r"ml\s*x\s*\d+|gm?\s*x\s*\d+", content, re.I):
            return content

    scrubbed = _WEIGHT_RE.sub(" ", description)
    scrubbed = re.sub(r"\d+(?:\.\d+)?%", " ", scrubbed)
    scrubbed = re.sub(
        r"\b(?:9TO5|PK OF \d+|PACK OF \d+|PACK X\d+|BUNDLE|SPF\s*\d+)\b",
        " ",
        scrubbed,
        flags=re.IGNORECASE,
    )
    match = _SHADE_CODE_RE.search(scrubbed.upper())
    if match:
        candidate = match.group(0).strip()
        if candidate.isdigit() and len(candidate) <= 2:
            return None
        return candidate
    return None


def _build_product_from_text_fields(
    *,
    description: str,
    size_text: str,
    rate_text: str,
    mrp_text: str | None,
    confidence: float = 0.85,
    source_modality: SourceModality = "native_text",
    ocr_confidence: float | None = None,
) -> NormalizedProduct:
    unit_cost = _clean_money_value(rate_text)
    if unit_cost is None:
        raise InvoiceParseError("missing_rate", f"Missing unit rate for invoice line: '{description}'.", status_code=422)
    mrp = _clean_money_value(mrp_text)
    if mrp is not None and mrp <= Decimal("0"):
        mrp = None

    weight_value, weight_unit, pack_quantity = _parse_size_and_pack(size_text, description)
    brand, product_name = _split_brand_and_name(description)
    variant = _extract_variant_hint(description)

    return NormalizedProduct(
        brand=brand,
        product_name=product_name,
        variant_or_shade=variant,
        net_weight_value=weight_value,
        net_weight_unit=weight_unit,
        pack_quantity=pack_quantity,
        unit_cost=unit_cost,
        mrp=mrp,
        extraction_confidence=confidence,
        source_modality=source_modality,
        ocr_confidence=ocr_confidence,
    )


def _is_nykaa_multiline_invoice(content: str) -> bool:
    upper = content.upper()
    return ("SKU #" in upper or "SKU#" in upper) and "HSN#" in upper


def _parse_nykaa_multiline_invoice(
    content: str,
    *,
    source_modality: SourceModality = "native_text",
    ocr_confidence: float | None = None,
) -> list[NormalizedProduct]:
    """Parse Nykaa-style multi-line tax invoices with strict table-body gating (no header bleed)."""
    products: list[NormalizedProduct] = []
    desc_buffer: list[str] = []
    in_table_body = False
    saw_header_start = False
    in_item = False
    seen_sku = False
    seen_hsn = False

    def _reset_block() -> None:
        nonlocal desc_buffer, in_item, seen_sku, seen_hsn
        desc_buffer = []
        in_item = False
        seen_sku = False
        seen_hsn = False

    has_explicit_table_header = bool(_NYKAA_TABLE_START_RE.search(content))
    has_invoice_metadata = bool(_NYKAA_INLINE_METADATA_RE.search(content))
    if not has_explicit_table_header and not has_invoice_metadata:
        in_table_body = True

    def _sanitize_nykaa_description(raw_desc: str) -> str:
        desc = " ".join(raw_desc.split()).strip()
        desc = _NYKAA_BLEED_PREFIX_RE.sub("", desc).strip(" :-|/,")
        return desc

    for raw_line in content.splitlines():
        cleaned_line = " ".join(raw_line.replace("|", " ").split()).strip()
        if not cleaned_line:
            continue

        if _NYKAA_PAGE_BREAK_RE.match(cleaned_line):
            in_table_body = False
            saw_header_start = False
            _reset_block()
            continue

        table_start_match = _NYKAA_TABLE_START_RE.search(cleaned_line)
        if table_start_match:
            in_table_body = False
            saw_header_start = True
            _reset_block()
            trailing = cleaned_line[table_start_match.end() :].strip()
            end_match = _NYKAA_HEADER_END_RE.search(trailing)
            if end_match:
                after_header = trailing[end_match.end() :].strip()
                in_table_body = True
                saw_header_start = False
                if after_header and not _NYKAA_HEADER_FRAGMENT_RE.match(after_header):
                    desc_buffer.append(after_header)
            continue

        if saw_header_start:
            end_match = _NYKAA_HEADER_END_RE.search(cleaned_line)
            if end_match:
                in_table_body = True
                saw_header_start = False
                _reset_block()
                after_header = cleaned_line[end_match.end() :].strip()
                if (
                    after_header
                    and not _NYKAA_HEADER_FRAGMENT_RE.match(after_header)
                    and not _NYKAA_METADATA_LINE_RE.match(after_header)
                    and not _NYKAA_INLINE_METADATA_RE.search(after_header)
                ):
                    desc_buffer.append(after_header)
                continue
            if _NYKAA_HEADER_FRAGMENT_RE.match(cleaned_line) or _NYKAA_METADATA_LINE_RE.match(cleaned_line):
                continue

        if not in_table_body:
            continue

        if (
            _NYKAA_HEADER_FRAGMENT_RE.match(cleaned_line)
            or _NYKAA_METADATA_LINE_RE.match(cleaned_line)
            or _NYKAA_INLINE_METADATA_RE.search(cleaned_line)
        ):
            # Drop stray column-reordered address/GSTIN lines without corrupting an active SKU.
            if not desc_buffer or not seen_sku:
                continue
            continue

        if _NYKAA_SUMMARY_STOP_RE.match(cleaned_line):
            in_table_body = False
            saw_header_start = False
            _reset_block()
            continue

        if _NYKAA_FEE_RE.match(cleaned_line):
            _reset_block()
            continue

        if _NYKAA_SKU_RE.match(cleaned_line):
            if desc_buffer:
                in_item = True
                seen_sku = True
            else:
                _reset_block()
            continue

        if _NYKAA_HSN_RE.match(cleaned_line):
            if seen_sku:
                seen_hsn = True
            else:
                _reset_block()
            continue

        tokens = cleaned_line.split()
        numeric_tokens = [tok.replace(",", "") for tok in tokens]
        is_all_numeric = bool(numeric_tokens) and all(_PLAIN_NUM_TOKEN_RE.match(t) for t in numeric_tokens)

        if is_all_numeric:
            if in_item and seen_sku and seen_hsn and len(numeric_tokens) >= 10:
                sale_price = Decimal(numeric_tokens[0])
                qty_raw = Decimal(numeric_tokens[1])
                net_amt = Decimal(numeric_tokens[-1])
                if qty_raw > Decimal("0"):
                    unit_cost = (net_amt / qty_raw).quantize(_MONEY_QUANT, rounding=ROUND_HALF_UP)
                else:
                    unit_cost = sale_price.quantize(_MONEY_QUANT, rounding=ROUND_HALF_UP)

                description = _sanitize_nykaa_description(" ".join(desc_buffer))
                if not description:
                    _reset_block()
                    continue
                weight_value, weight_unit, pack_qty = _parse_size_and_pack("", description)
                brand, product_name = _split_brand_and_name(description)
                variant = _extract_variant_hint(description)
                confidence = 0.88 if source_modality == "native_text" else (ocr_confidence or 0.70)

                products.append(
                    NormalizedProduct(
                        brand=brand,
                        product_name=product_name,
                        variant_or_shade=variant,
                        net_weight_value=weight_value,
                        net_weight_unit=weight_unit,
                        pack_quantity=pack_qty,
                        unit_cost=unit_cost,
                        mrp=None,
                        extraction_confidence=confidence,
                        source_modality=source_modality,
                        ocr_confidence=ocr_confidence,
                    )
                )
            _reset_block()
            continue

        desc_buffer.append(cleaned_line)

    return products


def _is_order_summary_text(content: str) -> bool:
    lower = content.lower()
    has_marker = any(
        marker in lower
        for marker in ("order details", "bill summary", "items in order", "delivered in", "amazon.in")
    )
    has_currency = bool(_INLINE_PRICE_RE.search(content))
    return has_marker and has_currency


def _parse_order_summary(
    content: str,
    *,
    source_modality: SourceModality = "order_summary",
    ocr_confidence: float | None = None,
) -> list[NormalizedProduct]:
    """Best-effort parser for consumer/quick-commerce order summaries (e.g., Amazon Now)."""
    cleaned_lines: list[str] = []
    for raw_line in content.splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line:
            continue
        if _ORDER_SUMMARY_STOP_RE.match(line):
            break
        if _ORDER_CHROME_RE.match(line):
            continue
        if re.search(r"https?://", line, re.IGNORECASE):
            line = re.sub(r"https?://\S+", "", line).strip()
            if not line:
                continue
        cleaned_lines.append(line)

    products: list[NormalizedProduct] = []
    idx = 0
    while idx < len(cleaned_lines):
        name_line = cleaned_lines[idx]
        if _INLINE_PRICE_RE.search(name_line):
            prices = [Decimal(m.replace(",", "")) for m in _INLINE_PRICE_RE.findall(name_line)]
            text_part = _INLINE_PRICE_RE.sub("", name_line).strip(" |•-")
            if text_part and prices:
                paid_price = min(prices)
                mrp = max(prices) if len(prices) >= 2 and max(prices) > paid_price else None
                has_weight = _WEIGHT_RE.search(text_part) is not None
                weight_value, weight_unit, pack_qty = _parse_size_and_pack(text_part, text_part)
                qty_match = _QTY_UNIT_LINE_RE.search(text_part)
                if qty_match and pack_qty == 1:
                    pack_qty = max(1, int(qty_match.group("qty")))
                item_label = _WEIGHT_RE.sub("", text_part)
                item_label = _QTY_UNIT_LINE_RE.sub("", item_label).strip(" |•-,")
                brand, product_name = _split_brand_and_name(item_label or text_part)
                base_conf = 0.65 if has_weight else 0.55
                if ocr_confidence is not None:
                    base_conf = min(base_conf, ocr_confidence)
                products.append(
                    NormalizedProduct(
                        brand=brand,
                        product_name=product_name,
                        variant_or_shade=None,
                        net_weight_value=weight_value,
                        net_weight_unit=weight_unit,
                        pack_quantity=pack_qty,
                        unit_cost=paid_price,
                        mrp=mrp,
                        extraction_confidence=base_conf,
                        source_modality=source_modality,
                        ocr_confidence=ocr_confidence,
                    )
                )
            idx += 1
            continue

        size_line = ""
        prices = []
        cursor = idx + 1
        while cursor < len(cleaned_lines):
            candidate = cleaned_lines[cursor]
            found_prices = [Decimal(m.replace(",", "")) for m in _INLINE_PRICE_RE.findall(candidate)]
            if found_prices:
                prices.extend(found_prices)
                remainder = _INLINE_PRICE_RE.sub("", candidate).strip(" |•-")
                if remainder and not size_line:
                    size_line = remainder
                cursor += 1
                if len(prices) >= 2:
                    break
                continue
            if not size_line and (_WEIGHT_RE.search(candidate) or _QTY_UNIT_LINE_RE.search(candidate)):
                size_line = candidate
                cursor += 1
                continue
            break

        if prices:
            paid_price = min(prices)
            mrp = max(prices) if len(prices) >= 2 and max(prices) > paid_price else None
            has_weight = _WEIGHT_RE.search(size_line) is not None or _WEIGHT_RE.search(name_line) is not None
            weight_value, weight_unit, pack_qty = _parse_size_and_pack(size_line, name_line)
            qty_match = _QTY_UNIT_LINE_RE.search(size_line)
            if qty_match and pack_qty == 1:
                pack_qty = max(1, int(qty_match.group("qty")))
            brand, product_name = _split_brand_and_name(name_line)
            base_conf = 0.65 if has_weight else 0.55
            if ocr_confidence is not None:
                base_conf = min(base_conf, ocr_confidence)
            products.append(
                NormalizedProduct(
                    brand=brand,
                    product_name=product_name,
                    variant_or_shade=None,
                    net_weight_value=weight_value,
                    net_weight_unit=weight_unit,
                    pack_quantity=pack_qty,
                    unit_cost=paid_price,
                    mrp=mrp,
                    extraction_confidence=base_conf,
                    source_modality=source_modality,
                    ocr_confidence=ocr_confidence,
                )
            )
            idx = cursor
            continue

        idx += 1

    return products


def parse_csv_invoice(content: str) -> list[NormalizedProduct]:
    """Parse structured or vendor-style CSV invoice text into NormalizedProduct records."""
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise InvoiceParseError("invalid_csv", "CSV invoice is missing a header row.", status_code=422)

    products: list[NormalizedProduct] = []
    for raw_row in reader:
        row = {k.strip().lower(): (v.strip() if isinstance(v, str) else "") for k, v in raw_row.items() if k}
        if not any(row.values()):
            continue

        if {"brand", "product_name", "net_weight_value", "net_weight_unit", "unit_cost"}.issubset(row):
            unit_cost = _clean_money_value(row.get("unit_cost"))
            if unit_cost is None:
                raise InvoiceParseError("invalid_csv", "CSV row is missing a valid unit_cost.", status_code=422)
            mrp = _clean_money_value(row.get("mrp"))
            conf_raw = row.get("extraction_confidence") or "0.95"
            pack_raw = row.get("pack_quantity") or "1"
            variant = row.get("variant_or_shade") or None
            modality_raw = row.get("source_modality") or "csv"
            ocr_conf_raw = row.get("ocr_confidence")
            products.append(
                NormalizedProduct(
                    brand=row["brand"],
                    product_name=row["product_name"],
                    variant_or_shade=variant,
                    net_weight_value=Decimal(row["net_weight_value"]),
                    net_weight_unit=row["net_weight_unit"],
                    pack_quantity=int(pack_raw),
                    unit_cost=unit_cost,
                    mrp=mrp,
                    extraction_confidence=float(conf_raw),
                    source_modality=modality_raw,  # type: ignore[arg-type]
                    ocr_confidence=float(ocr_conf_raw) if ocr_conf_raw else None,
                )
            )
            continue

        description = row.get("description") or row.get("product_description") or row.get("item") or ""
        rate = row.get("rate") or row.get("unit_price") or row.get("unit_cost") or ""
        if not description or not rate:
            raise InvoiceParseError(
                "invalid_csv",
                "CSV rows must provide either normalized product columns or description + rate/unit_cost.",
                status_code=422,
            )
        size_text = row.get("size") or row.get("size/pack") or row.get("pack/wt") or ""
        mrp_text = row.get("mrp")
        products.append(
            _build_product_from_text_fields(
                description=description,
                size_text=size_text,
                rate_text=rate,
                mrp_text=mrp_text,
                confidence=0.88,
                source_modality="csv",
            )
        )

    if not products:
        raise InvoiceParseError("empty_csv", "CSV invoice contained no data rows.", status_code=400)
    return products


def parse_txt_invoice(
    content: str,
    *,
    source_modality: SourceModality = "native_text",
    ocr_confidence: float | None = None,
) -> list[NormalizedProduct]:
    """Parse Nykaa multi-line invoices, pipe/whitespace supplier invoices, or order summaries."""
    if _is_nykaa_multiline_invoice(content):
        nykaa_items = _parse_nykaa_multiline_invoice(
            content,
            source_modality=source_modality,
            ocr_confidence=ocr_confidence,
        )
        if nykaa_items:
            return nykaa_items

    products: list[NormalizedProduct] = []
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("-") or stripped.startswith("Notes"):
            continue

        if "|" in stripped:
            parts = [part.strip() for part in stripped.split("|")]
            if len(parts) >= 7 and parts[0].isdigit():
                products.append(
                    _build_product_from_text_fields(
                        description=parts[2],
                        size_text=parts[3],
                        rate_text=parts[5],
                        mrp_text=parts[6],
                        confidence=0.85 if ocr_confidence is None else min(0.85, ocr_confidence),
                        source_modality=source_modality,
                        ocr_confidence=ocr_confidence,
                    )
                )
                continue

        match = _WHITESPACE_ROW_RE.match(stripped)
        if match:
            products.append(
                _build_product_from_text_fields(
                    description=match.group("desc"),
                    size_text=match.group("size"),
                    rate_text=match.group("rate"),
                    mrp_text=match.group("mrp"),
                    confidence=0.85 if ocr_confidence is None else min(0.85, ocr_confidence),
                    source_modality=source_modality,
                    ocr_confidence=ocr_confidence,
                )
            )

    if products:
        return products

    if _is_order_summary_text(content):
        summary_modality: SourceModality = (
            source_modality if source_modality in {"scanned_pdf", "handwritten"} else "order_summary"
        )
        summary_items = _parse_order_summary(
            content,
            source_modality=summary_modality,
            ocr_confidence=ocr_confidence,
        )
        if summary_items:
            return summary_items

    raise InvoiceParseError(
        "unparseable_invoice",
        "No valid invoice line items could be parsed from text content.",
        status_code=422,
    )


def parse_pdf_invoice(data: bytes) -> list[NormalizedProduct]:
    """Extract text from a PDF upload with explicit encryption and scanned-PDF OCR routing."""
    if not data:
        raise InvoiceParseError("empty_file", "PDF invoice upload is empty.", status_code=400)

    try:
        reader = PdfReader(io.BytesIO(data))
    except (PdfReadError, ValueError, OSError) as exc:
        raise InvoiceParseError(
            "corrupt_pdf",
            f"PDF file could not be read: {exc}",
            status_code=422,
        ) from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise InvoiceParseError(
                "encrypted_pdf",
                "PDF invoice is password-protected/encrypted.",
                status_code=400,
            ) from exc
        if not decrypted:
            raise InvoiceParseError(
                "encrypted_pdf",
                "PDF invoice is password-protected/encrypted.",
                status_code=400,
            )

    try:
        extracted_pages = [page.extract_text() or "" for page in reader.pages]
    except (PdfReadError, ValueError, OSError) as exc:
        raise InvoiceParseError(
            "corrupt_pdf",
            f"PDF text extraction failed: {exc}",
            status_code=422,
        ) from exc
    combined_text = "\n".join(extracted_pages).strip()

    if not combined_text:
        ocr_enabled = os.getenv("ENABLE_PDF_OCR", "false").strip().lower() == "true"
        if not ocr_enabled:
            raise InvoiceParseError(
                "ocr_disabled",
                "PDF contained no extractable text (scanned/image PDF). ENABLE_PDF_OCR is false; enable OCR or upload CSV/TXT.",
                status_code=400,
            )
        page_images = render_pdf_pages_to_images(data)
        cleaned_images = [preprocess_image(img, mode="scanned")[0] for img in page_images]
        ocr_result = run_ocr(cleaned_images)
        if not ocr_result.text:
            raise InvoiceParseError(
                "scanned_pdf",
                "PDF contained no extractable text (scanned/image PDF). Enable OCR or upload CSV/TXT.",
                status_code=400,
            )
        return parse_txt_invoice(
            ocr_result.text,
            source_modality=ocr_result.detected_modality,
            ocr_confidence=ocr_result.confidence,
        )

    return parse_txt_invoice(combined_text, source_modality="native_text")


def parse_image_invoice(data: bytes, *, filename: str = "") -> list[NormalizedProduct]:
    """Preprocess and OCR a photographed or handwritten invoice image."""
    if not data:
        raise InvoiceParseError("empty_file", "Uploaded image file is empty.", status_code=400)
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise InvoiceParseError(
            "corrupt_image",
            f"Image file could not be read: {exc}",
            status_code=422,
        ) from exc

    is_handwritten = "handwrit" in filename.lower()
    mode = "handwritten" if is_handwritten else "photo"
    cleaned, _ = preprocess_image(image, mode=mode)
    ocr_result = run_ocr([cleaned], is_handwritten_hint=is_handwritten)
    if not ocr_result.text:
        raise InvoiceParseError(
            "ocr_empty",
            "OCR extracted no text from the uploaded image.",
            status_code=422,
        )
    return parse_txt_invoice(
        ocr_result.text,
        source_modality=ocr_result.detected_modality,
        ocr_confidence=ocr_result.confidence,
    )


def parse_invoice_upload(filename: str, data: bytes) -> list[NormalizedProduct]:
    """Dispatch invoice upload bytes by file extension (.csv, .txt, .pdf, .png, .jpg, .jpeg)."""
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise InvoiceParseError(
            "unsupported_file_type",
            f"Unsupported file type '{ext or 'unknown'}'. Expected one of: .csv, .txt, .pdf, .png, .jpg, .jpeg.",
            status_code=400,
        )
    if not data or not data.strip():
        raise InvoiceParseError("empty_file", "Uploaded invoice file is empty.", status_code=400)
    max_bytes = get_max_upload_bytes()
    if len(data) > max_bytes:
        raise InvoiceParseError(
            "file_too_large",
            f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes.",
            status_code=413,
        )

    if ext == ".pdf":
        return parse_pdf_invoice(data)
    if ext in IMAGE_EXTENSIONS:
        return parse_image_invoice(data, filename=filename)

    text = data.decode("utf-8", errors="replace")
    if ext == ".csv":
        return parse_csv_invoice(text)
    return parse_txt_invoice(text, source_modality="native_text")


__all__ = [
    "DEFAULT_MAX_UPLOAD_BYTES",
    "IMAGE_EXTENSIONS",
    "InvoiceParseError",
    "SUPPORTED_EXTENSIONS",
    "get_max_upload_bytes",
    "parse_csv_invoice",
    "parse_image_invoice",
    "parse_invoice_upload",
    "parse_pdf_invoice",
    "parse_txt_invoice",
]
