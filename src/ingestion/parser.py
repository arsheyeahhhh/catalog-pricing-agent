"""Deterministic invoice and order-summary parser supporting CSV, TXT, and PDF uploads."""

from __future__ import annotations

import csv
import io
import os
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from src.extraction.schemas import NormalizedProduct

SUPPORTED_EXTENSIONS = {".csv", ".txt", ".pdf"}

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
_NYKAA_SKIP_LINE_RE = re.compile(
    r"^(?:"
    r"registered\s+address|"
    r"104,\s*vasan|"
    r"u74999mh|"
    r"for\s+more\s+information|"
    r"invoice\s+price\s+includes|"
    r"all\s+disputes|"
    r"•\s*all\s+disputes|"
    r"page\s+\d+\s*/\s*\d+|"
    r"retail\s*/\s*tax\s+invoice|"
    r"shipping\s*&\s*billing|"
    r"address\s*:|"
    r"order\s*#|date\s*:|"
    r"billing\s*state|place\s+of\s*supply|buyer\s+uid|delivery\s*#|"
    r"invoice\s*#|sold\s+by|gstin\s*#|"
    r"product\s+description|sale(?:\s*price)?$|price$|qty\s+disc|qty$|disc$|rate\s+amt|net(?:\s*amt)?$|amt$|"
    r"item\(s\)\s+in|the\s+box|"
    r"cod\s+charge|shipping\s*&\s*platform|platform\s+fees|fees$|giftwrap\s+charge|gift\s*wrap|"
    r"discount\b|wallet\s*:|gv\s+value|tax\s+amount|state\s+entry\s+tax|round\s+off|grand\s+total|"
    r"refund\s+amount|declaration\s+i|customer\s+self\s+declaration|purpose\s+and\s+not|"
    r"28\s+khasra|nh-1,|140401|03aafcn|pragya|g93\s+phase|new\s+delhi|india\s*-\s*110047"
    r")",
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


class InvoiceParseError(ValueError):
    """Structured parse error carrying an error_code and HTTP status hint."""

    def __init__(self, error_code: str, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.status_code = status_code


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
    scrubbed = re.sub(r"\b(?:9TO5|PK OF \d+|PACK OF \d+|PACK X\d+|BUNDLE|SPF\s*\d+)\b", " ", scrubbed, flags=re.IGNORECASE)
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
    )


def _is_nykaa_multiline_invoice(content: str) -> bool:
    upper = content.upper()
    return ("SKU #" in upper or "SKU#" in upper) and "HSN#" in upper


def _parse_nykaa_multiline_invoice(content: str) -> list[NormalizedProduct]:
    """Parse Nykaa-style multi-line tax invoices (supporting optional pipe delimiters)."""
    products: list[NormalizedProduct] = []
    desc_buffer: list[str] = []
    in_item = False
    seen_sku = False
    seen_hsn = False

    def _reset_block() -> None:
        nonlocal desc_buffer, in_item, seen_sku, seen_hsn
        desc_buffer = []
        in_item = False
        seen_sku = False
        seen_hsn = False

    for raw_line in content.splitlines():
        cleaned_line = " ".join(raw_line.replace("|", " ").split()).strip()
        if not cleaned_line:
            continue

        if _NYKAA_SKIP_LINE_RE.match(cleaned_line):
            # Fee lines start a non-SKU block; clear buffer so they never leak into the next SKU.
            if re.match(r"^(?:cod\s+charge|shipping\s*&\s*platform|giftwrap\s+charge)", cleaned_line, re.I):
                _reset_block()
            continue

        sku_match = _NYKAA_SKU_RE.match(cleaned_line)
        if sku_match:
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
                # HSN row without SKU# belongs to a non-SKU fee/charge row.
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

                description = " ".join(desc_buffer).strip()
                weight_value, weight_unit, pack_qty = _parse_size_and_pack("", description)
                brand, product_name = _split_brand_and_name(description)
                variant = _extract_variant_hint(description)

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
                        extraction_confidence=0.88,
                    )
                )
            _reset_block()
            continue

        # Ignore lines that look like tax column continuations or addresses.
        if re.match(
            r"^(?:punjab|delhi|india|patiala|mumbai|fssai|hsn|cgst|sgst|igst|nh-1|village)\b",
            cleaned_line,
            re.I,
        ):
            continue
        if cleaned_line.startswith(":") or re.match(r"^\d{2}/\d{2}/\d{4}", cleaned_line):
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


def _parse_order_summary(content: str) -> list[NormalizedProduct]:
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
            # Handle single-line compact entry like "Sprite Soft Drink 2 L • 1 unit ₹85 ₹100".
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
                        extraction_confidence=0.65 if has_weight else 0.55,
                    )
                )
            idx += 1
            continue

        size_line = ""
        prices: list[Decimal] = []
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
                # Stop collecting once we have seen dual prices or next non-price item starts.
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
                    extraction_confidence=0.65 if has_weight else 0.55,
                )
            )
            idx = cursor
            continue

        idx += 1

    return products


def _run_cpu_pdf_ocr(data: bytes) -> str:
    """Opt-in CPU-only OCR fallback gated by ENABLE_PDF_OCR=true."""
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
        import pytesseract  # type: ignore[import-not-found]
    except ImportError as exc:
        raise InvoiceParseError(
            "ocr_unavailable",
            "ENABLE_PDF_OCR=true, but optional CPU OCR dependencies (pypdfium2, pytesseract) are not installed.",
            status_code=400,
        ) from exc

    document = pdfium.PdfDocument(data)
    pages_text: list[str] = []
    for page_index in range(len(document)):
        bitmap = document[page_index].render(scale=2.0)
        pil_image = bitmap.to_pil()
        pages_text.append(pytesseract.image_to_string(pil_image) or "")
    return "\n".join(pages_text).strip()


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
            )
        )

    if not products:
        raise InvoiceParseError("empty_csv", "CSV invoice contained no data rows.", status_code=400)
    return products


def parse_txt_invoice(content: str) -> list[NormalizedProduct]:
    """Parse Nykaa multi-line invoices, pipe/whitespace supplier invoices, or order summaries."""
    if _is_nykaa_multiline_invoice(content):
        nykaa_items = _parse_nykaa_multiline_invoice(content)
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
                        confidence=0.85,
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
                    confidence=0.85,
                )
            )

    if products:
        return products

    if _is_order_summary_text(content):
        summary_items = _parse_order_summary(content)
        if summary_items:
            return summary_items

    raise InvoiceParseError(
        "unparseable_invoice",
        "No valid invoice line items could be parsed from text content.",
        status_code=422,
    )


def parse_pdf_invoice(data: bytes) -> list[NormalizedProduct]:
    """Extract text from a PDF upload with explicit encryption and scanned-PDF diagnostics."""
    if not data:
        raise InvoiceParseError("empty_file", "PDF invoice upload is empty.", status_code=400)

    try:
        reader = PdfReader(io.BytesIO(data))
    except PdfReadError as exc:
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

    extracted_pages = [page.extract_text() or "" for page in reader.pages]
    combined_text = "\n".join(extracted_pages).strip()

    if not combined_text:
        ocr_enabled = os.getenv("ENABLE_PDF_OCR", "false").strip().lower() == "true"
        if not ocr_enabled:
            raise InvoiceParseError(
                "scanned_pdf",
                "PDF contained no extractable text (scanned/image PDF). Enable OCR or upload CSV/TXT.",
                status_code=400,
            )
        combined_text = _run_cpu_pdf_ocr(data)
        if not combined_text:
            raise InvoiceParseError(
                "scanned_pdf",
                "PDF contained no extractable text (scanned/image PDF). Enable OCR or upload CSV/TXT.",
                status_code=400,
            )

    return parse_txt_invoice(combined_text)


def parse_invoice_upload(filename: str, data: bytes) -> list[NormalizedProduct]:
    """Dispatch invoice upload bytes by file extension (.csv, .txt, .pdf)."""
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise InvoiceParseError(
            "unsupported_file_type",
            f"Unsupported file type '{ext or 'unknown'}'. Expected one of: .csv, .txt, .pdf.",
            status_code=400,
        )
    if not data or not data.strip():
        raise InvoiceParseError("empty_file", "Uploaded invoice file is empty.", status_code=400)

    if ext == ".pdf":
        return parse_pdf_invoice(data)

    text = data.decode("utf-8", errors="replace")
    if ext == ".csv":
        return parse_csv_invoice(text)
    return parse_txt_invoice(text)


__all__ = [
    "InvoiceParseError",
    "SUPPORTED_EXTENSIONS",
    "parse_csv_invoice",
    "parse_invoice_upload",
    "parse_pdf_invoice",
    "parse_txt_invoice",
]
