"""Deterministic invoice parser supporting CSV, TXT, and PDF uploads without live LLM calls."""

from __future__ import annotations

import csv
import io
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pypdf import PdfReader

from src.extraction.schemas import NormalizedProduct

SUPPORTED_EXTENSIONS = {".csv", ".txt", ".pdf"}

_CURRENCY_PREFIX_RE = re.compile(r"^(?:INR|Rs\.?|USD|EUR|GBP|₹|\$|€|£)\s*", re.IGNORECASE)
_WEIGHT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(gms|gm|grams|gram|g|mls|ml|kgs|kg|ltr|lt|l|pcs|pc)\b",
    re.IGNORECASE,
)
_PACK_RE = re.compile(
    r"(?:pk\s*of\s*|pack\s*of\s*|bundle\s*pack\s*x\s*|pack\s*x\s*|pack\s*|\bx\s*)(\d+)\b",
    re.IGNORECASE,
)
_MULTI_WORD_BRANDS = (
    "nykaa cosmetics",
    "l'oreal paris",
    "l'or par",
    "dot & key",
    "minimalist",
    "maybelline",
    "neutrogena",
    "cetaphil",
    "garnier",
    "m.a.c",
    "lakme",
    "plum",
    "mac",
)
_WHITESPACE_ROW_RE = re.compile(
    r"^\s*\d{1,3}\s+"
    r"\S+\s+"
    r"(?P<desc>.+?)\s+"
    r"(?P<size>\d+(?:\.\d+)?\s*(?:gms|gm|grams|gram|g|mls|ml|kgs|kg|ltr|lt|l|pcs|pc)(?:\s*\([^)]*\)|\s*x\s*\d+)?)\s+"
    r"(?P<qty>\d+)\s+"
    r"(?P<rate>(?:INR|Rs\.?|₹|\$|€|£)?\s*[\d,]+(?:\.\d+)?)\s+"
    r"(?:(?P<disc>\d+(?:\.\d+)?)\s+)?"
    r"(?P<mrp>--|-|N/A|TBD|(?:INR|Rs\.?|₹|\$|€|£)?\s*[\d,]+(?:\.\d+)?)\s+"
    r"(?P<total>(?:INR|Rs\.?|₹|\$|€|£)?\s*[\d,]+(?:\.\d+)?)\s*$",
    re.IGNORECASE,
)
_SHADE_CODE_RE = re.compile(
    r"\b(?:\d{3}|[A-Z]{2}\d{2}|\d{2}[A-Z])(?:\s+[A-Z]{2,}(?:\s+[A-Z]{2,})?)?\b"
)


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
        raise ValueError(f"Could not parse monetary value '{raw}'.") from exc
    if value < Decimal("0"):
        raise ValueError(f"Negative monetary value '{raw}' is not allowed.")
    return value


def _parse_size_and_pack(size_text: str, description: str) -> tuple[Decimal, str, int]:
    """Extract net weight value, unit token, and pack quantity from invoice text."""
    weight_match = _WEIGHT_RE.search(size_text) or _WEIGHT_RE.search(description)
    if not weight_match:
        return Decimal("1"), "pcs", _parse_pack_quantity(size_text, description)

    weight_value = Decimal(weight_match.group(1))
    weight_unit = weight_match.group(2).lower()
    pack_qty = _parse_pack_quantity(size_text, description)
    return weight_value, weight_unit, pack_qty


def _parse_pack_quantity(size_text: str, description: str) -> int:
    combined = f"{size_text} {description}"
    pack_match = _PACK_RE.search(combined)
    if pack_match:
        qty = int(pack_match.group(1))
        if qty >= 1:
            return qty
    return 1


def _split_brand_and_name(description: str) -> tuple[str, str]:
    normalized = " ".join(description.split()).strip()
    lower = normalized.lower()
    for prefix in _MULTI_WORD_BRANDS:
        if lower.startswith(prefix):
            brand = normalized[: len(prefix)].strip()
            name = normalized[len(prefix) :].strip(" -|/")
            return brand, name or normalized

    parts = normalized.split(maxsplit=1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return normalized, normalized


def _extract_variant_hint(description: str) -> str | None:
    lower = description.lower()
    if "no shade" in lower or "assorted" in lower:
        return None
    scrubbed = _WEIGHT_RE.sub(" ", description)
    scrubbed = re.sub(r"\d+(?:\.\d+)?%", " ", scrubbed)
    scrubbed = re.sub(r"\b(?:9TO5|PK OF \d+|PACK X\d+|BUNDLE)\b", " ", scrubbed, flags=re.IGNORECASE)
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
        raise ValueError(f"Missing unit rate for invoice line: '{description}'.")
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


def parse_csv_invoice(content: str) -> list[NormalizedProduct]:
    """Parse structured or vendor-style CSV invoice text into NormalizedProduct records."""
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise ValueError("CSV invoice is missing a header row.")

    products: list[NormalizedProduct] = []
    for raw_row in reader:
        row = {k.strip().lower(): (v.strip() if isinstance(v, str) else "") for k, v in raw_row.items() if k}
        if not any(row.values()):
            continue

        if {"brand", "product_name", "net_weight_value", "net_weight_unit", "unit_cost"}.issubset(row):
            unit_cost = _clean_money_value(row.get("unit_cost"))
            if unit_cost is None:
                raise ValueError("CSV row is missing a valid unit_cost.")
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
            raise ValueError(
                "CSV rows must provide either normalized product columns or description + rate/unit_cost."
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
        raise ValueError("CSV invoice contained no data rows.")
    return products


def parse_txt_invoice(content: str) -> list[NormalizedProduct]:
    """Parse pipe-delimited or whitespace-column supplier TXT invoices."""
    products: list[NormalizedProduct] = []

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("-") or stripped.startswith("Notes"):
            continue

        if "|" in stripped:
            parts = [part.strip() for part in stripped.split("|")]
            if len(parts) >= 7 and parts[0].isdigit():
                description = parts[2]
                size_text = parts[3]
                rate_text = parts[5]
                mrp_text = parts[6]
                products.append(
                    _build_product_from_text_fields(
                        description=description,
                        size_text=size_text,
                        rate_text=rate_text,
                        mrp_text=mrp_text,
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

    if not products:
        raise ValueError("No valid invoice line items could be parsed from text content.")
    return products


def parse_pdf_invoice(data: bytes) -> list[NormalizedProduct]:
    """Extract text from a PDF upload using pypdf and delegate to TXT line parsing."""
    if not data:
        raise ValueError("PDF invoice upload is empty.")
    reader = PdfReader(io.BytesIO(data))
    extracted_pages = [page.extract_text() or "" for page in reader.pages]
    combined_text = "\n".join(extracted_pages).strip()
    if not combined_text:
        raise ValueError("PDF invoice contained no extractable text.")
    return parse_txt_invoice(combined_text)


def parse_invoice_upload(filename: str, data: bytes) -> list[NormalizedProduct]:
    """Dispatch invoice upload bytes by file extension (.csv, .txt, .pdf)."""
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or 'unknown'}'. Expected one of: .csv, .txt, .pdf."
        )
    if not data or not data.strip():
        raise ValueError("Uploaded invoice file is empty.")

    if ext == ".pdf":
        return parse_pdf_invoice(data)

    text = data.decode("utf-8", errors="replace")
    if ext == ".csv":
        return parse_csv_invoice(text)
    return parse_txt_invoice(text)


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "parse_csv_invoice",
    "parse_invoice_upload",
    "parse_pdf_invoice",
    "parse_txt_invoice",
]
