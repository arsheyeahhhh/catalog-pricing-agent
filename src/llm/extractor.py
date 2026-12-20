"""Opt-in Gemini structured extraction fallback with strict Decimal and source-grounding verification."""

from __future__ import annotations

import json
import logging
import os
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.extraction.schemas import NormalizedProduct
from src.ingestion.models import DocumentSummaryTotals, ParsedDocument

logger = logging.getLogger(__name__)

DEFAULT_LLM_MODEL = "gemini-2.5-flash"
RECONCILIATION_TOLERANCE = Decimal("0.05")
MONEY_QUANT = Decimal("0.01")

_CURRENCY_PREFIX_RE = re.compile(r"(?:INR|Rs\.?|USD|EUR|GBP|[₹$€£])\s*", re.IGNORECASE)
_NUMBER_TOKEN_RE = re.compile(
    r"(?:INR|Rs\.?|USD|EUR|GBP|[₹$€£])?\s*(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?",
    re.IGNORECASE,
)


class LLMExtractionError(ValueError):
    """Explicit error raised when LLM fallback is disabled, unconfigured, or returns invalid output."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


# Plain-string schema passed to Gemini's response_schema converter (no Decimal types).
class _GeminiItemPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    qty: str = "1"
    unit_price: str
    line_total: str | None = None


class _GeminiInvoicePayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    vendor: str | None = None
    currency: str = "INR"
    invoice_date: str | None = None
    items: list[_GeminiItemPayload] = Field(default_factory=list)
    subtotal: str | None = None
    tax: str | None = None
    discount: str | None = None
    grand_total: str | None = None


def _parse_money_strict(value: Any, *, field_name: str, allow_none: bool = True) -> Decimal | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} cannot be null.")
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a string or Decimal, not bool.")
    if isinstance(value, float):
        raise ValueError(f"{field_name} must be a string or Decimal, never float.")
    if isinstance(value, int):
        raise ValueError(f"{field_name} must be a numeric string or Decimal, not int.")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, str):
        cleaned = _CURRENCY_PREFIX_RE.sub("", value.strip()).replace(",", "").strip()
        if not cleaned:
            if allow_none:
                return None
            raise ValueError(f"{field_name} cannot be empty.")
        try:
            dec = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid numeric string for {field_name}: '{value}'.") from exc
    else:
        raise ValueError(f"Unsupported type for {field_name}: {type(value).__name__}.")

    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite.")
    if dec < Decimal("0"):
        raise ValueError(f"{field_name} cannot be negative.")
    return dec.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def _parse_qty_strict(value: Any) -> Decimal:
    parsed = _parse_money_strict(value, field_name="qty", allow_none=False)
    assert parsed is not None
    if parsed <= Decimal("0"):
        raise ValueError("qty must be greater than zero.")
    return parsed


class LLMExtractedItem(BaseModel):
    """Strict Decimal-validated line item proposed by the LLM."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    qty: Decimal = Field(default=Decimal("1.00"))
    unit_price: Decimal
    line_total: Decimal | None = None

    @field_validator("name", mode="before")
    @classmethod
    def _strip_name(cls, v: Any) -> str:
        text = str(v or "").strip()
        if not text:
            raise ValueError("Item name cannot be empty.")
        return text

    @field_validator("qty", mode="before")
    @classmethod
    def _validate_qty(cls, v: Any) -> Decimal:
        return _parse_qty_strict(v)

    @field_validator("unit_price", mode="before")
    @classmethod
    def _validate_unit_price(cls, v: Any) -> Decimal:
        parsed = _parse_money_strict(v, field_name="unit_price", allow_none=False)
        assert parsed is not None
        return parsed

    @field_validator("line_total", mode="before")
    @classmethod
    def _validate_line_total(cls, v: Any) -> Decimal | None:
        return _parse_money_strict(v, field_name="line_total", allow_none=True)


class LLMExtractedInvoice(BaseModel):
    """Strict Decimal-validated invoice proposal returned by Gemini."""

    model_config = ConfigDict(extra="forbid")

    vendor: str | None = None
    currency: str = Field(default="INR", pattern=r"^[A-Z]{3}$")
    invoice_date: str | None = None
    items: list[LLMExtractedItem] = Field(..., min_length=1)
    subtotal: Decimal | None = None
    tax: Decimal | None = None
    discount: Decimal | None = None
    grand_total: Decimal | None = None

    @field_validator("currency", mode="before")
    @classmethod
    def _norm_currency(cls, v: Any) -> str:
        code = str(v or "INR").strip().upper()
        if code in {"₹", "RS", "RS."}:
            return "INR"
        if code == "$":
            return "USD"
        if code == "€":
            return "EUR"
        if code == "£":
            return "GBP"
        return code[:3] if len(code) == 3 and code.isalpha() else "INR"

    @field_validator("subtotal", "tax", "discount", "grand_total", mode="before")
    @classmethod
    def _validate_money_fields(cls, v: Any, info: Any) -> Decimal | None:
        return _parse_money_strict(v, field_name=str(info.field_name), allow_none=True)


class LLMVerificationResult(BaseModel):
    """Deterministic Python verification outcome for an LLM extraction proposal."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["LLM_VERIFIED", "LLM_UNVERIFIED"]
    line_sum: Decimal
    expected_grand_total: Decimal
    reported_grand_total: Decimal | None = None
    reconciliation_diff: Decimal | None = None
    ungrounded_values: list[str] = Field(default_factory=list)
    reason: str | None = None


def is_llm_fallback_enabled() -> bool:
    """Return True only when ENABLE_LLM_FALLBACK is explicitly set to true."""
    return os.getenv("ENABLE_LLM_FALLBACK", "false").strip().lower() == "true"


def _extract_source_numbers(source_text: str) -> set[Decimal]:
    """Extract normalized quantized Decimal values present in source document text."""
    found: set[Decimal] = set()
    for raw_tok in _NUMBER_TOKEN_RE.findall(source_text):
        cleaned = _CURRENCY_PREFIX_RE.sub("", raw_tok).replace(",", "").strip()
        if not cleaned:
            continue
        try:
            dec = Decimal(cleaned)
        except InvalidOperation:
            continue
        if dec.is_finite():
            found.add(dec.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP))
    return found


def verify_llm_extraction(
    extracted: LLMExtractedInvoice,
    *,
    source_text: str = "",
    tolerance: Decimal = RECONCILIATION_TOLERANCE,
) -> LLMVerificationResult:
    """Verify arithmetic reconciliation AND source-text grounding deterministically in Python."""
    line_sum = Decimal("0.00")
    for item in extracted.items:
        line_amt = (
            item.line_total
            if item.line_total is not None
            else (item.unit_price * item.qty).quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)
        )
        line_sum += line_amt
    line_sum = line_sum.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)

    tax = extracted.tax or Decimal("0.00")
    discount = extracted.discount or Decimal("0.00")
    expected = (line_sum + tax - discount).quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)

    diff: Decimal | None = None
    if extracted.grand_total is not None:
        diff = abs(expected - extracted.grand_total).quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)

    # 1. Source grounding check: confirm grand_total, subtotal, and each line_total appear in source text.
    ungrounded: list[str] = []
    if source_text:
        source_numbers = _extract_source_numbers(source_text)
        checks: list[tuple[str, Decimal | None]] = [
            ("grand_total", extracted.grand_total),
            ("subtotal", extracted.subtotal),
        ]
        for idx, item in enumerate(extracted.items, start=1):
            checks.append((f"items[{idx}].line_total", item.line_total))
        for label, val in checks:
            if val is not None and val.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP) not in source_numbers:
                ungrounded.append(f"{label}={format(val, 'f')}")

    if ungrounded:
        return LLMVerificationResult(
            status="LLM_UNVERIFIED",
            line_sum=line_sum,
            expected_grand_total=expected,
            reported_grand_total=extracted.grand_total,
            reconciliation_diff=diff,
            ungrounded_values=ungrounded,
            reason="value_not_in_source",
        )

    # 2. Arithmetic reconciliation check.
    if extracted.grand_total is None:
        return LLMVerificationResult(
            status="LLM_UNVERIFIED",
            line_sum=line_sum,
            expected_grand_total=expected,
            reported_grand_total=None,
            reconciliation_diff=None,
            reason="missing_grand_total",
        )

    assert diff is not None
    if diff <= tolerance:
        return LLMVerificationResult(
            status="LLM_VERIFIED",
            line_sum=line_sum,
            expected_grand_total=expected,
            reported_grand_total=extracted.grand_total,
            reconciliation_diff=diff,
            reason=None,
        )

    return LLMVerificationResult(
        status="LLM_UNVERIFIED",
        line_sum=line_sum,
        expected_grand_total=expected,
        reported_grand_total=extracted.grand_total,
        reconciliation_diff=diff,
        reason="reconciliation_mismatch",
    )


def _build_extraction_prompt(text: str) -> str:
    return (
        "Extract invoice/bill fields as strict JSON matching the schema. "
        "Return ALL numeric/money values (qty, unit_price, line_total, subtotal, tax, discount, grand_total) "
        "as plain decimal strings exactly as written in the document (no calculations, no invented numbers). "
        "Use null if a field is absent.\n\n"
        f"DOCUMENT TEXT:\n{text}"
    )


def _extract_response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, BaseModel):
        return parsed.model_dump_json()
    if isinstance(parsed, dict):
        return json.dumps(parsed)
    raise LLMExtractionError("llm_empty_response", "LLM returned an empty structured response.")


def _validate_payload_dict(raw_payload: dict[str, Any]) -> LLMExtractedInvoice:
    """Validate plain-string JSON payload into strict Decimal domain models."""
    # First reject any JSON float/bool/int sneaking into money fields directly.
    for money_key in ("subtotal", "tax", "discount", "grand_total"):
        val = raw_payload.get(money_key)
        if isinstance(val, (float, bool, int)):
            raise LLMExtractionError(
                "llm_invalid_type",
                f"LLM returned non-string numeric type for '{money_key}': {type(val).__name__}.",
            )
    items = raw_payload.get("items")
    if isinstance(items, list):
        for idx, item in enumerate(items, start=1):
            if isinstance(item, dict):
                for key in ("qty", "unit_price", "line_total"):
                    val = item.get(key)
                    if isinstance(val, (float, bool, int)):
                        raise LLMExtractionError(
                            "llm_invalid_type",
                            f"LLM returned non-string numeric type for 'items[{idx}].{key}': {type(val).__name__}.",
                        )

    # Validate shape against plain-string schema, then convert to strict Decimal model.
    try:
        plain = _GeminiInvoicePayload.model_validate(raw_payload)
        return LLMExtractedInvoice.model_validate(plain.model_dump())
    except ValidationError as exc:
        raise LLMExtractionError(
            "llm_schema_validation_failed",
            f"LLM output failed Pydantic validation: {exc}",
        ) from exc


def extract_invoice_with_llm(
    source_text: str,
    *,
    client: Any | None = None,
) -> tuple[LLMExtractedInvoice, LLMVerificationResult]:
    """Propose structured invoice extraction via Gemini and verify deterministically."""
    if not is_llm_fallback_enabled():
        raise LLMExtractionError(
            "llm_fallback_disabled",
            "ENABLE_LLM_FALLBACK is false; LLM extraction fallback is disabled.",
        )
    if not (source_text or "").strip():
        raise LLMExtractionError("empty_text", "Cannot run LLM extraction on empty text.")

    model_name = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
    if client is None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise LLMExtractionError(
                "missing_gemini_api_key",
                "GEMINI_API_KEY is required when ENABLE_LLM_FALLBACK=true.",
            )
        try:
            from google import genai  # type: ignore[import-not-found]
            from google.genai import types  # type: ignore[import-not-found]
        except ImportError as exc:
            raise LLMExtractionError(
                "missing_google_genai",
                "google-genai SDK is not installed. Run: pip install google-genai",
            ) from exc
        client = genai.Client(api_key=api_key)
        config: Any = types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=_GeminiInvoicePayload,
        )
    else:
        config = {
            "temperature": 0,
            "response_mime_type": "application/json",
            "response_schema": _GeminiInvoicePayload,
        }

    logger.warning(
        "ENABLE_LLM_FALLBACK=true: sending document text (%d chars) to external Gemini API (model=%s).",
        len(source_text),
        model_name,
    )

    response = client.models.generate_content(
        model=model_name,
        contents=_build_extraction_prompt(source_text),
        config=config,
    )
    raw_text = _extract_response_text(response)
    try:
        raw_payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise LLMExtractionError(
            "llm_malformed_json",
            f"LLM returned malformed JSON: {exc}",
        ) from exc

    if not isinstance(raw_payload, dict):
        raise LLMExtractionError("llm_malformed_json", "LLM JSON response must be an object.")

    extracted = _validate_payload_dict(raw_payload)
    verification = verify_llm_extraction(extracted, source_text=source_text)
    return extracted, verification


def llm_extraction_to_parsed_document(
    *,
    filename: str,
    file_format: str,
    extracted: LLMExtractedInvoice,
    verification: LLMVerificationResult,
    page_count: int | None = None,
) -> ParsedDocument:
    """Convert a verified/unverified LLM proposal into a ParsedDocument envelope."""
    vendor = (extracted.vendor or "").strip() or "Unknown"
    products: list[NormalizedProduct] = []
    raw_rows: list[dict[str, Any]] = []

    for idx, item in enumerate(extracted.items, start=1):
        pack_qty = max(1, int(item.qty.to_integral_value(rounding=ROUND_HALF_UP)))
        line_total = (
            item.line_total
            if item.line_total is not None
            else (item.unit_price * item.qty).quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)
        )
        identifiers = {
            "source_row_index": str(idx),
            "llm_verification_status": verification.status,
        }
        if verification.reconciliation_diff is not None:
            identifiers["reconciliation_diff"] = format(verification.reconciliation_diff, "f")
        if verification.reason:
            identifiers["llm_verification_reason"] = verification.reason

        product = NormalizedProduct(
            brand=vendor,
            product_name=item.name,
            variant_or_shade=None,
            net_weight_value=Decimal("1"),
            net_weight_unit="pcs",
            pack_quantity=pack_qty,
            unit_cost=item.unit_price,
            mrp=None,
            extraction_confidence=0.90 if verification.status == "LLM_VERIFIED" else 0.50,
            source_modality="generic_bill",
            raw_product_name=item.name,
            display_name=item.name,
            source_identifiers=identifiers,
        )
        products.append(product)
        raw_rows.append(
            {
                "brand": vendor,
                "product_name": item.name,
                "category": "LLM Extracted",
                "date": extracted.invoice_date,
                "quantity": pack_qty,
                "unit_cost": item.unit_price,
                "line_total": line_total,
                "mrp": None,
                "tax": None,
                "discount": None,
            }
        )

    warnings: list[str] = []
    if verification.status == "LLM_VERIFIED":
        warnings.append(
            f"Extracted by LLM: LLM_VERIFIED (reconciliation_diff={verification.reconciliation_diff})."
        )
    else:
        detail = f"reason={verification.reason}"
        if verification.reconciliation_diff is not None:
            detail += f", reconciliation_diff={verification.reconciliation_diff}"
        if verification.ungrounded_values:
            detail += f", ungrounded={', '.join(verification.ungrounded_values)}"
        warnings.append(f"Extracted by LLM: LLM_UNVERIFIED ({detail}). All rows routed to review queue.")

    totals = DocumentSummaryTotals(
        currency=extracted.currency,
        invoice_date=extracted.invoice_date,
        subtotal=extracted.subtotal,
        tax_amount=extracted.tax,
        discount_amount=extracted.discount,
        grand_total=extracted.grand_total,
    )
    dates = [extracted.invoice_date] if extracted.invoice_date else []

    return ParsedDocument(
        filename=filename,
        file_format=file_format,
        document_type="general_bill",
        source_modality="generic_bill",
        parser_stage="llm_fallback",
        parse_status="OK" if verification.status == "LLM_VERIFIED" else "PARTIAL_PARSE",
        warnings=warnings,
        page_count=page_count,
        currency=extracted.currency,
        vendor_name=vendor,
        date_values=dates,
        summary_totals=totals,
        products=products,
        raw_rows=raw_rows,
        llm_verification_status=verification.status,
        llm_reconciliation_diff=verification.reconciliation_diff,
    )


__all__ = [
    "DEFAULT_LLM_MODEL",
    "LLMExtractedInvoice",
    "LLMExtractedItem",
    "LLMExtractionError",
    "LLMVerificationResult",
    "RECONCILIATION_TOLERANCE",
    "extract_invoice_with_llm",
    "is_llm_fallback_enabled",
    "llm_extraction_to_parsed_document",
    "verify_llm_extraction",
]
