"""Strict Pydantic v2 contracts for Layer 1 invoice extraction and normalization."""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

WeightUnit = Literal["g", "ml", "kg", "l", "pcs"]
SourceModality = Literal[
    "native_text",
    "csv",
    "spreadsheet",
    "generic_bill",
    "scanned_pdf",
    "order_summary",
    "handwritten",
]

_PLAIN_NUMERIC_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")

_UNIT_ALIASES: dict[str, WeightUnit] = {
    "g": "g",
    "gm": "g",
    "gms": "g",
    "gram": "g",
    "grams": "g",
    "ml": "ml",
    "mls": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "millilitre": "ml",
    "millilitres": "ml",
    "kg": "kg",
    "kgs": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "l": "l",
    "lt": "l",
    "ltr": "l",
    "ltrs": "l",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    "pc": "pcs",
    "pcs": "pcs",
    "piece": "pcs",
    "pieces": "pcs",
    "unit": "pcs",
    "units": "pcs",
    "count": "pcs",
    "wipe": "pcs",
    "wipes": "pcs",
    "usable wipe": "pcs",
    "usable wipes": "pcs",
}


def _reject_bool(value: Any) -> Any:
    """Prevent Python booleans from silently coercing to 0 or 1 in numeric fields."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid for numeric fields.")
    return value


def _parse_plain_decimal(value: Any, *, allow_zero: bool, label: str) -> Decimal:
    """Parse a finite plain numeric input into Decimal without stripping currency text."""
    _reject_bool(value)

    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite.")
        dec = Decimal(str(value))
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned or not _PLAIN_NUMERIC_RE.match(cleaned):
            raise ValueError(
                f"{label} must be a plain numeric value without currency symbols or non-numeric text."
            )
        try:
            dec = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(f"{label} could not be parsed as a valid decimal.") from exc
    else:
        raise ValueError(f"{label} must be a numeric value or plain numeric string.")

    if not dec.is_finite():
        raise ValueError(f"{label} must be finite.")
    if allow_zero:
        if dec < Decimal("0"):
            raise ValueError(f"{label} cannot be negative.")
    elif dec <= Decimal("0"):
        raise ValueError(f"{label} must be greater than zero.")
    return dec


def _validate_non_negative_money(value: Any) -> Decimal:
    return _parse_plain_decimal(value, allow_zero=True, label="Monetary amount")


def _validate_positive_money(value: Any) -> Decimal:
    return _parse_plain_decimal(value, allow_zero=False, label="MRP")


def _validate_positive_decimal(value: Any) -> Decimal:
    return _parse_plain_decimal(value, allow_zero=False, label="Numeric measurement")


def _validate_percentage(value: Any) -> Decimal:
    dec = _parse_plain_decimal(value, allow_zero=True, label="Percentage")
    if dec > Decimal("100"):
        raise ValueError("Percentage cannot exceed 100.")
    return dec


NonNegativeMoney = Annotated[Decimal, BeforeValidator(_validate_non_negative_money)]
PositiveMoney = Annotated[Decimal, BeforeValidator(_validate_positive_money)]
PositiveDecimal = Annotated[Decimal, BeforeValidator(_validate_positive_decimal)]
Percentage = Annotated[Decimal, BeforeValidator(_validate_percentage)]
StrictIntNoBool = Annotated[int, BeforeValidator(_reject_bool)]
StrictFloatNoBool = Annotated[float, BeforeValidator(_reject_bool)]


class InvoiceLineItem(BaseModel):
    """Raw/extracted line item parsed from a supplier invoice."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    line_number: StrictIntNoBool = Field(..., ge=1)
    raw_description: str = Field(..., min_length=1)
    raw_sku: str | None = None
    raw_brand: str | None = None
    raw_unit_size: str | None = None
    quantity: StrictIntNoBool = Field(..., ge=1)
    unit_price: NonNegativeMoney
    line_total: NonNegativeMoney | None = None
    mrp: PositiveMoney | None = None
    currency: str = Field(default="INR", pattern=r"^[A-Z]{3}$")
    discount_percent: Percentage | None = None
    tax_percent: Percentage | None = None
    raw_line_text: str | None = None


class NormalizedProduct(BaseModel):
    """Canonicalized product payload extracted from an invoice line item."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    brand: str = Field(..., min_length=1)
    product_name: str = Field(..., min_length=1)
    variant_or_shade: str | None = None
    net_weight_value: PositiveDecimal
    net_weight_unit: WeightUnit
    pack_quantity: StrictIntNoBool = Field(default=1, ge=1)
    unit_cost: NonNegativeMoney
    mrp: PositiveMoney | None = None
    extraction_confidence: StrictFloatNoBool = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    source_modality: SourceModality = "native_text"
    ocr_confidence: StrictFloatNoBool | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    raw_product_name: str | None = None
    display_name: str | None = None
    source_identifiers: dict[str, str] = Field(default_factory=dict)
    catalog_applicability: Literal["CATALOG_APPLICABLE", "CATALOG_NOT_APPLICABLE"] | None = None

    @field_validator("net_weight_unit", mode="before")
    @classmethod
    def _canonicalize_weight_unit(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("net_weight_unit must be a string.")
        normalized = value.strip().lower()
        if normalized not in _UNIT_ALIASES:
            raise ValueError(
                f"Unsupported net_weight_unit '{value}'. Expected one of: g, ml, kg, l, pcs (or standard aliases)."
            )
        return _UNIT_ALIASES[normalized]


__all__ = [
    "InvoiceLineItem",
    "NormalizedProduct",
    "SourceModality",
    "WeightUnit",
]
