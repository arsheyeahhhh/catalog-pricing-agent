"""Unit tests for Layer 1 Pydantic v2 extraction schemas."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.extraction.schemas import InvoiceLineItem, NormalizedProduct


def _valid_invoice_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "line_number": 1,
        "raw_description": "MAYB FIT ME FDN 128 WRM NDE",
        "raw_sku": "MB-128",
        "raw_brand": "Maybelline",
        "raw_unit_size": "30ML",
        "quantity": 12,
        "unit_price": "412.50",
        "line_total": "4950.00",
        "mrp": "649.00",
        "currency": "INR",
        "discount_percent": "2.0",
        "tax_percent": "18.0",
        "raw_line_text": "1 | MB-128 | MAYB FIT ME FDN 128 WRM NDE | 30ML | 12 | 412.50",
    }
    payload.update(overrides)
    return payload


def _valid_normalized_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "brand": "Maybelline",
        "product_name": "Fit Me Matte+Poreless Liquid Foundation",
        "variant_or_shade": "128 Warm Nude",
        "net_weight_value": "30",
        "net_weight_unit": "ml",
        "pack_quantity": 1,
        "unit_cost": Decimal("412.50"),
        "mrp": Decimal("649.00"),
        "extraction_confidence": 0.94,
    }
    payload.update(overrides)
    return payload


class TestInvoiceLineItem:
    """Validation tests for InvoiceLineItem."""

    def test_valid_invoice_line_item(self) -> None:
        item = InvoiceLineItem(**_valid_invoice_payload())
        assert item.line_number == 1
        assert item.unit_price == Decimal("412.50")
        assert item.line_total == Decimal("4950.00")
        assert item.mrp == Decimal("649.00")
        assert item.currency == "INR"

    def test_zero_unit_price_allowed_for_promotional_line(self) -> None:
        item = InvoiceLineItem(**_valid_invoice_payload(unit_price="0.00", line_total=0))
        assert item.unit_price == Decimal("0.00")
        assert item.line_total == Decimal("0")

    @pytest.mark.parametrize("bad_price", [-1, -0.01, "-49.99", Decimal("-0.01")])
    def test_rejects_negative_unit_price(self, bad_price: object) -> None:
        with pytest.raises(ValidationError):
            InvoiceLineItem(**_valid_invoice_payload(unit_price=bad_price))

    @pytest.mark.parametrize("bad_total", [-10, "-0.50", Decimal("-1.00")])
    def test_rejects_negative_line_total(self, bad_total: object) -> None:
        with pytest.raises(ValidationError):
            InvoiceLineItem(**_valid_invoice_payload(line_total=bad_total))

    @pytest.mark.parametrize(
        "bad_currency_str",
        ["N/A", "TBD", "free", "₹499.00", "Rs. 350", "INR 500", "1,200.50", "", "  "],
    )
    def test_rejects_non_numeric_currency_strings(self, bad_currency_str: str) -> None:
        with pytest.raises(ValidationError):
            InvoiceLineItem(**_valid_invoice_payload(unit_price=bad_currency_str))

    def test_rejects_invalid_currency_code_and_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            InvoiceLineItem(**_valid_invoice_payload(currency="inr"))
        with pytest.raises(ValidationError):
            InvoiceLineItem(**_valid_invoice_payload(unexpected_llm_field="hallucinated"))

    def test_rejects_boolean_as_numeric_value(self) -> None:
        with pytest.raises(ValidationError):
            InvoiceLineItem(**_valid_invoice_payload(unit_price=True))
        with pytest.raises(ValidationError):
            InvoiceLineItem(**_valid_invoice_payload(quantity=True))


class TestNormalizedProduct:
    """Validation tests for NormalizedProduct."""

    def test_valid_normalized_product_and_bundle(self) -> None:
        product = NormalizedProduct(
            **_valid_normalized_payload(
                brand="Minimalist",
                product_name="10% Niacinamide Face Serum",
                variant_or_shade=None,
                net_weight_value="30",
                net_weight_unit="ML",
                pack_quantity=2,
                unit_cost="735.00",
                mrp=None,
                extraction_confidence=0.85,
            )
        )
        assert product.variant_or_shade is None
        assert product.net_weight_unit == "ml"
        assert product.pack_quantity == 2
        assert product.unit_cost == Decimal("735.00")
        assert product.mrp is None

    @pytest.mark.parametrize(
        ("raw_unit", "expected_unit"),
        [("g", "g"), ("gm", "g"), ("GMS", "g"), ("grams", "g"), ("ml", "ml"), ("pcs", "pcs"), ("unit", "pcs")],
    )
    def test_canonicalizes_supported_weight_units(self, raw_unit: str, expected_unit: str) -> None:
        product = NormalizedProduct(**_valid_normalized_payload(net_weight_unit=raw_unit))
        assert product.net_weight_unit == expected_unit

    @pytest.mark.parametrize("bad_unit", ["box", "crate", "oz", ""])
    def test_rejects_unsupported_weight_units(self, bad_unit: str) -> None:
        with pytest.raises(ValidationError):
            NormalizedProduct(**_valid_normalized_payload(net_weight_unit=bad_unit))

    @pytest.mark.parametrize("bad_cost", [-1, "-0.01", Decimal("-10.00"), "₹350", "Rs.412", "N/A"])
    def test_rejects_negative_or_non_numeric_unit_cost(self, bad_cost: object) -> None:
        with pytest.raises(ValidationError):
            NormalizedProduct(**_valid_normalized_payload(unit_cost=bad_cost))

    @pytest.mark.parametrize("bad_mrp", [0, "0.00", -50, "-199.00", "₹649", "unknown"])
    def test_rejects_zero_negative_or_non_numeric_mrp(self, bad_mrp: object) -> None:
        with pytest.raises(ValidationError):
            NormalizedProduct(**_valid_normalized_payload(mrp=bad_mrp))

    @pytest.mark.parametrize("valid_conf", [0.0, 0.79, 0.8, 1.0])
    def test_accepts_boundary_confidence_values(self, valid_conf: float) -> None:
        product = NormalizedProduct(**_valid_normalized_payload(extraction_confidence=valid_conf))
        assert product.extraction_confidence == valid_conf

    @pytest.mark.parametrize("invalid_conf", [-0.001, 1.001, math.nan, math.inf, -math.inf, True])
    def test_rejects_out_of_bounds_or_non_finite_confidence(self, invalid_conf: object) -> None:
        with pytest.raises(ValidationError):
            NormalizedProduct(**_valid_normalized_payload(extraction_confidence=invalid_conf))

    def test_rejects_non_positive_weight_or_pack_quantity(self) -> None:
        with pytest.raises(ValidationError):
            NormalizedProduct(**_valid_normalized_payload(net_weight_value=0))
        with pytest.raises(ValidationError):
            NormalizedProduct(**_valid_normalized_payload(pack_quantity=0))
        with pytest.raises(ValidationError):
            NormalizedProduct(**_valid_normalized_payload(extra_field=123))
