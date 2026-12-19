"""Pure deterministic pricing, margin, and anomaly calculations using Decimal."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.extraction.schemas import NormalizedProduct

MONEY_QUANT = Decimal("0.01")
RATIO_QUANT = Decimal("0.0001")
PCT_QUANT = Decimal("0.01")

COST_SPIKE_THRESHOLD_PCT = Decimal("10.00")
MIN_GROSS_MARGIN_PCT = Decimal("15.00")

AnomalyFlag = Literal[
    "cost_spike",
    "low_gross_margin",
    "negative_margin",
    "missing_mrp",
    "missing_baseline_cost",
]


class CatalogPricingInput(Protocol):
    """Structural contract satisfied by CatalogRecord and SKUCandidate."""

    sku_id: str
    pack_quantity: int
    mrp: Decimal
    baseline_cost: Decimal


class PricingResult(BaseModel):
    """Deterministic pricing, margin, drift, and anomaly evaluation for a matched SKU."""

    model_config = ConfigDict(extra="forbid")

    sku_id: str = Field(..., min_length=1)
    pack_quantity: int = Field(..., ge=1)
    effective_unit_cost: Decimal = Field(..., ge=Decimal("0"))
    baseline_unit_cost: Decimal = Field(..., ge=Decimal("0"))
    effective_mrp: Decimal | None = Field(default=None, gt=Decimal("0"))
    catalog_unit_mrp: Decimal = Field(..., gt=Decimal("0"))
    gross_margin_ratio: Decimal | None = None
    gross_margin_pct: Decimal | None = None
    catalog_baseline_margin_pct: Decimal
    cost_change_pct: Decimal | None = None
    margin_drift_pct: Decimal | None = None
    anomaly_flags: list[AnomalyFlag] = Field(default_factory=list)
    has_anomaly: bool = False


def _round_money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def _round_ratio(value: Decimal) -> Decimal:
    return value.quantize(RATIO_QUANT, rounding=ROUND_HALF_UP)


def _round_pct(value: Decimal) -> Decimal:
    return value.quantize(PCT_QUANT, rounding=ROUND_HALF_UP)


def calculate_pricing(
    product: NormalizedProduct,
    catalog_record: CatalogPricingInput,
    *,
    cost_spike_threshold_pct: Decimal = COST_SPIKE_THRESHOLD_PCT,
    min_gross_margin_pct: Decimal = MIN_GROSS_MARGIN_PCT,
) -> PricingResult:
    """Compute per-unit cost, gross margin, drift vs. baseline, and anomaly flags.

    Uses unrounded Decimal intermediates before final ROUND_HALF_UP quantization.
    """
    if product.pack_quantity < 1 or catalog_record.pack_quantity < 1:
        raise ValueError("pack_quantity must be >= 1 for both product and catalog_record.")
    if catalog_record.mrp <= Decimal("0"):
        raise ValueError("catalog_record.mrp must be greater than zero.")
    if catalog_record.baseline_cost < Decimal("0"):
        raise ValueError("catalog_record.baseline_cost cannot be negative.")

    effective_unit_cost_raw = product.unit_cost / Decimal(product.pack_quantity)
    baseline_unit_cost_raw = catalog_record.baseline_cost / Decimal(catalog_record.pack_quantity)
    catalog_unit_mrp_raw = catalog_record.mrp / Decimal(catalog_record.pack_quantity)

    catalog_baseline_margin_pct_raw = (
        (catalog_unit_mrp_raw - baseline_unit_cost_raw) / catalog_unit_mrp_raw
    ) * Decimal("100")

    anomaly_flags: list[AnomalyFlag] = []

    cost_change_pct: Decimal | None = None
    if baseline_unit_cost_raw > Decimal("0"):
        cost_change_pct_raw = (
            (effective_unit_cost_raw - baseline_unit_cost_raw) / baseline_unit_cost_raw
        ) * Decimal("100")
        cost_change_pct = _round_pct(cost_change_pct_raw)
        if cost_change_pct_raw > cost_spike_threshold_pct:
            anomaly_flags.append("cost_spike")
    else:
        anomaly_flags.append("missing_baseline_cost")

    effective_mrp: Decimal | None = None
    gross_margin_ratio: Decimal | None = None
    gross_margin_pct: Decimal | None = None
    margin_drift_pct: Decimal | None = None

    if product.mrp is not None:
        effective_mrp_raw = product.mrp / Decimal(product.pack_quantity)
        effective_mrp = _round_money(effective_mrp_raw)

        gross_margin_ratio_raw = (effective_mrp_raw - effective_unit_cost_raw) / effective_mrp_raw
        gross_margin_pct_raw = gross_margin_ratio_raw * Decimal("100")

        gross_margin_ratio = _round_ratio(gross_margin_ratio_raw)
        gross_margin_pct = _round_pct(gross_margin_pct_raw)
        margin_drift_pct = _round_pct(gross_margin_pct_raw - catalog_baseline_margin_pct_raw)

        if gross_margin_pct_raw < Decimal("0"):
            anomaly_flags.append("low_gross_margin")
            anomaly_flags.append("negative_margin")
        elif gross_margin_pct_raw < min_gross_margin_pct:
            anomaly_flags.append("low_gross_margin")
    else:
        anomaly_flags.append("missing_mrp")

    return PricingResult(
        sku_id=catalog_record.sku_id,
        pack_quantity=product.pack_quantity,
        effective_unit_cost=_round_money(effective_unit_cost_raw),
        baseline_unit_cost=_round_money(baseline_unit_cost_raw),
        effective_mrp=effective_mrp,
        catalog_unit_mrp=_round_money(catalog_unit_mrp_raw),
        gross_margin_ratio=gross_margin_ratio,
        gross_margin_pct=gross_margin_pct,
        catalog_baseline_margin_pct=_round_pct(catalog_baseline_margin_pct_raw),
        cost_change_pct=cost_change_pct,
        margin_drift_pct=margin_drift_pct,
        anomaly_flags=anomaly_flags,
        has_anomaly=bool(anomaly_flags),
    )


__all__ = [
    "AnomalyFlag",
    "COST_SPIKE_THRESHOLD_PCT",
    "CatalogPricingInput",
    "MIN_GROSS_MARGIN_PCT",
    "PricingResult",
    "calculate_pricing",
]
