"""Unit tests for Layer 3 deterministic pricing engine and LangGraph workflow."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from src.extraction.schemas import NormalizedProduct
from src.pricing.calculator import calculate_pricing
from src.resolution.matcher import CatalogRecord, ResolutionResult, SKUCandidate
from src.resolution.workflow import run_pricing_workflow


def _make_catalog_record(**overrides: object) -> CatalogRecord:
    data: dict[str, object] = {
        "sku_id": "SKU-MAYB-FM-128-30",
        "brand": "Maybelline",
        "product_name": "Fit Me Matte+Poreless Liquid Foundation",
        "variant_or_shade": "128 Warm Nude",
        "category": "Face Makeup",
        "net_weight_value": Decimal("30"),
        "net_weight_unit": "ml",
        "pack_quantity": 1,
        "mrp": Decimal("649.00"),
        "baseline_cost": Decimal("400.00"),
        "currency": "INR",
    }
    data.update(overrides)
    return CatalogRecord(**data)


def _make_product(**overrides: object) -> NormalizedProduct:
    data: dict[str, object] = {
        "brand": "Maybelline",
        "product_name": "Fit Me Matte+Poreless Liquid Foundation",
        "variant_or_shade": "128 Warm Nude",
        "net_weight_value": Decimal("30"),
        "net_weight_unit": "ml",
        "pack_quantity": 1,
        "unit_cost": Decimal("400.00"),
        "mrp": Decimal("649.00"),
        "extraction_confidence": 0.96,
    }
    data.update(overrides)
    return NormalizedProduct(**data)


def _make_candidate_from_record(record: CatalogRecord, score: float = 0.94) -> SKUCandidate:
    return SKUCandidate(
        sku_id=record.sku_id,
        brand=record.brand,
        product_name=record.product_name,
        variant_or_shade=record.variant_or_shade,
        net_weight_value=record.net_weight_value,
        net_weight_unit=record.net_weight_unit,
        pack_quantity=record.pack_quantity,
        mrp=record.mrp,
        baseline_cost=record.baseline_cost,
        bm25_score=score,
        semantic_score=score,
        attribute_score=1.0,
        combined_score=score,
    )


class TestCalculatePricing:
    """Deterministic Decimal math and anomaly guardrail tests."""

    def test_exact_margin_and_zero_drift(self) -> None:
        record = _make_catalog_record(mrp=Decimal("500.00"), baseline_cost=Decimal("300.00"))
        product = _make_product(mrp=Decimal("500.00"), unit_cost=Decimal("300.00"))

        result = calculate_pricing(product, record)

        assert result.effective_unit_cost == Decimal("300.00")
        assert result.baseline_unit_cost == Decimal("300.00")
        assert result.effective_mrp == Decimal("500.00")
        assert result.gross_margin_ratio == Decimal("0.4000")
        assert result.gross_margin_pct == Decimal("40.00")
        assert result.catalog_baseline_margin_pct == Decimal("40.00")
        assert result.cost_change_pct == Decimal("0.00")
        assert result.margin_drift_pct == Decimal("0.00")
        assert result.anomaly_flags == []
        assert result.has_anomaly is False

    def test_pack_size_unit_cost_division(self) -> None:
        record = _make_catalog_record(
            sku_id="SKU-MIN-NIA10-30-P2",
            pack_quantity=2,
            mrp=Decimal("1200.00"),
            baseline_cost=Decimal("740.00"),
        )
        product = _make_product(
            pack_quantity=2,
            mrp=Decimal("1200.00"),
            unit_cost=Decimal("760.00"),
        )

        result = calculate_pricing(product, record)

        assert result.effective_unit_cost == Decimal("380.00")
        assert result.baseline_unit_cost == Decimal("370.00")
        assert result.effective_mrp == Decimal("600.00")
        assert result.catalog_unit_mrp == Decimal("600.00")
        # (600 - 380) / 600 = 0.366666... -> 0.3667 / 36.67%
        assert result.gross_margin_ratio == Decimal("0.3667")
        assert result.gross_margin_pct == Decimal("36.67")
        # Baseline margin: (600 - 370) / 600 = 38.3333...% -> drift = -1.67%
        assert result.catalog_baseline_margin_pct == Decimal("38.33")
        assert result.margin_drift_pct == Decimal("-1.67")
        # Cost change: (380 - 370) / 370 = 2.7027...% -> 2.70%
        assert result.cost_change_pct == Decimal("2.70")
        assert result.has_anomaly is False

    def test_cost_spike_threshold_boundary(self) -> None:
        record = _make_catalog_record(mrp=Decimal("1000.00"), baseline_cost=Decimal("500.00"))

        exact_ten_pct = calculate_pricing(
            _make_product(mrp=Decimal("1000.00"), unit_cost=Decimal("550.00")),
            record,
        )
        assert exact_ten_pct.cost_change_pct == Decimal("10.00")
        assert "cost_spike" not in exact_ten_pct.anomaly_flags

        over_ten_pct = calculate_pricing(
            _make_product(mrp=Decimal("1000.00"), unit_cost=Decimal("550.05")),
            record,
        )
        assert over_ten_pct.cost_change_pct == Decimal("10.01")
        assert "cost_spike" in over_ten_pct.anomaly_flags
        assert over_ten_pct.has_anomaly is True

    def test_low_and_negative_gross_margin_flags(self) -> None:
        record = _make_catalog_record(mrp=Decimal("1000.00"), baseline_cost=Decimal("820.00"))

        exact_floor = calculate_pricing(
            _make_product(mrp=Decimal("1000.00"), unit_cost=Decimal("850.00")),
            record,
        )
        assert exact_floor.gross_margin_pct == Decimal("15.00")
        assert "low_gross_margin" not in exact_floor.anomaly_flags

        below_floor = calculate_pricing(
            _make_product(mrp=Decimal("1000.00"), unit_cost=Decimal("850.10")),
            record,
        )
        assert below_floor.gross_margin_pct == Decimal("14.99")
        assert "low_gross_margin" in below_floor.anomaly_flags
        assert "negative_margin" not in below_floor.anomaly_flags

        negative_margin = calculate_pricing(
            _make_product(mrp=Decimal("1000.00"), unit_cost=Decimal("1050.00")),
            record,
        )
        assert negative_margin.gross_margin_pct == Decimal("-5.00")
        assert "low_gross_margin" in negative_margin.anomaly_flags
        assert "negative_margin" in negative_margin.anomaly_flags
        assert "cost_spike" in negative_margin.anomaly_flags

    def test_missing_mrp_handling(self) -> None:
        record = _make_catalog_record(mrp=Decimal("1150.00"), baseline_cost=Decimal("760.00"))
        product = _make_product(mrp=None, unit_cost=Decimal("755.00"))

        result = calculate_pricing(product, record)

        assert result.effective_mrp is None
        assert result.gross_margin_ratio is None
        assert result.gross_margin_pct is None
        assert result.margin_drift_pct is None
        assert result.catalog_baseline_margin_pct == Decimal("33.91")
        assert result.cost_change_pct == Decimal("-0.66")
        assert result.anomaly_flags == ["missing_mrp"]
        assert result.has_anomaly is True

    def test_zero_baseline_cost_flags_missing_baseline_cost(self) -> None:
        record = _make_catalog_record(mrp=Decimal("500.00"), baseline_cost=Decimal("0.00"))
        product = _make_product(mrp=Decimal("500.00"), unit_cost=Decimal("250.00"))

        result = calculate_pricing(product, record)

        assert result.cost_change_pct is None
        assert "missing_baseline_cost" in result.anomaly_flags
        assert result.has_anomaly is True


class TestLangGraphWorkflow:
    """End-to-end LangGraph routing tests with mocked SKU resolution."""

    def test_match_without_anomalies_routes_to_approve(self, tmp_path: Path) -> None:
        record = _make_catalog_record(mrp=Decimal("649.00"), baseline_cost=Decimal("415.00"))
        candidate = _make_candidate_from_record(record, score=0.95)
        product = _make_product(mrp=Decimal("649.00"), unit_cost=Decimal("412.50"))

        state = run_pricing_workflow(
            product,
            resolver=lambda _p: ResolutionResult(
                decision="MATCH",
                confidence=0.95,
                best_match=candidate,
                candidates=[candidate],
                review_reasons=[],
            ),
            review_queue_dir=tmp_path,
        )

        assert state["final_status"] == "APPROVED"
        assert state["pricing"] is not None
        assert state["pricing"].has_anomaly is False
        assert state["review_queue_path"] is None
        assert any(step.startswith("calculate_pricing:") for step in state["audit_trail"])
        assert "approve" in state["audit_trail"]
        assert list(tmp_path.glob("*.json")) == []

    def test_match_with_cost_spike_routes_to_flag_anomalies(self, tmp_path: Path) -> None:
        record = _make_catalog_record(mrp=Decimal("649.00"), baseline_cost=Decimal("400.00"))
        candidate = _make_candidate_from_record(record, score=0.93)
        product = _make_product(mrp=Decimal("649.00"), unit_cost=Decimal("460.00"))

        state = run_pricing_workflow(
            product,
            resolver=lambda _p: ResolutionResult(
                decision="MATCH",
                confidence=0.93,
                best_match=candidate,
                candidates=[candidate],
                review_reasons=[],
            ),
            review_queue_dir=tmp_path,
        )

        assert state["final_status"] == "ANOMALY_FLAGGED"
        assert state["pricing"] is not None
        assert "cost_spike" in state["pricing"].anomaly_flags
        assert state["review_queue_path"] is None
        assert any(step.startswith("flag_anomalies:") for step in state["audit_trail"])

    def test_needs_review_routes_to_review_queue(self, tmp_path: Path) -> None:
        record = _make_catalog_record()
        candidate = _make_candidate_from_record(record, score=0.72)
        product = _make_product(variant_or_shade=None)

        state = run_pricing_workflow(
            product,
            resolver=lambda _p: ResolutionResult(
                decision="NEEDS_REVIEW",
                confidence=0.72,
                best_match=candidate,
                candidates=[candidate],
                review_reasons=["missing_variant_or_shade", "confidence_below_threshold"],
            ),
            review_queue_dir=tmp_path,
        )

        assert state["final_status"] == "REVIEW_QUEUED"
        assert state["pricing"] is None
        assert state["review_queue_path"] is not None
        queued_file = Path(state["review_queue_path"])
        assert queued_file.exists()
        payload = json.loads(queued_file.read_text(encoding="utf-8"))
        assert payload["resolution"]["decision"] == "NEEDS_REVIEW"

    def test_new_sku_routes_to_review_queue(self, tmp_path: Path) -> None:
        product = _make_product(brand="Dyson", product_name="Airwrap Multi-Styler")

        state = run_pricing_workflow(
            product,
            resolver=lambda _p: ResolutionResult(
                decision="NEW_SKU",
                confidence=0.18,
                best_match=None,
                candidates=[],
                review_reasons=["no_credible_match"],
            ),
            review_queue_dir=tmp_path,
        )

        assert state["final_status"] == "REVIEW_QUEUED"
        assert state["pricing"] is None
        assert state["review_queue_path"] is not None
        assert Path(state["review_queue_path"]).exists()
        assert "route_to_review_queue:NEW_SKU" in state["audit_trail"]
