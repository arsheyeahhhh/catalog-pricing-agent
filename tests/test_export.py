"""Offline unit tests for preprocessing, OCR fallbacks, CSV/Excel exports, and export endpoints."""

from __future__ import annotations

import csv
import io
import shutil
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from PIL import Image, ImageDraw

from src.api.main import create_app
from src.export.analytics_export import (
    LINE_ITEMS_COLUMNS,
    build_analytics_summary_rows,
    build_line_items_rows,
    export_to_csv_bytes,
    export_to_xlsx_bytes,
)
from src.ingestion.errors import InvoiceParseError
from src.ingestion.ocr import resolve_ocr_device, run_ocr
from src.ingestion.parser import parse_pdf_invoice
from src.ingestion.preprocess import preprocess_image
from src.resolution.matcher import DEFAULT_CATALOG_PATH, HybridSKUMatcher
from tests.test_resolution import DeterministicCharNgramEmbedding


def _make_synthetic_page() -> Image.Image:
    image = Image.new("RGB", (320, 120), color=(240, 240, 240))
    draw = ImageDraw.Draw(image)
    for y in (20, 48, 76):
        draw.rectangle([20, y, 290, y + 10], fill=(40, 40, 40))
    return image.rotate(4.0, fillcolor=(240, 240, 240))


@pytest.mark.parametrize("mode", ["scanned", "photo", "handwritten"])
def test_preprocess_image_modes(mode: str) -> None:
    page = _make_synthetic_page()
    cleaned, report = preprocess_image(page, mode=mode)  # type: ignore[arg-type]

    assert cleaned.mode == "L"
    assert cleaned.size == page.size
    assert report.mode == mode
    assert isinstance(report.skew_angle_deg, float)


def test_resolve_ocr_device_falls_back_to_cpu_when_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    device, reason = resolve_ocr_device("cuda")
    assert device == "cpu"
    assert reason == "cuda_unavailable_fallback_to_cpu"


def test_run_ocr_disabled_and_missing_dependency_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = _make_synthetic_page()

    with pytest.raises(InvoiceParseError) as disabled_exc:
        run_ocr([page], engine="none")
    assert disabled_exc.value.error_code == "ocr_disabled"

    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)
    with pytest.raises(InvoiceParseError) as missing_exc:
        run_ocr([page], engine="rapidocr")
    assert missing_exc.value.error_code == "ocr_dependency_missing"
    assert missing_exc.value.status_code == 400


def test_scanned_pdf_with_ocr_enabled_reports_missing_pypdfium2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_PDF_OCR", "true")
    monkeypatch.setitem(sys.modules, "pypdfium2", None)

    class EmptyPdfReader:
        def __init__(self, _stream: object) -> None:
            self.is_encrypted = False
            self.pages = [SimpleNamespace(extract_text=lambda: "")]

    monkeypatch.setattr("src.ingestion.parser.PdfReader", EmptyPdfReader)
    with pytest.raises(InvoiceParseError) as exc:
        parse_pdf_invoice(b"%PDF-1.4 scanned")
    assert exc.value.error_code == "ocr_dependency_missing"


def test_csv_and_xlsx_export_preserve_decimal_fidelity_and_sheets() -> None:
    processed_items = [
        {
            "product": {
                "brand": "BrandA",
                "product_name": "Item A",
                "variant_or_shade": None,
                "net_weight_value": Decimal("30"),
                "net_weight_unit": "ml",
                "pack_quantity": 1,
                "unit_cost": Decimal("0.10"),
                "mrp": Decimal("1.00"),
                "extraction_confidence": 0.95,
                "source_modality": "native_text",
                "ocr_confidence": None,
            },
            "resolution": {
                "decision": "MATCH",
                "confidence": 0.94,
                "best_match": {"sku_id": "SKU-A"},
                "review_reasons": [],
            },
            "pricing": {
                "sku_id": "SKU-A",
                "effective_unit_cost": Decimal("0.10"),
                "baseline_unit_cost": Decimal("0.10"),
                "effective_mrp": Decimal("1.00"),
                "catalog_unit_mrp": Decimal("1.00"),
                "gross_margin_ratio": Decimal("0.9000"),
                "gross_margin_pct": Decimal("90.00"),
                "cost_change_pct": Decimal("0.00"),
                "margin_drift_pct": Decimal("0.00"),
                "anomaly_flags": [],
            },
            "final_status": "APPROVED",
        },
        {
            "product": {
                "brand": "BrandB",
                "product_name": "Item B",
                "variant_or_shade": "Shade 1",
                "net_weight_value": Decimal("50"),
                "net_weight_unit": "g",
                "pack_quantity": 1,
                "unit_cost": Decimal("0.20"),
                "mrp": None,
                "extraction_confidence": 0.88,
                "source_modality": "scanned_pdf",
                "ocr_confidence": 0.84,
            },
            "resolution": {
                "decision": "MATCH",
                "confidence": 0.86,
                "best_match": {"sku_id": "SKU-B"},
                "review_reasons": [],
            },
            "pricing": {
                "sku_id": "SKU-B",
                "effective_unit_cost": Decimal("0.20"),
                "baseline_unit_cost": Decimal("0.15"),
                "effective_mrp": None,
                "catalog_unit_mrp": Decimal("1.50"),
                "gross_margin_ratio": None,
                "gross_margin_pct": None,
                "cost_change_pct": Decimal("33.33"),
                "margin_drift_pct": None,
                "anomaly_flags": ["cost_spike", "missing_mrp"],
            },
            "final_status": "ANOMALY_FLAGGED",
        },
    ]
    review_items = [
        {
            "filename": "item_c.json",
            "created_at": "2026-12-19T00:00:00+00:00",
            "product": {
                "brand": "BrandC",
                "product_name": "Handwritten Serum",
                "variant_or_shade": None,
                "source_modality": "handwritten",
                "ocr_confidence": 0.61,
                "unit_cost": Decimal("250.50"),
                "mrp": None,
            },
            "resolution": {
                "decision": "NEEDS_REVIEW",
                "confidence": 0.74,
                "best_match": {"sku_id": "SKU-C"},
                "review_reasons": ["handwritten_requires_review", "low_ocr_confidence"],
            },
        }
    ]

    line_rows = build_line_items_rows(processed_items)
    csv_bytes = export_to_csv_bytes(line_rows, columns=LINE_ITEMS_COLUMNS)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    parsed_csv = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    assert len(parsed_csv) == 2
    assert parsed_csv[0]["effective_unit_cost"] == "0.10"
    assert parsed_csv[1]["source_modality"] == "scanned_pdf"
    assert parsed_csv[1]["anomaly_flags"] == "cost_spike;missing_mrp"

    # Decimal sum must equal exactly 0.30 (no float 0.30000000000000004 drift).
    summary = {row["metric"]: row["value"] for row in build_analytics_summary_rows(processed_items, review_items)}
    assert summary["total_effective_unit_cost"] == Decimal("0.30")
    assert summary["total_baseline_unit_cost"] == Decimal("0.25")
    assert summary["missing_mrp_count"] == 1
    assert summary["cost_spike_count"] == 1
    assert summary["pending_review_queue_count"] == 1

    xlsx_bytes = export_to_xlsx_bytes(processed_items, review_items)
    wb = load_workbook(io.BytesIO(xlsx_bytes), data_only=True)
    assert wb.sheetnames == ["line_items", "analytics_summary", "brand_summary", "review_queue"]

    summary_ws = wb["analytics_summary"]
    summary_map = {
        summary_ws.cell(row=r, column=1).value: summary_ws.cell(row=r, column=2).value
        for r in range(2, summary_ws.max_row + 1)
    }
    assert Decimal(str(summary_map["total_effective_unit_cost"])) == Decimal("0.30")
    assert wb["review_queue"].max_row == 2
    assert wb["brand_summary"].max_row == 3
    assert wb["line_items"].max_row == 3


def test_queued_items_backfill_cost_mrp_missing_and_brand_summary() -> None:
    from src.export.analytics_export import (
        BRAND_SUMMARY_COLUMNS,
        NO_MRP_MARGIN_LABEL,
        REVIEW_QUEUE_COLUMNS,
        build_brand_summary_rows,
        build_review_queue_rows,
    )

    queued_items = [
        {
            "product": {
                "brand": "Lakme",
                "product_name": "Forever Matte Lipstick",
                "variant_or_shade": None,
                "net_weight_value": Decimal("4.5"),
                "net_weight_unit": "g",
                "pack_quantity": 1,
                "unit_cost": Decimal("256.29"),
                "mrp": None,
                "extraction_confidence": 0.88,
                "source_modality": "native_text",
                "ocr_confidence": None,
            },
            "resolution": {
                "decision": "NEW_SKU",
                "confidence": 0.3000,
                "best_match": {"sku_id": "SKU-LAK-95-MR21"},
                "review_reasons": ["no_credible_match", "missing_variant_or_shade"],
            },
            "pricing": None,
            "final_status": "REVIEW_QUEUED",
        },
        {
            "product": {
                "brand": "Lakme",
                "product_name": "Ultimate Glam Eye Liner",
                "variant_or_shade": "Blue B2",
                "net_weight_value": Decimal("9"),
                "net_weight_unit": "ml",
                "pack_quantity": 1,
                "unit_cost": Decimal("167.61"),
                "mrp": None,
                "extraction_confidence": 0.88,
                "source_modality": "native_text",
                "ocr_confidence": None,
            },
            "resolution": {
                "decision": "NEEDS_REVIEW",
                "confidence": 0.6000,
                "best_match": {"sku_id": "SKU-LAK-95-MP25"},
                "review_reasons": ["confidence_below_threshold"],
            },
            "pricing": None,
            "final_status": "REVIEW_QUEUED",
        },
    ]

    line_rows = build_line_items_rows(queued_items)
    assert line_rows[0]["effective_unit_cost"] == Decimal("256.29")
    assert line_rows[0]["cost_source"] == "extracted_fallback"
    assert line_rows[0]["mrp_missing"] is True
    assert line_rows[1]["effective_unit_cost"] == Decimal("167.61")
    assert line_rows[1]["mrp_missing"] is True

    summary = {r["metric"]: r["value"] for r in build_analytics_summary_rows(queued_items, [])}
    assert summary["missing_mrp_count"] == 2
    assert summary["total_queued_unit_cost"] == Decimal("423.90")
    assert summary["avg_queued_unit_cost"] == Decimal("211.95")
    assert summary["unmatched_catalog_gap_count"] == 1
    assert summary["avg_resolution_confidence"] == Decimal("0.4500")
    assert summary["avg_gross_margin_pct"] == NO_MRP_MARGIN_LABEL

    empty_summary = {r["metric"]: r["value"] for r in build_analytics_summary_rows([], [])}
    assert empty_summary["avg_queued_unit_cost"] == Decimal("0.00")

    brand_rows = build_brand_summary_rows(queued_items)
    assert len(brand_rows) == 1
    lakme = brand_rows[0]
    assert list(lakme.keys()) == BRAND_SUMMARY_COLUMNS
    assert lakme["brand"] == "Lakme"
    assert lakme["line_count"] == 2
    assert lakme["total_unit_cost"] == Decimal("423.90")
    assert lakme["avg_unit_cost"] == Decimal("211.95")
    assert lakme["avg_confidence"] == Decimal("0.4500")
    assert lakme["missing_variant_count"] == 1
    assert lakme["queued_count"] == 2
    assert lakme["top_review_reason"] == "confidence_below_threshold"

    review_entries = [
        {
            "filename": "a.json",
            "item_key": "k1",
            "occurrence_count": 2,
            "created_at": "2026-12-19T00:00:00+00:00",
            "updated_at": "2026-12-19T01:00:00+00:00",
            "product": queued_items[0]["product"],
            "resolution": queued_items[0]["resolution"],
        },
        {
            "filename": "b.json",
            "item_key": "k2",
            "occurrence_count": 1,
            "created_at": "2026-12-19T00:00:00+00:00",
            "updated_at": "2026-12-19T00:00:00+00:00",
            "product": {**queued_items[1]["product"], "source_modality": "handwritten"},
            "resolution": {
                **queued_items[1]["resolution"],
                "review_reasons": ["handwritten_requires_review"],
            },
        },
    ]
    q_rows = build_review_queue_rows(review_entries)
    assert list(q_rows[0].keys()) == REVIEW_QUEUE_COLUMNS
    assert q_rows[0]["occurrence_count"] == 2
    assert q_rows[0]["updated_at"] == "2026-12-19T01:00:00+00:00"
    assert q_rows[0]["catalog_status"] == "CATALOG_GAP"
    assert q_rows[1]["catalog_status"] == "PARSE_ERROR"


def test_export_endpoints_return_valid_csv_and_xlsx(tmp_path: Path) -> None:
    cat_copy = tmp_path / "master_catalog.csv"
    shutil.copy2(DEFAULT_CATALOG_PATH, cat_copy)
    matcher = HybridSKUMatcher(
        catalog_path=cat_copy,
        use_ephemeral_chroma=True,
        embedding_function=DeterministicCharNgramEmbedding(),
    )
    app = create_app(
        matcher=matcher,
        catalog_path=cat_copy,
        chroma_dir=tmp_path / "chroma_db",
        review_queue_dir=tmp_path / "review_queue",
    )
    client = TestClient(app)

    csv_upload = (
        "brand,product_name,variant_or_shade,net_weight_value,net_weight_unit,pack_quantity,unit_cost,mrp,extraction_confidence\n"
        "Maybelline,Fit Me Matte+Poreless Liquid Foundation,128 Warm Nude,30,ml,1,415.00,649.00,0.97\n"
        "Nykaa Cosmetics,So Matte Lipstick,,4.2,g,1,275.00,450.00,0.90\n"
    ).encode("utf-8")
    proc_resp = client.post(
        "/api/v1/invoices/process",
        files={"file": ("export_batch.csv", csv_upload, "text/csv")},
    )
    assert proc_resp.status_code == 200
    payload = proc_resp.json()

    csv_resp = client.get("/api/v1/exports/csv", params={"scope": "line_items"})
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "line_items.csv" in csv_resp.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(csv_resp.content.decode("utf-8-sig"))))
    assert len(rows) == 2

    xlsx_get = client.get("/api/v1/exports/xlsx")
    assert xlsx_get.status_code == 200
    assert "spreadsheetml.sheet" in xlsx_get.headers["content-type"]
    wb_get = load_workbook(io.BytesIO(xlsx_get.content))
    assert wb_get.sheetnames == [
        "line_items",
        "analytics_summary",
        "brand_summary",
        "review_queue",
        "document_profile",
        "numeric_summary",
    ]

    brand_csv = client.get("/api/v1/exports/csv", params={"scope": "brand_summary"})
    assert brand_csv.status_code == 200
    assert brand_csv.content.startswith(b"\xef\xbb\xbf")
    assert "brand_summary.csv" in brand_csv.headers["content-disposition"]
    brand_rows = list(csv.DictReader(io.StringIO(brand_csv.content.decode("utf-8-sig"))))
    assert len(brand_rows) == 2

    xlsx_post = client.post("/api/v1/exports/xlsx", json=payload)
    assert xlsx_post.status_code == 200
    wb_post = load_workbook(io.BytesIO(xlsx_post.content))
    assert wb_post.sheetnames == [
        "line_items",
        "analytics_summary",
        "brand_summary",
        "review_queue",
        "document_profile",
        "numeric_summary",
    ]


def test_review_queue_export_deduplicates_duplicate_entries() -> None:
    from src.export.analytics_export import REVIEW_QUEUE_COLUMNS, build_review_queue_rows

    dup_entry = {
        "filename": "dup_1.json",
        "item_key": "abc123",
        "created_at": "2026-12-19T00:00:00+00:00",
        "product": {
            "brand": "Lakme",
            "product_name": "Forever Matte Lipstick",
            "unit_cost": Decimal("256.29"),
            "mrp": None,
            "source_modality": "native_text",
        },
        "resolution": {
            "decision": "NEW_SKU",
            "confidence": 0.25,
            "best_match": {"sku_id": "SKU-LAK-95-MR21"},
            "review_reasons": ["no_credible_match"],
        },
    }
    rows = build_review_queue_rows([dup_entry, {**dup_entry, "filename": "dup_2.json"}])
    assert len(rows) == 1
    csv_bytes = export_to_csv_bytes(rows, columns=REVIEW_QUEUE_COLUMNS)
    parsed = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    assert len(parsed) == 1
    assert parsed[0]["unit_cost"] == "256.29"


@pytest.mark.ocr
def test_real_ocr_smoke_opt_in() -> None:
    """Opt-in real OCR/GPU smoke test skipped in default offline CI (-m 'not ocr')."""
    page = _make_synthetic_page()
    result = run_ocr([page])
    assert result.device_used in {"cpu", "cuda"}
