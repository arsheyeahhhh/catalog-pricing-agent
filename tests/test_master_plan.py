"""Integration and unit tests for the Master Implementation Plan (Pillars 1-4)."""

from __future__ import annotations

import io
import shutil
import types
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook

from src.analytics.engine import compute_decimal_stats
from src.api.main import create_app
from src.core.compute_telemetry import probe_compute_telemetry
from src.ingestion.spreadsheet import parse_spreadsheet_document
from src.resolution.matcher import DEFAULT_CATALOG_PATH, HybridSKUMatcher
from tests.test_resolution import DeterministicCharNgramEmbedding


def _build_nykaa_style_workbook() -> bytes:
    """Create a realistic sorted retail workbook with serial, ND/CWH IDs, and a summary sheet."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Itemwise Details"
    ws.append(
        [
            "S.No",
            "Order ID",
            "Warehouse Code",
            "Brand",
            "Product Description",
            "Qty",
            "Unit Cost",
            "MRP",
            "Retail Margin %",
        ]
    )
    rows = [
        (1, "ND2028087102", "CWH011415360", "Lakme", "9to5 Primer Matte Lipstick Rosy Sunday 3.6g", 2, 240.00, 499.00, 0.28),
        (2, "ND2028087103", "CWH011415360", "Maybelline", "Superstay Matte Ink Liquid Lipstick Pioneer 5ml", 1, 350.00, 699.00, 0.31),
        (3, "ND2028087104", "CWH011415360", "Mamaearth", "Vitamin C Daily Glow Face Serum 30ml", 3, 210.00, 399.00, 0.25),
    ]
    for r in rows:
        ws.append(list(r))

    summary = wb.create_sheet("Summary & Analytics")
    summary.append(["Metric", "Total Net Cost", "Total MRP Value", "Avg Margin %"])
    summary.append(["Totals", 1460.00, 2894.00, 28.0])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _make_isolated_app(tmp_path: Path):
    cat_copy = tmp_path / "master_catalog.csv"
    shutil.copy2(DEFAULT_CATALOG_PATH, cat_copy)
    chroma_dir = tmp_path / "chroma_db"
    queue_dir = tmp_path / "review_queue"
    matcher = HybridSKUMatcher(
        catalog_path=cat_copy,
        chroma_dir=chroma_dir,
        embedding_function=DeterministicCharNgramEmbedding(),
    )
    app = create_app(
        matcher=matcher,
        catalog_path=cat_copy,
        chroma_dir=chroma_dir,
        review_queue_dir=queue_dir,
    )
    return app, cat_copy, chroma_dir, queue_dir


def test_semantic_column_scoring_blocks_serial_and_opaque_codes() -> None:
    content = _build_nykaa_style_workbook()
    doc = parse_spreadsheet_document("Nykaa_Order_Test.xlsx", content)

    assert len(doc.products) == 3
    names = [p.product_name for p in doc.products]
    for name in names:
        assert not name.isdigit()
        assert not name.startswith("ND202808")
        assert name != "CWH011415360"
    assert any("Lipstick" in n for n in names)
    assert any("Serum" in n for n in names)

    first = doc.products[0]
    assert first.raw_product_name is not None
    assert first.display_name is not None
    assert first.source_identifiers.get("source_order_id") == "ND2028087102"
    assert first.source_identifiers.get("source_row_index") == "1"

    # Rollup sheet must be strictly isolated from item-level numeric columns.
    assert "summary_total_net_cost" in {k.lower() for k in doc.summary_numeric_columns} or any(
        "total net cost" in k.lower() for k in doc.summary_numeric_columns
    )
    assert not any("total net cost" in k.lower() for k in doc.numeric_columns)


def test_numeric_unit_inference_distinguishes_ratio_and_pct() -> None:
    ratio_stat = compute_decimal_stats("Retail Margin %", [Decimal("0.28"), Decimal("0.31")])
    pct_stat = compute_decimal_stats("Retail Margin %", [Decimal("28.0"), Decimal("31.5")])
    qty_stat = compute_decimal_stats("pack_quantity", [Decimal("1"), Decimal("3")])
    cost_stat = compute_decimal_stats("unit_cost", [Decimal("199.00"), Decimal("250.50")])

    assert ratio_stat.unit == "ratio"
    assert pct_stat.unit == "pct"
    assert qty_stat.unit == "count"
    assert cost_stat.unit == "currency"


def test_idempotent_reupload_increments_occurrence_without_duplicate_bloat(tmp_path: Path) -> None:
    app, *_ = _make_isolated_app(tmp_path)
    content = _build_nykaa_style_workbook()

    with TestClient(app) as client:
        r1 = client.post(
            "/api/v1/invoices/process",
            files={
                "file": (
                    "Nykaa_Order_Test.xlsx",
                    content,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["batch_id"].startswith("batch_")
        assert body1["catalog_applicability"] == "CATALOG_APPLICABLE"
        queued_after_first = body1["review_queued_count"]
        assert queued_after_first > 0

        r2 = client.post(
            "/api/v1/invoices/process",
            files={
                "file": (
                    "Nykaa_Order_Test.xlsx",
                    content,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert r2.status_code == 200

        q = client.get("/api/v1/review-queue", params={"status": "pending"})
        assert q.status_code == 200
        q_body = q.json()
        assert q_body["pending_count"] == queued_after_first
        assert all(item["occurrence_count"] == 2 for item in q_body["items"])


def test_hitl_approve_promote_reject_bulk_and_archive_resolved(tmp_path: Path) -> None:
    app, cat_copy, chroma_dir, _ = _make_isolated_app(tmp_path)
    content = _build_nykaa_style_workbook()

    with TestClient(app) as client:
        health_before = client.get("/api/v1/health").json()
        initial_catalog = health_before["catalog_count"]
        initial_vectors = health_before["index_count"]

        proc = client.post(
            "/api/v1/invoices/process",
            files={
                "file": (
                    "Nykaa_Order_Test.xlsx",
                    content,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert proc.status_code == 200

        queue_resp = client.get("/api/v1/review-queue", params={"status": "pending"}).json()
        items = queue_resp["items"]
        assert len(items) >= 2
        promote_id = items[0]["item_id"]
        reject_id = items[1]["item_id"]

        # Approve + edit + promote to master catalog
        app_resp = client.post(
            f"/api/v1/review-queue/{promote_id}/approve",
            json={
                "brand": "Mamaearth",
                "product_name": "Vitamin C Daily Glow Face Serum",
                "variant_or_shade": "30ml Bottle",
                "unit_cost": "205.50",
                "mrp": "399.00",
                "reviewer": "qa_analyst",
                "reviewer_note": "Verified against vendor bill",
                "promote_to_catalog": True,
            },
        )
        assert app_resp.status_code == 200
        approved = app_resp.json()
        assert approved["status"] == "approved"
        assert approved["promoted_sku_id"] is not None
        assert approved["product"]["unit_cost"] == "205.50"

        # Blank rejection reason must fail explicitly
        bad_rej = client.post(
            f"/api/v1/review-queue/{reject_id}/reject",
            json={"reason": "   ", "reviewer": "qa_analyst"},
        )
        assert bad_rej.status_code == 422

        # Valid rejection excludes item from pending count
        good_rej = client.post(
            f"/api/v1/review-queue/{reject_id}/reject",
            json={"reason": "Duplicate promotional line", "reviewer": "qa_analyst"},
        )
        assert good_rej.status_code == 200
        assert good_rej.json()["status"] == "rejected"

        health_after = client.get("/api/v1/health").json()
        assert health_after["catalog_count"] == initial_catalog + 1
        assert health_after["index_count"] == initial_vectors + 1
        assert health_after["queue_counts"]["approved"] == 1
        assert health_after["queue_counts"]["cataloged"] == 1
        assert health_after["queue_counts"]["rejected"] == 1
        assert health_after["review_queue_count"] == len(items) - 2

        # Persistence across brand-new matcher instance
        reloaded = HybridSKUMatcher(
            catalog_path=cat_copy,
            chroma_dir=chroma_dir,
            embedding_function=DeterministicCharNgramEmbedding(),
        )
        assert len(reloaded.catalog) == initial_catalog + 1
        assert int(reloaded._collection.count()) == initial_vectors + 1

        # Audit log JSON + CSV
        audit_json = client.get("/api/v1/audit-log", params={"format": "json"})
        assert audit_json.status_code == 200
        assert audit_json.json()["count"] == 2
        audit_csv = client.get("/api/v1/audit-log", params={"format": "csv"})
        assert audit_csv.status_code == 200
        assert "approve_and_promote" in audit_csv.content.decode("utf-8-sig")

        # Excel export contains 7 sheets (with sheet_rollups) and promoted SKU metadata
        xlsx_resp = client.get("/api/v1/exports/xlsx")
        assert xlsx_resp.status_code == 200
        wb = load_workbook(io.BytesIO(xlsx_resp.content))
        assert wb.sheetnames == [
            "line_items",
            "analytics_summary",
            "brand_summary",
            "review_queue",
            "document_profile",
            "numeric_summary",
            "sheet_rollups",
        ]

        # archive-resolved requires explicit confirm=true
        no_confirm = client.post("/api/v1/review-queue/archive-resolved")
        assert no_confirm.status_code == 400
        with_confirm = client.post("/api/v1/review-queue/archive-resolved", params={"confirm": "true"})
        assert with_confirm.status_code == 200
        assert with_confirm.json()["affected_count"] == 2


def test_compute_telemetry_honest_cuda_enabled_and_disabled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ENABLE_PDF_OCR", "false")
    monkeypatch.setenv("OCR_DEVICE", "cuda")
    monkeypatch.setenv("EMBEDDING_DEVICE", "cuda")
    monkeypatch.setattr(
        "src.core.compute_telemetry._probe_cuda",
        lambda: (False, None, None, "cuda_unavailable"),
    )
    monkeypatch.setattr(
        "src.core.compute_telemetry._probe_onnx_providers",
        lambda: ["CPUExecutionProvider"],
    )

    cpu_report = probe_compute_telemetry()
    assert cpu_report.gpu_available is False
    assert cpu_report.fallback_reason == "cuda_unavailable"
    emb_stage = next(s for s in cpu_report.stages if s.stage == "embeddings")
    assert emb_stage.device == "cpu"
    assert emb_stage.fallback_reason == "cuda_unavailable"

    # Simulated CUDA-enabled runtime
    monkeypatch.setenv("ENABLE_PDF_OCR", "true")
    monkeypatch.setattr(
        "src.core.compute_telemetry._probe_cuda",
        lambda: (True, "NVIDIA GeForce GTX 1650", "12.1", None),
    )
    monkeypatch.setattr(
        "src.core.compute_telemetry._probe_onnx_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    gpu_report = probe_compute_telemetry()
    assert gpu_report.gpu_available is True
    assert gpu_report.device_name == "NVIDIA GeForce GTX 1650"
    assert gpu_report.cuda_version == "12.1"
    assert next(s for s in gpu_report.stages if s.stage == "ocr").device == "cuda"
    assert next(s for s in gpu_report.stages if s.stage == "embeddings").device == "cuda"
    assert next(s for s in gpu_report.stages if s.stage == "analytics_decimal").device == "cpu"

    app, *_ = _make_isolated_app(tmp_path)
    with TestClient(app) as client:
        h = client.get("/api/v1/health").json()
        assert h["compute_telemetry"]["device_name"] == "NVIDIA GeForce GTX 1650"
        assert "analytics_decimal" in h["compute_telemetry"]["active_providers"]


def test_numeric_summary_excludes_footers_identifiers_and_ratio_sums(tmp_path: Path) -> None:
    """Regression: footer TOTAL rows, ID columns, and ratio/pct sums must not pollute numeric_summary."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Itemwise Details"
    ws.append(
        [
            "S.No",
            "Item #",
            "SKU Code",
            "HSN",
            "Order ID",
            "Barcode",
            "Warehouse Code",
            "Brand",
            "Product Description",
            "Qty",
            "Unit Cost",
            "Gross Amount",
            "Retail Margin %",
            "Discount %",
        ]
    )
    ws.append([1, 101, 90001, 330499, "ND2028087102", 8901030701122, "CWH011415360", "Lakme", "9to5 Primer Matte Lipstick Rosy Sunday 3.6g", 2, 240.00, 480.00, 0.28, 25.0])
    ws.append([2, 102, 90002, 330410, "ND2028087103", 8901526101234, "CWH011415360", "Maybelline", "Superstay Matte Ink Liquid Lipstick Pioneer 5ml", 1, 350.00, 350.00, 0.31, 31.0])
    ws.append([3, 103, 90003, 330499, "ND2028087104", 8906087774321, "CWH011415360", "Mamaearth", "Vitamin C Daily Glow Face Serum 30ml", 3, 210.00, 630.00, 0.25, 28.0])
    # Footer / TOTAL row equal to exact line-item sum (must NOT double Gross Amount!)
    ws.append([None, None, None, None, None, None, None, "", "GRAND TOTAL", 6, 800.00, 1460.00, 0.28, 28.0])
    ws.append([None, None, None, None, None, None, None, "", "SUBTOTAL", 6, 800.00, 1460.00, 0.28, 28.0])

    buf = io.BytesIO()
    wb.save(buf)
    content = buf.getvalue()

    app, *_ = _make_isolated_app(tmp_path)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/invoices/process",
            files={
                "file": (
                    "Nykaa_Footer_Regression.xlsx",
                    content,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_items"] == 3

        stats_by_col = {s["column"].rsplit(".", 1)[-1]: s for s in body["analytics"]["numeric_stats"]}

        # 1. Footer/TOTAL/SUBTOTAL rows excluded: Gross Amount sum is 1x (1460.00), NOT 2x/3x.
        gross = stats_by_col["Gross Amount"]
        assert gross["count"] == 3
        assert Decimal(str(gross["sum"])) == Decimal("1460.00")

        # 2. Identifier columns excluded completely.
        for excluded in ("S.No", "Item #", "SKU Code", "HSN", "Order ID", "Barcode", "Warehouse Code"):
            assert excluded not in stats_by_col

        # 3. Ratio and percent columns report min/median/mean/max only (sum is None).
        margin = stats_by_col["Retail Margin %"]
        assert margin["unit"] == "ratio"
        assert margin["sum"] is None
        assert Decimal(str(margin["min"])) == Decimal("0.2500")
        assert Decimal(str(margin["median"])) == Decimal("0.2800")
        assert Decimal(str(margin["mean"])) == Decimal("0.2800")
        assert Decimal(str(margin["max"])) == Decimal("0.3100")

        disc = stats_by_col["Discount %"]
        assert disc["unit"] == "pct"
        assert disc["sum"] is None
        assert Decimal(str(disc["min"])) == Decimal("25.00")
        assert Decimal(str(disc["median"])) == Decimal("28.00")
        assert Decimal(str(disc["mean"])) == Decimal("28.00")
        assert Decimal(str(disc["max"])) == Decimal("31.00")

        # 4. Exported .xlsx numeric_summary sheet preserves blank sum for ratio/pct and excludes IDs.
        xlsx_resp = client.get("/api/v1/exports/xlsx")
        assert xlsx_resp.status_code == 200
        out_wb = load_workbook(io.BytesIO(xlsx_resp.content))
        ns = out_wb["numeric_summary"]
        rows = list(ns.iter_rows(values_only=True))
        headers = list(rows[0])
        col_idx = headers.index("column")
        sum_idx = headers.index("sum")
        sheet_stats = {str(r[col_idx]).rsplit(".", 1)[-1]: r[sum_idx] for r in rows[1:] if r[col_idx]}

        assert sheet_stats["Gross Amount"] == 1460
        assert sheet_stats["Retail Margin %"] is None
        assert sheet_stats["Discount %"] is None
        for excluded in ("S.No", "Item #", "SKU Code", "HSN", "Order ID", "Barcode", "Warehouse Code"):
            assert excluded not in sheet_stats

