"""Regression tests for supply-chain / operational CSV telemetry mode (ANALYTICS_ONLY)."""

from __future__ import annotations

import csv
import io
import json
import shutil
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient
from openpyxl import load_workbook

from src.api.main import create_app
from src.export.analytics_export import (
    LINE_ITEMS_COLUMNS,
    REVIEW_QUEUE_COLUMNS,
    build_analytics_summary_rows,
    build_line_items_rows,
    build_review_queue_rows,
)
from src.resolution.matcher import DEFAULT_CATALOG_PATH, HybridSKUMatcher
from tests.test_resolution import DeterministicCharNgramEmbedding

JUNK_SKU = "SKU-MAYB-16-6902-FF34AD"
JUNK_ROW_CSV = (
    f"{JUNK_SKU},Maybelline New York,16,6902395722458,Promoted from Review,1,pcs,1,329.00,214.00,INR\n"
)

SUPPLY_CHAIN_CSV = """Product type,SKU,Price,Availability,Number of products sold,Revenue generated,Stock levels,Lead times,Order quantities,Shipping times,Shipping costs,Supplier name,Lead time,Production volumes,Manufacturing lead time,Manufacturing costs,Defect rates,Costs
haircare,SKU0,50.00,40,100,5000.00,20,7,50,3,10.00,Supplier 1,10,200,5,15.00,1.50,100.00
haircare,SKU1,40.00,60,50,2000.00,30,9,40,4,12.00,Supplier 2,12,150,6,18.00,2.50,150.00
skincare,SKU2,60.00,30,80,4800.00,15,5,30,2,8.00,Supplier 1,8,120,4,20.00,3.00,200.00
skincare,SKU3,80.00,25,20,1600.00,10,14,20,5,15.00,Supplier 3,15,100,9,25.00,1.00,120.00
cosmetics,SKU4,25.00,80,200,5000.00,50,6,80,3,9.00,Supplier 2,9,300,3,10.00,2.00,80.00
cosmetics,SKU5,30.00,50,100,3000.00,40,11,60,6,11.00,Supplier 3,11,250,7,12.00,4.00,90.00
"""


def _make_app_with_junk_sku(tmp_path: Path) -> tuple[TestClient, Path]:
    cat_copy = tmp_path / "master_catalog.csv"
    shutil.copy2(DEFAULT_CATALOG_PATH, cat_copy)
    existing = cat_copy.read_text(encoding="utf-8")
    if JUNK_SKU not in existing:
        with cat_copy.open("a", encoding="utf-8", newline="") as handle:
            if not existing.endswith("\n"):
                handle.write("\n")
            handle.write(JUNK_ROW_CSV)
    queue_dir = tmp_path / "review_queue"
    queue_dir.mkdir(parents=True, exist_ok=True)
    matcher = HybridSKUMatcher(
        catalog_path=cat_copy,
        chroma_dir=tmp_path / "chroma_db",
        embedding_function=DeterministicCharNgramEmbedding(),
    )
    app = create_app(
        matcher=matcher,
        catalog_path=cat_copy,
        chroma_dir=tmp_path / "chroma_db",
        review_queue_dir=queue_dir,
    )
    return TestClient(app), queue_dir


def test_supply_chain_csv_routes_analytics_only_no_junk_sku_or_queue_spam(tmp_path: Path) -> None:
    client, queue_dir = _make_app_with_junk_sku(tmp_path)

    # Pre-seed a pending review item from a prior batch (must stay separate from batch pending_count).
    prior_payload = {
        "item_id": "prior00000000001",
        "item_key": "prior00000000001",
        "status": "pending",
        "batch_id": "batch_prior_001",
        "occurrence_count": 1,
        "created_at": "2026-12-01T00:00:00+00:00",
        "updated_at": "2026-12-01T00:00:00+00:00",
        "product": {
            "brand": "OldVendor",
            "product_name": "Old Generic Bill Item",
            "variant_or_shade": None,
            "net_weight_value": "1",
            "net_weight_unit": "pcs",
            "pack_quantity": 1,
            "unit_cost": "100.00",
            "mrp": None,
            "source_modality": "generic_bill",
        },
        "resolution": {
            "decision": "NEW_SKU",
            "confidence": 0.25,
            "best_match": {"sku_id": JUNK_SKU},
            "candidates": [],
            "review_reasons": ["no_credible_match"],
        },
    }
    (queue_dir / "review_prior00000000001_old.json").write_text(
        json.dumps(prior_payload), encoding="utf-8"
    )

    resp = client.post(
        "/api/v1/invoices/process",
        files={"file": ("supply_chain_data.csv", SUPPLY_CHAIN_CSV.encode("utf-8"), "text/csv")},
    )
    assert resp.status_code == 200
    body = resp.json()

    # 1. Mode detection, static snapshot flag, zero queue spam, no junk SKU leakage.
    assert body["analysis_mode"] == "supply_chain_telemetry"
    assert body["catalog_applicability"] == "CATALOG_NOT_APPLICABLE"
    assert body["has_time_axis"] is False
    assert body["total_items"] == 6
    assert body["matched_count"] == 0
    assert body["review_queued_count"] == 0
    assert body["review_queue_entries"] == []
    assert all(item["final_status"] == "ANALYTICS_ONLY" for item in body["items"])
    assert all(item["resolution"]["decision"] == "NOT_APPLICABLE" for item in body["items"])
    assert all(item["resolution"]["best_match"] is None for item in body["items"])
    assert JUNK_SKU not in json.dumps(body)

    # Prior batch JSON untouched, zero new queue JSONs created.
    assert len(list(queue_dir.glob("*.json"))) == 1

    # Reconciliation must NOT fabricate a fake RECONCILED status.
    analytics = body["analytics"]
    assert analytics["profile"]["analysis_mode"] == "supply_chain_telemetry"
    assert analytics["profile"]["has_time_axis"] is False
    assert "non_time_series" in analytics["quality_flags"]
    assert analytics["reconciliation"]["status"] == "INSUFFICIENT_DATA"
    assert analytics["reconciliation"]["reported_grand_total"] is None

    # 2. numeric_summary semantic units and suppressed sum on percentages.
    stats_by_col = {s["column"]: s for s in analytics["numeric_stats"]}
    for days_col in ("Lead times", "Lead time", "Shipping times", "Manufacturing lead time"):
        assert stats_by_col[days_col]["unit"] == "days"
    for unit_col in (
        "Availability",
        "Stock levels",
        "Order quantities",
        "Production volumes",
        "Number of products sold",
    ):
        assert stats_by_col[unit_col]["unit"] == "units"
    for money_col in ("Price", "Revenue generated", "Manufacturing costs", "Shipping costs", "Costs"):
        assert stats_by_col[money_col]["unit"] == "currency"
    defect = stats_by_col["Defect rates"]
    assert defect["unit"] == "pct"
    assert defect["sum"] is None
    assert Decimal(str(defect["min"])) == Decimal("1.00")
    assert Decimal(str(defect["max"])) == Decimal("4.00")
    assert Decimal(str(defect["median"])) == Decimal("2.25")
    assert Decimal(str(defect["mean"])) == Decimal("2.33")

    # 3. category_summary & supplier_summary exact Decimal rollups.
    cat_by_key = {r["group_key"]: r for r in analytics["category_summary"]}
    assert set(cat_by_key.keys()) == {"haircare", "skincare", "cosmetics"}
    assert cat_by_key["cosmetics"]["sku_count"] == 2
    assert Decimal(str(cat_by_key["cosmetics"]["revenue_sum"])) == Decimal("8000.00")
    assert Decimal(str(cat_by_key["cosmetics"]["costs_sum"])) == Decimal("170.00")
    assert Decimal(str(cat_by_key["cosmetics"]["units_sold_sum"])) == Decimal("300.00")
    assert Decimal(str(cat_by_key["cosmetics"]["stock_sum"])) == Decimal("90.00")
    assert Decimal(str(cat_by_key["cosmetics"]["avg_defect_rate"])) == Decimal("3.0000")

    sup_by_key = {r["group_key"]: r for r in analytics["supplier_summary"]}
    assert set(sup_by_key.keys()) == {"Supplier 1", "Supplier 2", "Supplier 3"}
    assert Decimal(str(sup_by_key["Supplier 1"]["revenue_sum"])) == Decimal("9800.00")
    assert Decimal(str(sup_by_key["Supplier 1"]["costs_sum"])) == Decimal("300.00")
    assert Decimal(str(sup_by_key["Supplier 1"]["avg_defect_rate"])) == Decimal("2.2500")

    # 4. Excel sheets & scoped CSV exports.
    xlsx_resp = client.get("/api/v1/exports/xlsx")
    assert xlsx_resp.status_code == 200
    wb = load_workbook(io.BytesIO(xlsx_resp.content))
    assert wb.sheetnames == [
        "line_items",
        "analytics_summary",
        "supplier_summary",
        "category_summary",
        "review_queue",
        "document_profile",
        "numeric_summary",
    ]

    # Batch pending_count (0) vs cumulative_pending_count (1) vs backward-compatible alias (1).
    summary_map = {r[0]: r[1] for r in list(wb["analytics_summary"].iter_rows(values_only=True))[1:]}
    assert summary_map["pending_count"] == 0
    assert summary_map["cumulative_pending_count"] == 1
    assert summary_map["pending_review_queue_count"] == 1
    assert summary_map["unmatched_catalog_gap_count"] == 0

    # document_profile exposes analysis_mode & has_time_axis.
    profile_map = {r[0]: r[1] for r in list(wb["document_profile"].iter_rows(values_only=True))[1:]}
    assert profile_map["analysis_mode"] == "supply_chain_telemetry"
    assert profile_map["has_time_axis"] is False

    # line_items & review_queue never leak junk SKU for NEW_SKU / NOT_APPLICABLE.
    line_rows = list(wb["line_items"].iter_rows(values_only=True))
    sku_col = line_rows[0].index("sku_id")
    cand_col = line_rows[0].index("best_candidate_sku")
    for row in line_rows[1:]:
        assert row[sku_col] in (None, "")
        assert row[cand_col] in (None, "")

    rq_rows = list(wb["review_queue"].iter_rows(values_only=True))
    rq_cand_col = rq_rows[0].index("best_candidate_sku")
    for row in rq_rows[1:]:
        assert row[rq_cand_col] in (None, "")

    cat_csv = client.get("/api/v1/exports/csv", params={"scope": "category_summary"})
    sup_csv = client.get("/api/v1/exports/csv", params={"scope": "supplier_summary"})
    assert cat_csv.status_code == 200
    assert sup_csv.status_code == 200
    parsed_cat = list(csv.DictReader(io.StringIO(cat_csv.content.decode("utf-8-sig"))))
    assert len(parsed_cat) == 3
    parsed_sup = list(csv.DictReader(io.StringIO(sup_csv.content.decode("utf-8-sig"))))
    assert len(parsed_sup) == 3


def test_export_sku_id_and_best_candidate_rules_and_batch_pending_split() -> None:
    items = [
        {
            "product": {"brand": "Maybelline", "product_name": "Fit Me", "unit_cost": "415.00"},
            "resolution": {"decision": "MATCH", "confidence": 0.95, "best_match": {"sku_id": "SKU-REAL-1"}},
            "pricing": {"sku_id": "SKU-REAL-1", "effective_unit_cost": "415.00"},
            "final_status": "APPROVED",
        },
        {
            "product": {"brand": "Lakme", "product_name": "Lipstick", "unit_cost": "250.00"},
            "resolution": {"decision": "NEEDS_REVIEW", "confidence": 0.65, "best_match": {"sku_id": "SKU-CAND-2"}},
            "pricing": None,
            "final_status": "REVIEW_QUEUED",
        },
        {
            "product": {"brand": "Other", "product_name": "Unknown", "unit_cost": "100.00"},
            "resolution": {"decision": "NEW_SKU", "confidence": 0.28, "best_match": {"sku_id": JUNK_SKU}},
            "pricing": None,
            "final_status": "REVIEW_QUEUED",
        },
    ]
    rows = build_line_items_rows(items)
    assert list(rows[0].keys()) == LINE_ITEMS_COLUMNS
    assert rows[0]["sku_id"] == "SKU-REAL-1"
    assert rows[0]["best_candidate_sku"] is None
    assert rows[1]["sku_id"] is None
    assert rows[1]["best_candidate_sku"] == "SKU-CAND-2"
    assert rows[2]["sku_id"] is None
    assert rows[2]["best_candidate_sku"] is None

    queue_entries = [
        {
            "item_key": "k1",
            "status": "pending",
            "batch_id": "batch_A",
            "product": {"brand": "Lakme", "product_name": "Lipstick", "unit_cost": "250.00"},
            "resolution": {"decision": "NEEDS_REVIEW", "confidence": 0.65, "best_match": {"sku_id": "SKU-CAND-2"}},
        },
        {
            "item_key": "k2",
            "status": "pending",
            "batch_id": "batch_B",
            "product": {"brand": "Other", "product_name": "Unknown", "unit_cost": "100.00"},
            "resolution": {"decision": "NEW_SKU", "confidence": 0.28, "best_match": {"sku_id": JUNK_SKU}},
        },
    ]
    rq_rows = build_review_queue_rows(queue_entries)
    assert list(rq_rows[0].keys()) == REVIEW_QUEUE_COLUMNS
    assert rq_rows[0]["best_candidate_sku"] == "SKU-CAND-2"
    assert rq_rows[1]["best_candidate_sku"] is None

    summary = {
        r["metric"]: r["value"]
        for r in build_analytics_summary_rows(items, queue_entries, batch_id="batch_B")
    }
    assert summary["pending_count"] == 1
    assert summary["cumulative_pending_count"] == 2
    assert summary["pending_review_queue_count"] == 2


def test_invoice_csv_control_stays_invoice_reconciliation(tmp_path: Path) -> None:
    client, _ = _make_app_with_junk_sku(tmp_path)
    csv_bytes = (
        "brand,product_name,variant_or_shade,net_weight_value,net_weight_unit,pack_quantity,unit_cost,mrp,extraction_confidence\n"
        "Maybelline,Fit Me Matte+Poreless Liquid Foundation,128 Warm Nude,30,ml,1,415.00,649.00,0.97\n"
    ).encode("utf-8")
    resp = client.post(
        "/api/v1/invoices/process",
        files={"file": ("invoice_control.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["analysis_mode"] == "invoice_reconciliation"
    assert body["catalog_applicability"] == "CATALOG_APPLICABLE"
    assert body["matched_count"] == 1
