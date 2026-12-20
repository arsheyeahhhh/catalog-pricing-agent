"""Offline tests for universal ingestion (.xlsx, CSV synonyms, SaaS/POS PDFs, PARTIAL_PARSE) and analytics."""

from __future__ import annotations

import csv
import io
import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook

from src.analytics.engine import compute_decimal_stats
from src.api.main import create_app
from src.resolution.matcher import DEFAULT_CATALOG_PATH, HybridSKUMatcher
from tests.test_resolution import DeterministicCharNgramEmbedding


@pytest.fixture()
def api_client(tmp_path: Path) -> TestClient:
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
        auto_hydrate=False,
    )
    return TestClient(app)


def _make_multisheet_xlsx_bytes() -> bytes:
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Cloud Spend"
    ws1.append(["Quarterly IT Expense Report"])
    ws1.append(["Generated automatically"])
    ws1.append(["Vendor", "Service", "Category", "Billing Date", "Units", "Rate", "Tax", "Amount"])
    ws1.append(["AWS", "EC2 Compute", "Infra", date(2026, 11, 1), 2, "$50.00", "$18.00", "$100.00"])
    ws1.append(["Cloudflare", "Pro Plan", "Security", "2026-11-15", 1, "$20.00", "$3.60", "$20.00"])

    ws2 = wb.create_sheet(title="SaaS")
    ws2.append(["Merchant", "Plan", "Department", "Date", "Qty", "Price", "Discount", "Total"])
    ws2.append(["Figma", "Org Seat", "Design", "18/11/2026", 1, "$45.00", "$5.00", "$45.00"])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_multisheet_xlsx_upload_and_6_sheet_export(api_client: TestClient) -> None:
    xlsx_data = _make_multisheet_xlsx_bytes()
    resp = api_client.post(
        "/api/v1/invoices/process",
        files={
            "file": (
                "q4_expenses.xlsx",
                xlsx_data,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["document_type"] == "spreadsheet"
    assert body["catalog_applicability"] == "CATALOG_NOT_APPLICABLE"
    assert body["currency"] == "USD"
    assert body["total_items"] == 3
    assert body["parse_status"] == "OK"

    analytics = body["analytics"]
    assert analytics["profile"]["sheet_names"] == ["Cloud Spend", "SaaS"]
    assert analytics["profile"]["date_min"] == "2026-11-01"
    assert analytics["profile"]["date_max"] == "2026-11-18"
    assert len(analytics["spend_by_vendor"]) == 3
    assert len(analytics["numeric_stats"]) > 0

    reconcil = analytics["reconciliation"]
    assert Decimal(str(reconcil["computed_line_sum"])) == Decimal("165.00")
    assert Decimal(str(reconcil["reported_tax"])) == Decimal("21.60")
    assert Decimal(str(reconcil["reported_discount"])) == Decimal("5.00")
    assert reconcil["status"] == "RECONCILED"

    # Verify 6-sheet Excel export and new CSV scopes.
    xlsx_export = api_client.get("/api/v1/exports/xlsx")
    assert xlsx_export.status_code == 200
    wb = load_workbook(io.BytesIO(xlsx_export.content), data_only=True)
    assert wb.sheetnames == [
        "line_items",
        "analytics_summary",
        "brand_summary",
        "review_queue",
        "document_profile",
        "numeric_summary",
    ]
    queue_ws = wb["review_queue"]
    headers = [queue_ws.cell(row=1, column=c).value for c in range(1, queue_ws.max_column + 1)]
    status_idx = headers.index("catalog_status") + 1
    assert queue_ws.cell(row=2, column=status_idx).value == "CATALOG_NOT_APPLICABLE"

    for scope in ("document_profile", "numeric_summary", "entity_summary"):
        csv_resp = api_client.get("/api/v1/exports/csv", params={"scope": scope})
        assert csv_resp.status_code == 200
        assert csv_resp.content.startswith(b"\xef\xbb\xbf")
        rows = list(csv.DictReader(io.StringIO(csv_resp.content.decode("utf-8-sig"))))
        assert len(rows) >= 1


def test_generic_saas_pdf_bill_reconciles_decimals(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saas_pdf_text = """
Acme Cloud Services Inc
Invoice #ACS-2026-009
Date: 2026-12-01
EC2 Compute Cluster   $100.00
Managed Postgres DB   $50.00
Subtotal: $150.00
Discount: $10.00
Tax: $14.00
Grand Total: $154.00
"""

    class SaasPdfReader:
        def __init__(self, _stream: object) -> None:
            self.is_encrypted = False
            self.pages = [SimpleNamespace(extract_text=lambda: saas_pdf_text)]

    monkeypatch.setattr("src.ingestion.parser.PdfReader", SaasPdfReader)
    resp = api_client.post(
        "/api/v1/invoices/process",
        files={"file": ("acme_cloud.pdf", b"%PDF-1.4 saas", "application/pdf")},
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["document_type"] == "general_bill"
    assert body["catalog_applicability"] == "CATALOG_NOT_APPLICABLE"
    assert body["currency"] == "USD"
    assert body["total_items"] == 2
    reconcil = body["analytics"]["reconciliation"]
    assert Decimal(str(reconcil["computed_line_sum"])) == Decimal("150.00")
    assert Decimal(str(reconcil["expected_grand_total"])) == Decimal("154.00")
    assert Decimal(str(reconcil["reconciliation_diff"])) == Decimal("0.00")
    assert reconcil["status"] == "RECONCILED"


def test_utility_csv_synonym_headers_and_discrepancy_detection(api_client: TestClient) -> None:
    csv_bytes = (
        "Vendor,Service,Category,Billing Date,Units,Rate,GST,Amount\n"
        "Airtel,Fiber 300Mbps,Internet,2026-12-05,1,INR 999.00,179.82,INR 999.00\n"
        "Tata Power,Electricity Bill,Utilities,2026-12-07,1,INR 2450.00,0.00,INR 2450.00\n"
    ).encode("utf-8")
    resp = api_client.post(
        "/api/v1/invoices/process",
        files={"file": ("utilities.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["document_type"] == "general_bill"
    assert body["currency"] == "INR"
    assert body["total_items"] == 2
    categories = {c["label"] for c in body["analytics"]["spend_by_category"]}
    assert categories == {"Internet", "Utilities"}


def test_summary_only_partial_parse_returns_200_with_warning(api_client: TestClient) -> None:
    noisy_bill = (
        "City Utility Board\n"
        "Date: 10/12/2026\n"
        "Garbled OCR row ##@@\n"
        "Total Due: ₹1,450.00\n"
    ).encode("utf-8")
    resp = api_client.post(
        "/api/v1/invoices/process",
        files={"file": ("partial_bill.txt", noisy_bill, "text/plain")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["parse_status"] == "PARTIAL_PARSE"
    assert body["total_items"] == 0
    assert len(body["warnings"]) >= 1
    assert Decimal(str(body["analytics"]["reconciliation"]["reported_grand_total"])) == Decimal("1450.00")


def test_unreadable_gibberish_txt_still_returns_422(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/v1/invoices/process",
        files={"file": ("gibberish.txt", b"hello world nothing structured here", "text/plain")},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["error_code"] == "unparseable_invoice"


def test_decimal_stats_median_even_and_odd() -> None:
    odd = compute_decimal_stats("amount", [Decimal("30.00"), Decimal("10.00"), Decimal("20.00")])
    assert odd.min == Decimal("10.00")
    assert odd.median == Decimal("20.00")
    assert odd.mean == Decimal("20.00")
    assert odd.max == Decimal("30.00")
    assert odd.sum == Decimal("60.00")

    even = compute_decimal_stats(
        "amount",
        [Decimal("0.10"), Decimal("0.20"), Decimal("0.30"), Decimal("0.40")],
    )
    assert even.median == Decimal("0.25")
    assert even.sum == Decimal("1.00")
    assert even.mean == Decimal("0.25")


def test_reconciliation_flags_discrepancy_when_totals_mismatch(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_math_text = """
Corner Cafe Receipt
Coffee Latte   $4.00
Bagel          $6.00
Subtotal: $10.00
Tax: $1.00
Grand Total: $15.00
"""

    class ReceiptPdfReader:
        def __init__(self, _stream: object) -> None:
            self.is_encrypted = False
            self.pages = [SimpleNamespace(extract_text=lambda: bad_math_text)]

    monkeypatch.setattr("src.ingestion.parser.PdfReader", ReceiptPdfReader)
    resp = api_client.post(
        "/api/v1/invoices/process",
        files={"file": ("cafe_receipt.pdf", b"%PDF-1.4 cafe", "application/pdf")},
    )
    assert resp.status_code == 200
    analytics = resp.json()["analytics"]
    assert analytics["profile"]["document_type"] == "receipt"
    assert analytics["reconciliation"]["status"] == "DISCREPANCY"
    assert Decimal(str(analytics["reconciliation"]["reconciliation_diff"])) == Decimal("4.00")
    assert "reconciliation_discrepancy" in analytics["quality_flags"]


def test_multisheet_summary_sheets_and_footer_rows_emit_compact_warnings(
    api_client: TestClient,
) -> None:
    wb = Workbook()
    ws_items = wb.active
    ws_items.title = "Line Items"
    ws_items.append(["Brand", "Product", "Qty", "Rate", "Amount"])
    ws_items.append(["Lakme", "Forever Matte Lipstick", 1, "250.00", "250.00"])
    ws_items.append(["---", "---", None, None, None])
    ws_items.append(["Nykaa", "Bonus Mini Kajal (Free Gift)", 1, None, None])
    ws_items.append(["Nykaa", "ORDER FEE", 1, "19.00", "19.00"])
    ws_items.append(["", "TOTAL", None, None, "269.00"])
    ws_items.append(["", "GRAND TOTAL", None, None, "269.00"])
    ws_items.append(["BadBrand", "Broken Negative Cost", 1, "-5.00", "-5.00"])
    ws_items.append(["Acme", "Unpriced Note A", 1, None, None])
    ws_items.append(["Acme", "Unpriced Note B", 1, None, None])

    ws_sum = wb.create_sheet(title="Summary & Analytics")
    ws_sum.append(["Metric", "Value"])
    for i in range(21):
        ws_sum.append([f"KPI {i + 1}", i * 10])

    ws_cat = wb.create_sheet(title="Category Summary")
    ws_cat.append(["Category", "Spend"])
    for i in range(19):
        ws_cat.append([f"Cat {i + 1}", None])

    buf = io.BytesIO()
    wb.save(buf)

    resp = api_client.post(
        "/api/v1/invoices/process",
        files={
            "file": (
                "Nykaa_Order_Inventory_Pricing_Dec2026.xlsx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["parse_status"] == "PARTIAL_PARSE"
    # Only the genuine Lakme item must be extracted (TOTAL, ORDER FEE, Free Gift, negative cost excluded).
    assert body["total_items"] == 1
    assert Decimal(str(body["analytics"]["reconciliation"]["computed_line_sum"])) == Decimal("250.00")

    warnings: list[str] = body["warnings"]
    assert len(warnings) == 5
    assert any("Skipped 4 non-item/summary row(s)." in w for w in warnings)
    assert any("Skipped 2 rollup/non-priced row(s)." in w for w in warnings)
    assert any("negative unit cost" in w.lower() for w in warnings)
    assert any("[Summary & Analytics] Skipped summary/rollup sheet (21 rows)." == w for w in warnings)
    assert any("[Category Summary] Skipped summary/rollup sheet (19 rows)." == w for w in warnings)


def test_single_sheet_named_summary_still_parses_line_items(api_client: TestClient) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.append(["Brand", "Product", "Rate"])
    ws.append(["Maybelline", "Colossal Kajal", "199.00"])
    buf = io.BytesIO()
    wb.save(buf)

    resp = api_client.post(
        "/api/v1/invoices/process",
        files={
            "file": (
                "single_summary.xlsx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["parse_status"] == "OK"
    assert body["total_items"] == 1
    assert body["warnings"] == []


def test_serial_columns_never_map_to_product_name_and_catalog_sheet_triggers_applicable(
    api_client: TestClient,
) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Inventory"
    ws.append(["S.No", "Item #", "Brand", "Product Description", "SKU", "MRP", "Net Cost", "Qty"])
    ws.append([1, 1, "Nykaa", "So Matte Lipstick - Taupe", "NYK-11M", "450.00", "275.00", 2])
    ws.append([2, 2, "Lakme", "Forever Matte Lipstick", "LAK-95", "550.00", "340.00", 1])

    ws_sum = wb.create_sheet(title="Summary & Analytics")
    ws_sum.append(["KPI", "Total"])
    ws_sum.append(["Total Net Cost", "890.00"])
    ws_sum.append(["Total MRP Value", "1450.00"])
    ws_sum.append(["Est. Retail Revenue", "1290.00"])

    buf = io.BytesIO()
    wb.save(buf)

    resp = api_client.post(
        "/api/v1/invoices/process",
        files={
            "file": (
                "Nykaa_Order_Inventory_Pricing_Dec2026.xlsx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    # Retail/catalog columns trigger CATALOG_APPLICABLE -> CATALOG_GAP in review queue.
    assert body["catalog_applicability"] == "CATALOG_APPLICABLE"
    assert body["total_items"] == 2
    names = [item["product"]["product_name"] for item in body["items"]]
    assert names == ["So Matte Lipstick - Taupe", "Forever Matte Lipstick"]
    assert all(not name.isdigit() for name in names)

    # Summary-sheet KPI rollups must NOT mix into item-level numeric_stats.
    item_stat_cols = [s["column"] for s in body["analytics"]["numeric_stats"]]
    rollup_cols = [s["column"] for s in body["analytics"]["summary_rollups"]]
    assert all("Summary & Analytics" not in c for c in item_stat_cols)
    assert any("Summary & Analytics" in c for c in rollup_cols)

    xlsx_resp = api_client.get("/api/v1/exports/xlsx")
    assert xlsx_resp.status_code == 200
    out_wb = load_workbook(io.BytesIO(xlsx_resp.content), data_only=True)
    assert "sheet_rollups" in out_wb.sheetnames

    queue_ws = out_wb["review_queue"]
    headers = [queue_ws.cell(row=1, column=c).value for c in range(1, queue_ws.max_column + 1)]
    status_idx = headers.index("catalog_status") + 1
    assert queue_ws.cell(row=2, column=status_idx).value == "CATALOG_GAP"


