"""Unit tests for Layer 4 ingestion parser, FastAPI endpoints, and UI layer decoupling."""

from __future__ import annotations

import ast
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pypdf.errors import PdfReadError

from src.api.main import create_app
from src.ingestion.parser import parse_pdf_invoice, parse_txt_invoice
from src.pricing.calculator import calculate_pricing
from src.resolution.matcher import CatalogRecord, DEFAULT_CATALOG_PATH, HybridSKUMatcher
from tests.test_resolution import DeterministicCharNgramEmbedding


@pytest.fixture()
def api_client(tmp_path: Path) -> tuple[TestClient, Path]:
    """Create a FastAPI TestClient backed by ephemeral ChromaDB and temp review queue."""
    matcher = HybridSKUMatcher(
        catalog_path=DEFAULT_CATALOG_PATH,
        use_ephemeral_chroma=True,
        embedding_function=DeterministicCharNgramEmbedding(),
    )
    app = create_app(
        matcher=matcher,
        catalog_path=DEFAULT_CATALOG_PATH,
        review_queue_dir=tmp_path,
    )
    return TestClient(app), tmp_path


def test_health_endpoint_reports_counts(api_client: tuple[TestClient, Path]) -> None:
    client, _ = api_client
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["catalog_count"] == 19
    assert body["index_count"] == 19
    assert body["review_queue_count"] == 0


def test_parse_both_sample_vendor_invoices() -> None:
    inv1 = Path("data/sample_invoices/vendor_invoice_01.txt").read_text(encoding="utf-8")
    inv2 = Path("data/sample_invoices/vendor_invoice_02.txt").read_text(encoding="utf-8")

    items1 = parse_txt_invoice(inv1)
    items2 = parse_txt_invoice(inv2)

    assert len(items1) == 6
    assert items1[2].pack_quantity == 2
    assert items1[4].variant_or_shade is None

    assert len(items2) == 6
    assert items2[1].pack_quantity == 2
    assert items2[2].mrp is None


def test_process_csv_invoice_and_review_queue_round_trip(
    api_client: tuple[TestClient, Path],
) -> None:
    client, queue_dir = api_client
    csv_bytes = (
        "brand,product_name,variant_or_shade,net_weight_value,net_weight_unit,pack_quantity,unit_cost,mrp,extraction_confidence\n"
        "Maybelline,Fit Me Matte+Poreless Liquid Foundation,128 Warm Nude,30,ml,1,415.00,649.00,0.97\n"
        "Cetaphil,Gentle Skin Cleanser,,250,ml,1,390.00,429.00,0.95\n"
        "Nykaa Cosmetics,So Matte Lipstick,,4.2,g,1,275.00,450.00,0.90\n"
    ).encode("utf-8")

    response = client.post(
        "/api/v1/invoices/process",
        files={"file": ("batch.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 200
    body = response.json()

    assert body["filename"] == "batch.csv"
    assert body["total_items"] == 3
    assert body["matched_count"] == 2
    assert body["approved_count"] == 1
    assert body["anomaly_flagged_count"] == 1
    assert body["review_queued_count"] == 1
    assert len(body["matched_skus"]) == 2
    assert len(body["anomalies"]) == 1
    assert "cost_spike" in body["anomalies"][0]["anomaly_flags"]
    assert len(body["review_queue_entries"]) == 1

    queue_resp = client.get("/api/v1/review-queue")
    assert queue_resp.status_code == 200
    queue_body = queue_resp.json()
    assert queue_body["count"] == 1
    assert queue_body["corrupted_files"] == []
    assert queue_body["items"][0]["resolution"]["decision"] == "NEEDS_REVIEW"
    assert len(list(queue_dir.glob("*.json"))) == 1


def test_process_txt_invoice_upload(api_client: tuple[TestClient, Path]) -> None:
    client, _ = api_client
    sample_path = Path("data/sample_invoices/vendor_invoice_01.txt")
    response = client.post(
        "/api/v1/invoices/process",
        files={"file": (sample_path.name, sample_path.read_bytes(), "text/plain")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_items"] == 6
    assert len(body["items"]) == 6


def test_process_pdf_invoice_upload_via_pypdf_reader(
    api_client: tuple[TestClient, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    txt_content = Path("data/sample_invoices/vendor_invoice_02.txt").read_text(encoding="utf-8")

    class FakePdfReader:
        def __init__(self, _stream: object) -> None:
            self.is_encrypted = False
            self.pages = [SimpleNamespace(extract_text=lambda: txt_content)]

    monkeypatch.setattr("src.ingestion.parser.PdfReader", FakePdfReader)
    response = client.post(
        "/api/v1/invoices/process",
        files={"file": ("vendor_02.pdf", b"%PDF-1.4 fake bytes", "application/pdf")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_items"] == 6


def test_rejects_unsupported_and_empty_uploads(api_client: tuple[TestClient, Path]) -> None:
    client, _ = api_client

    bad_type = client.post(
        "/api/v1/invoices/process",
        files={"file": ("notes.json", b"{}", "application/json")},
    )
    assert bad_type.status_code == 400

    empty_file = client.post(
        "/api/v1/invoices/process",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert empty_file.status_code == 400


def test_review_queue_skips_corrupted_json_files(api_client: tuple[TestClient, Path]) -> None:
    client, queue_dir = api_client
    (queue_dir / "broken.json").write_text("{not valid json", encoding="utf-8")

    response = client.get("/api/v1/review-queue")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 0
    assert body["corrupted_files"] == ["broken.json"]


def test_streamlit_ui_does_not_import_domain_layers() -> None:
    ui_source = Path("src/ui/app.py").read_text(encoding="utf-8")
    tree = ast.parse(ui_source)
    forbidden_prefixes = (
        "src.resolution",
        "src.pricing",
        "src.extraction",
        "src.ingestion",
    )
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(forbidden_prefixes):
                    violations.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith(forbidden_prefixes):
                violations.append(node.module)

    assert violations == []


def test_encrypted_pdf_returns_structured_400(
    api_client: tuple[TestClient, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client

    class EncryptedPdfReader:
        def __init__(self, _stream: object) -> None:
            self.is_encrypted = True
            self.pages = []

        def decrypt(self, _password: str) -> int:
            return 0

    monkeypatch.setattr("src.ingestion.parser.PdfReader", EncryptedPdfReader)
    response = client.post(
        "/api/v1/invoices/process",
        files={"file": ("locked.pdf", b"%PDF-1.4 locked", "application/pdf")},
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["error_code"] == "encrypted_pdf"
    assert "password-protected" in detail["message"]


def test_scanned_empty_pdf_returns_structured_400_when_ocr_disabled(
    api_client: tuple[TestClient, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    monkeypatch.setenv("ENABLE_PDF_OCR", "false")

    class EmptyPdfReader:
        def __init__(self, _stream: object) -> None:
            self.is_encrypted = False
            self.pages = [SimpleNamespace(extract_text=lambda: "   \n  ")]

    monkeypatch.setattr("src.ingestion.parser.PdfReader", EmptyPdfReader)
    response = client.post(
        "/api/v1/invoices/process",
        files={"file": ("nyka order.pdf", b"%PDF-1.4 scanned", "application/pdf")},
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["error_code"] == "scanned_pdf"
    assert "scanned/image PDF" in detail["message"]


def test_corrupt_pdf_returns_structured_422(
    api_client: tuple[TestClient, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client

    def _raise_corrupt(_stream: object) -> None:
        raise PdfReadError("EOF marker not found")

    monkeypatch.setattr("src.ingestion.parser.PdfReader", _raise_corrupt)
    response = client.post(
        "/api/v1/invoices/process",
        files={"file": ("corrupt.pdf", b"not a pdf", "application/pdf")},
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["error_code"] == "corrupt_pdf"


def test_nykaa_multiline_pdf_parses_items_and_filters_fee_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nykaa_text = """
Registered Address for Nykaa E-Retail Limited
PAGE 1 / 4
INVOICE # : CWH011415360 SOLD BY : CWH-NYKAA E-RETAIL LIMITED
Product Description SALE
PRICE
QTY DISC CGST SGST/UGST IGST NET
AMT
Rate Amt Rate Amt Rate Amt
Maybelline New York
Colossal Kajal Super
Black, 2X Blacker & 2X
Colossal, Matte Finish
Kajal(0.35gm)
SKU # 8901526301614
HSN# : 33042000
239.85 2 13.24 0.00 0.00 0.00 0.00 18.00 71.15 466.46
Lacto Calamine
Purifying Facial
Cleansing wipes with
Neem & Aloe - 30
Usable Wipes
SKU # LACTO00000004
HSN# : 34013019
69.30 6 10.61 0.00 0.00 0.00 0.00 5.00 19.30 405.19
Love Earth Lip Gloss It
Up - Pack Of 9(1.6mlx9)
SKU # LOVEE00000291
HSN# : 33041000
699.00 1 17.84 0.00 0.00 0.00 0.00 18.00 103.91 681.16
COD Charge
HSN# : 999799
0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
Shipping & Platform
Fees
HSN# : 996819
5.00 0.00 0.00 0.00 0.00 0.00 18.00 0.76 5.00
GiftWrap Charge
HSN# : 998541
0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
5203.77
DISCOUNT (PLATUNLOCK) : INR 278.66
TAX AMOUNT : INR 724.09
ROUND OFF : INR -0.01
GRAND TOTAL : INR 5204.00
"""

    class NykaaPdfReader:
        def __init__(self, _stream: object) -> None:
            self.is_encrypted = False
            self.pages = [SimpleNamespace(extract_text=lambda: nykaa_text)]

    monkeypatch.setattr("src.ingestion.parser.PdfReader", NykaaPdfReader)
    items = parse_pdf_invoice(b"%PDF-1.4 nykaa")

    assert len(items) == 3

    kajal, wipes, gloss = items
    assert kajal.brand == "Maybelline New York"
    assert kajal.net_weight_value == Decimal("0.35")
    assert kajal.net_weight_unit == "g"
    assert kajal.pack_quantity == 1
    assert kajal.unit_cost == Decimal("233.23")
    assert kajal.mrp is None

    assert wipes.brand == "Lacto Calamine"
    assert wipes.net_weight_value == Decimal("30")
    assert wipes.net_weight_unit == "pcs"
    assert wipes.unit_cost == Decimal("67.53")

    assert gloss.brand == "Love Earth"
    assert gloss.net_weight_value == Decimal("1.6")
    assert gloss.net_weight_unit == "ml"
    assert gloss.pack_quantity == 9
    assert gloss.unit_cost == Decimal("681.16")

    # Missing invoice MRP must be flagged downstream rather than invented.
    pricing = calculate_pricing(
        kajal,
        CatalogRecord(
            sku_id="SKU-TEST-KAJAL",
            brand="Maybelline",
            product_name="Colossal Kajal",
            net_weight_value=Decimal("0.35"),
            net_weight_unit="g",
            pack_quantity=1,
            mrp=Decimal("249.00"),
            baseline_cost=Decimal("200.00"),
        ),
    )
    assert "missing_mrp" in pricing.anomaly_flags


def test_amazon_order_summary_parses_dual_prices_and_routes_to_review(
    api_client: tuple[TestClient, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = api_client
    amazon_text = """
12/19/26, 7:50 PM
Now
<
Order details
Delivered in 9 minutes
Arrived at 10:48 am
4 items in order
Sprite Soft Drink
2 L • 1 unit
₹85
₹100
Mother Dairy Classic Dahi Pouch
1 kg • 1 unit
₹80
₹85
Coca-Cola Original Taste Soft Drink
2 L • 1 unit
₹92
₹100
Sunfeast Mom's Magic Shines Shining Butter Cookie
128 g • 2 units
₹60
₹70
Bill summary
Items total
₹355 ₹317
Handling fee
Free for prime
₹10 FREE
Delivery fee
₹30 FREE
You pay
Inclusive of taxes
₹395 ₹317
https://www.amazon.in/tez/browse/orderTracking?cpbrand=qqfsWw8RkO&orderID=408-7340097
1/1
"""

    class AmazonPdfReader:
        def __init__(self, _stream: object) -> None:
            self.is_encrypted = False
            self.pages = [SimpleNamespace(extract_text=lambda: amazon_text)]

    monkeypatch.setattr("src.ingestion.parser.PdfReader", AmazonPdfReader)
    response = client.post(
        "/api/v1/invoices/process",
        files={"file": ("amazon order.pdf", b"%PDF-1.4 amazon", "application/pdf")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_items"] == 4
    assert body["review_queued_count"] == 4
    assert body["matched_count"] == 0

    first_product = body["items"][0]["product"]
    assert first_product["brand"] == "Sprite"
    assert Decimal(first_product["unit_cost"]) == Decimal("85")
    assert Decimal(first_product["mrp"]) == Decimal("100")
    assert first_product["extraction_confidence"] < 0.80

    cookie_product = body["items"][3]["product"]
    assert Decimal(cookie_product["net_weight_value"]) == Decimal("128")
    assert cookie_product["net_weight_unit"] == "g"
    assert cookie_product["pack_quantity"] == 2
    assert Decimal(cookie_product["unit_cost"]) == Decimal("60")
    assert Decimal(cookie_product["mrp"]) == Decimal("70")


def test_nykaa_header_bleed_stripped_before_first_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nykaa_text = """
Registered Address for Any Vendor Pvt Ltd
123 Arbitrary Tower, Some Road, Mumbai-400001
Random Customer Name
456 Unknown Sector 99, Gurgaon, Haryana - 122001
Order# : NYK-99999999
Date : 19/12/2026
PAGE 1 / 2
Product Description SALE
PRICE
QTY DISC CGST SGST/UGST IGST NET
AMT
Rate Amt Rate Amt Rate Amt
Lakme Forever Matte
Lipstick, Red Wine(4.5gm)
SKU # 8901030777110
HSN# : 33041000
263.00 2 13.42 0.00 0.00 0.00 0.00 18.00 78.19 512.58
"""

    class HeaderPdfReader:
        def __init__(self, _stream: object) -> None:
            self.is_encrypted = False
            self.pages = [SimpleNamespace(extract_text=lambda: nykaa_text)]

    monkeypatch.setattr("src.ingestion.parser.PdfReader", HeaderPdfReader)
    items = parse_pdf_invoice(b"%PDF-1.4 header-bleed")

    assert len(items) == 1
    first = items[0]
    assert first.brand == "Lakme"
    assert "Random Customer" not in first.product_name
    assert "Unknown Sector" not in first.product_name
    assert "PRICE" not in first.product_name
    assert first.source_modality == "native_text"


def test_handwritten_and_low_ocr_confidence_force_needs_review(
    api_client: tuple[TestClient, Path],
) -> None:
    client, _ = api_client
    csv_bytes = (
        "brand,product_name,variant_or_shade,net_weight_value,net_weight_unit,pack_quantity,unit_cost,mrp,extraction_confidence,source_modality,ocr_confidence\n"
        "Maybelline,Fit Me Matte+Poreless Liquid Foundation,128 Warm Nude,30,ml,1,415.00,649.00,0.98,handwritten,0.95\n"
        "Maybelline,Fit Me Matte+Poreless Liquid Foundation,128 Warm Nude,30,ml,1,415.00,649.00,0.98,scanned_pdf,0.62\n"
    ).encode("utf-8")

    response = client.post(
        "/api/v1/invoices/process",
        files={"file": ("ocr_review.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_items"] == 2
    assert body["matched_count"] == 0
    assert body["review_queued_count"] == 2

    reasons_0 = body["items"][0]["resolution"]["review_reasons"]
    reasons_1 = body["items"][1]["resolution"]["review_reasons"]
    assert "handwritten_requires_review" in reasons_0
    assert "low_ocr_confidence" in reasons_1
    assert body["items"][0]["product"]["source_modality"] == "handwritten"
    assert body["items"][1]["product"]["ocr_confidence"] == 0.62

