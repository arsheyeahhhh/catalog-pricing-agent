"""Unit tests for Layer 4 ingestion parser, FastAPI endpoints, and UI layer decoupling."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.ingestion.parser import parse_txt_invoice
from src.resolution.matcher import DEFAULT_CATALOG_PATH, HybridSKUMatcher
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
