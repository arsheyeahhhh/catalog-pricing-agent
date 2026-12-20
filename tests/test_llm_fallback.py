"""Offline unit and integration tests for opt-in Gemini LLM extraction fallback."""

from __future__ import annotations

import json
import logging
import shutil
import types
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.main import create_app
from src.ingestion.parser import InvoiceParseError, parse_document_upload
from src.llm.extractor import (
    LLMExtractedInvoice,
    LLMExtractedItem,
    LLMExtractionError,
    _GeminiInvoicePayload,
    extract_invoice_with_llm,
    verify_llm_extraction,
)
from src.resolution.matcher import DEFAULT_CATALOG_PATH, HybridSKUMatcher
from tests.test_resolution import DeterministicCharNgramEmbedding


class _MockResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _MockModels:
    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> _MockResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return _MockResponse(self.response_text)


class _MockClient:
    def __init__(self, response_text: str) -> None:
        self.models = _MockModels(response_text)


def _make_isolated_app(tmp_path: Path) -> TestClient:
    cat_copy = tmp_path / "master_catalog.csv"
    shutil.copy2(DEFAULT_CATALOG_PATH, cat_copy)
    matcher = HybridSKUMatcher(
        catalog_path=cat_copy,
        chroma_dir=tmp_path / "chroma",
        embedding_function=DeterministicCharNgramEmbedding(),
    )
    app = create_app(
        matcher=matcher,
        catalog_path=cat_copy,
        chroma_dir=tmp_path / "chroma",
        review_queue_dir=tmp_path / "queue",
    )
    return TestClient(app)


def test_llm_flag_off_never_calls_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_LLM_FALLBACK", "false")
    mock_client = _MockClient("{}")

    with pytest.raises(InvoiceParseError) as exc_info:
        parse_document_upload("gibberish.txt", b"completely unstructured note with no amounts", llm_client=mock_client)

    assert exc_info.value.error_code == "unparseable_invoice"
    assert mock_client.models.calls == []


def test_llm_missing_api_key_fails_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_LLM_FALLBACK", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(LLMExtractionError) as exc_info:
        extract_invoice_with_llm("Vendor X billed 500 INR")

    assert exc_info.value.error_code == "missing_gemini_api_key"


def test_llm_malformed_json_and_float_money_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_LLM_FALLBACK", "true")

    with pytest.raises(LLMExtractionError) as bad_json:
        extract_invoice_with_llm("invoice text", client=_MockClient("{not valid json"))
    assert bad_json.value.error_code == "llm_malformed_json"

    float_payload = json.dumps(
        {
            "vendor": "Acme",
            "currency": "INR",
            "items": [{"name": "Item A", "qty": "1", "unit_price": 100.5, "line_total": "100.50"}],
            "grand_total": "100.50",
        }
    )
    with pytest.raises(LLMExtractionError) as bad_type:
        extract_invoice_with_llm("Item A 100.50", client=_MockClient(float_payload))
    assert bad_type.value.error_code == "llm_invalid_type"

    with pytest.raises(ValidationError):
        LLMExtractedItem(name="Item A", qty="1", unit_price=10.5)  # type: ignore[arg-type]


def test_llm_plain_string_schema_and_valid_reconciling_output(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("ENABLE_LLM_FALLBACK", "true")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")

    source_text = (
        "Thank you for purchasing two Seat Licenses from CloudCo Services on 2026-12-01. "
        "Items came to ₹1,250.00 (each ₹625.00), GST ₹225.00, promo ₹50.00, final paid ₹1,425.00."
    )
    payload = json.dumps(
        {
            "vendor": "CloudCo Services",
            "currency": "INR",
            "invoice_date": "2026-12-01",
            "items": [{"name": "Seat License", "qty": "2", "unit_price": "625.00", "line_total": "1250.00"}],
            "subtotal": "1250.00",
            "tax": "225.00",
            "discount": "50.00",
            "grand_total": "1425.00",
        }
    )
    mock_client = _MockClient(payload)
    with caplog.at_level(logging.WARNING):
        doc = parse_document_upload("cloud_note.txt", source_text.encode("utf-8"), llm_client=mock_client)

    assert doc.parser_stage == "llm_fallback"
    assert doc.llm_verification_status == "LLM_VERIFIED"
    assert doc.llm_reconciliation_diff == Decimal("0.00")
    assert doc.parse_status == "OK"
    assert any("ENABLE_LLM_FALLBACK=true" in rec.message for rec in caplog.records)

    # Confirm Gemini call used temperature=0 and plain-string _GeminiInvoicePayload schema (no Decimal).
    assert len(mock_client.models.calls) == 1
    call = mock_client.models.calls[0]
    assert call["config"]["temperature"] == 0
    schema_cls = call["config"]["response_schema"]
    assert schema_cls is _GeminiInvoicePayload
    assert "Decimal" not in json.dumps(schema_cls.model_json_schema())


def test_llm_grounding_check_catches_hallucinated_numbers_that_add_up() -> None:
    extracted = LLMExtractedInvoice(
        vendor="Phantom Co",
        currency="INR",
        items=[
            LLMExtractedItem(name="Item A", qty="1", unit_price="100.00", line_total="100.00"),
            LLMExtractedItem(name="Item B", qty="1", unit_price="200.00", line_total="200.00"),
        ],
        subtotal="300.00",
        tax="0.00",
        discount="0.00",
        grand_total="300.00",
    )
    # Source text has completely different numbers — arithmetic matches, grounding fails!
    source_text = "Phantom Co invoice. Total paid ₹999.00 on 2026-12-10."
    result = verify_llm_extraction(extracted, source_text=source_text)

    assert result.status == "LLM_UNVERIFIED"
    assert result.reason == "value_not_in_source"
    assert result.reconciliation_diff == Decimal("0.00")
    assert "grand_total=300.00" in result.ungrounded_values
    assert "subtotal=300.00" in result.ungrounded_values
    assert "items[1].line_total=100.00" in result.ungrounded_values


def test_llm_hallucinated_total_routes_every_row_to_review_as_unverified(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ENABLE_LLM_FALLBACK", "true")
    payload = json.dumps(
        {
            "vendor": "MysteryVendor",
            "currency": "INR",
            "items": [
                {"name": "Alpha Pack", "qty": "1", "unit_price": "100.00", "line_total": "100.00"},
                {"name": "Beta Pack", "qty": "1", "unit_price": "150.00", "line_total": "150.00"},
            ],
            "subtotal": "250.00",
            "tax": "0.00",
            "discount": "0.00",
            "grand_total": "350.00",
        }
    )

    def _fake_extract(source_text: str, *, client: Any | None = None):
        return extract_invoice_with_llm(source_text, client=_MockClient(payload))

    monkeypatch.setattr("src.llm.extractor.extract_invoice_with_llm", _fake_extract)

    client = _make_isolated_app(tmp_path)
    raw_note = b"MysteryVendor memo line alpha 100.00 beta 150.00 sub 250.00 total 350.00"
    resp = client.post(
        "/api/v1/invoices/process",
        files={"file": ("memo.txt", raw_note, "text/plain")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["parser_stage"] == "llm_fallback"
    assert body["llm_verification_status"] == "LLM_UNVERIFIED"
    assert Decimal(str(body["llm_reconciliation_diff"])) == Decimal("100.00")
    assert body["approved_count"] == 0
    assert body["review_queued_count"] == 2

    queue = client.get("/api/v1/review-queue", params={"status": "pending"}).json()
    assert queue["pending_count"] == 2
    for entry in queue["items"]:
        assert entry["catalog_status"] == "LLM_UNVERIFIED"
        assert "llm_unverified" in entry["resolution"]["review_reasons"]
        assert "reconciliation_diff:100.00" in entry["resolution"]["review_reasons"]


def test_llm_verified_uses_normal_hybrid_matcher_not_forced_to_review(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ENABLE_LLM_FALLBACK", "true")
    payload = json.dumps(
        {
            "vendor": "Lakme",
            "currency": "INR",
            "items": [
                {
                    "name": "9to5 Primer Matte Lipstick Rosy Sunday 3.6g",
                    "qty": "1",
                    "unit_price": "240.00",
                    "line_total": "240.00",
                }
            ],
            "subtotal": "240.00",
            "tax": "0.00",
            "discount": "0.00",
            "grand_total": "240.00",
        }
    )

    def _fake_extract(source_text: str, *, client: Any | None = None):
        return extract_invoice_with_llm(source_text, client=_MockClient(payload))

    monkeypatch.setattr("src.llm.extractor.extract_invoice_with_llm", _fake_extract)

    client = _make_isolated_app(tmp_path)
    # Trigger deterministic summary_only (zero rows) -> LLM fallback fires.
    resp = client.post(
        "/api/v1/invoices/process",
        files={"file": ("lakme_memo.txt", b"Total: 240.00", "text/plain")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["parser_stage"] == "llm_fallback"
    assert body["llm_verification_status"] == "LLM_VERIFIED"
    # Verify it was NOT forced with llm_unverified reason (went through normal matcher).
    reasons = body["items"][0]["resolution"]["review_reasons"]
    assert "llm_unverified" not in reasons
