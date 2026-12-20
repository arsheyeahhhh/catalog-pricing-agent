"""Unit tests for Layer 2 hybrid entity resolution (BM25 + CPU ChromaDB)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from src.extraction.schemas import NormalizedProduct
from src.resolution.matcher import (
    DEFAULT_CATALOG_PATH,
    MATCH_THRESHOLD,
    HybridSKUMatcher,
    _build_default_cpu_embedding_function,
    resolve_sku,
    route_to_review_queue,
)


class DeterministicCharNgramEmbedding(EmbeddingFunction[Documents]):
    """Offline, deterministic CPU embedding function using hashed word and char n-grams."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "deterministic_char_ngram_test"

    def get_config(self) -> dict[str, Any]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "DeterministicCharNgramEmbedding":
        return DeterministicCharNgramEmbedding(dim=int(config.get("dim", 256)))

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
        words = cleaned.split()
        features: list[tuple[str, float]] = []
        for word in words:
            features.append((f"w:{word}", 2.0))
            padded = f"<{word}>"
            for n in (3, 4):
                for i in range(max(0, len(padded) - n + 1)):
                    features.append((f"c{n}:{padded[i : i + n]}", 1.0))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
            idx = int.from_bytes(digest, "little") % self.dim
            vec[idx] += weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_one(doc) for doc in input]


@pytest.fixture(scope="module")
def matcher(tmp_path_factory: pytest.TempPathFactory) -> HybridSKUMatcher:
    """Create an offline HybridSKUMatcher backed by a temp catalog copy and ephemeral ChromaDB."""
    cat_copy = tmp_path_factory.mktemp("catalog") / "master_catalog.csv"
    shutil.copy2(DEFAULT_CATALOG_PATH, cat_copy)
    return HybridSKUMatcher(
        catalog_path=cat_copy,
        use_ephemeral_chroma=True,
        embedding_function=DeterministicCharNgramEmbedding(),
    )


def test_exact_sku_match_high_confidence(matcher: HybridSKUMatcher) -> None:
    product = NormalizedProduct(
        brand="Maybelline",
        product_name="Fit Me Matte+Poreless Liquid Foundation",
        variant_or_shade="128 Warm Nude",
        net_weight_value="30",
        net_weight_unit="ml",
        pack_quantity=1,
        unit_cost="415.00",
        mrp="649.00",
        extraction_confidence=0.98,
    )
    result = resolve_sku(product, matcher=matcher)

    assert result.decision == "MATCH"
    assert result.confidence >= MATCH_THRESHOLD
    assert result.best_match is not None
    assert result.best_match.sku_id == "SKU-MAYB-FM-128-30"
    assert result.candidates[0].sku_id == "SKU-MAYB-FM-128-30"


def test_exact_bundle_pack_resolves_to_twin_pack_not_single(matcher: HybridSKUMatcher) -> None:
    product = NormalizedProduct(
        brand="Minimalist",
        product_name="10% Niacinamide Face Serum Twin Pack",
        variant_or_shade=None,
        net_weight_value="30",
        net_weight_unit="ml",
        pack_quantity=2,
        unit_cost="735.00",
        mrp="1198.00",
        extraction_confidence=0.95,
    )
    result = resolve_sku(product, matcher=matcher)

    assert result.decision == "MATCH"
    assert result.best_match is not None
    assert result.best_match.sku_id == "SKU-MIN-NIA10-30-P2"
    assert result.best_match.pack_quantity == 2


def test_noisy_abbreviated_variant_ranks_expected_sku_first(matcher: HybridSKUMatcher) -> None:
    product = NormalizedProduct(
        brand="MAYB",
        product_name="Fit Me Fdn",
        variant_or_shade="128 Wrm Nde",
        net_weight_value="30",
        net_weight_unit="ml",
        pack_quantity=1,
        unit_cost="412.50",
        mrp="649.00",
        extraction_confidence=0.88,
    )
    result = resolve_sku(product, matcher=matcher)

    assert result.best_match is not None
    assert result.best_match.sku_id == "SKU-MAYB-FM-128-30"
    assert 0.0 <= result.confidence <= 1.0
    assert result.best_match.bm25_score > 0.0
    assert result.best_match.semantic_score > 0.0


def test_missing_shade_on_shaded_sku_routes_to_review(matcher: HybridSKUMatcher) -> None:
    product = NormalizedProduct(
        brand="Nykaa Cosmetics",
        product_name="So Matte Lipstick",
        variant_or_shade=None,
        net_weight_value="4.2",
        net_weight_unit="gm",
        pack_quantity=1,
        unit_cost="270.00",
        mrp="450.00",
        extraction_confidence=0.90,
    )
    result = resolve_sku(product, matcher=matcher)

    assert result.decision == "NEEDS_REVIEW"
    assert result.confidence < MATCH_THRESHOLD
    assert "missing_variant_or_shade" in result.review_reasons


def test_pack_quantity_mismatch_caps_confidence_below_threshold(matcher: HybridSKUMatcher) -> None:
    product = NormalizedProduct(
        brand="Minimalist",
        product_name="10% Niacinamide Face Serum",
        variant_or_shade=None,
        net_weight_value="30",
        net_weight_unit="ml",
        pack_quantity=6,
        unit_cost="2100.00",
        mrp=None,
        extraction_confidence=0.92,
    )
    result = resolve_sku(product, matcher=matcher)

    assert result.decision == "NEEDS_REVIEW"
    assert result.confidence < MATCH_THRESHOLD
    assert "pack_quantity_mismatch" in result.review_reasons


def test_net_weight_mismatch_caps_confidence_below_threshold(matcher: HybridSKUMatcher) -> None:
    product = NormalizedProduct(
        brand="Cetaphil",
        product_name="Gentle Skin Cleanser",
        variant_or_shade=None,
        net_weight_value="125",
        net_weight_unit="ml",
        pack_quantity=1,
        unit_cost="210.00",
        mrp="320.00",
        extraction_confidence=0.93,
    )
    result = resolve_sku(product, matcher=matcher)

    assert result.decision == "NEEDS_REVIEW"
    assert result.confidence < MATCH_THRESHOLD
    assert "net_weight_mismatch" in result.review_reasons


def test_unrelated_product_classified_as_new_sku(matcher: HybridSKUMatcher) -> None:
    product = NormalizedProduct(
        brand="Dyson",
        product_name="Airwrap Multi-Styler Complete Long",
        variant_or_shade="Nickel Copper",
        net_weight_value="1",
        net_weight_unit="pcs",
        pack_quantity=1,
        unit_cost="38000.00",
        mrp="45900.00",
        extraction_confidence=0.91,
    )
    result = resolve_sku(product, matcher=matcher)

    assert result.decision == "NEW_SKU"
    assert result.confidence < 0.45
    assert "no_credible_match" in result.review_reasons


def test_route_to_review_queue_persists_only_non_matches(
    matcher: HybridSKUMatcher, tmp_path: Path
) -> None:
    exact_product = NormalizedProduct(
        brand="Cetaphil",
        product_name="Gentle Skin Cleanser",
        variant_or_shade=None,
        net_weight_value="250",
        net_weight_unit="ml",
        pack_quantity=1,
        unit_cost="292.00",
        mrp="429.00",
        extraction_confidence=0.96,
    )
    match_res = resolve_sku(exact_product, matcher=matcher)
    assert match_res.decision == "MATCH"
    assert route_to_review_queue(match_res, exact_product, queue_dir=tmp_path) is None

    ambiguous_product = NormalizedProduct(
        brand="Nykaa Cosmetics",
        product_name="So Matte Lipstick",
        variant_or_shade=None,
        net_weight_value="4.2",
        net_weight_unit="g",
        pack_quantity=1,
        unit_cost="270.00",
        mrp="450.00",
        extraction_confidence=0.89,
    )
    review_res = resolve_sku(ambiguous_product, matcher=matcher)
    queued_path = route_to_review_queue(review_res, ambiguous_product, queue_dir=tmp_path)

    assert queued_path is not None
    assert queued_path.exists()
    data = json.loads(queued_path.read_text(encoding="utf-8"))
    assert data["resolution"]["decision"] == "NEEDS_REVIEW"
    assert Decimal(data["product"]["unit_cost"]) == Decimal("270.00")


def test_default_embedding_function_forces_cpu_device(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeSentenceTransformerEF:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(
        "chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction",
        FakeSentenceTransformerEF,
    )
    _build_default_cpu_embedding_function()

    assert captured["device"] == "cpu"
    assert captured["normalize_embeddings"] is True
