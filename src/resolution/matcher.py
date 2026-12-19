"""Hybrid entity resolution (BM25 + ChromaDB) for matching extracted products to master catalog SKUs."""

from __future__ import annotations

import csv
import math
import re
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Literal
from uuid import uuid4

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from pydantic import BaseModel, ConfigDict, Field
from rank_bm25 import BM25Okapi

from src.extraction.schemas import NormalizedProduct, WeightUnit

DEFAULT_CATALOG_PATH = Path("data/master_catalog/master_catalog.csv")
DEFAULT_CHROMA_DIR = Path("data/chroma_db")
DEFAULT_REVIEW_QUEUE_DIR = Path("data/review_queue")
DEFAULT_COLLECTION_NAME = "master_catalog_skus"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

MATCH_THRESHOLD = 0.80
NEW_SKU_THRESHOLD = 0.45
MIN_TOP_MARGIN = 0.04
BM25_WEIGHT = 0.55
SEMANTIC_WEIGHT = 0.45
MAX_MISMATCH_CAP = 0.74

ResolutionDecision = Literal["MATCH", "NEEDS_REVIEW", "NEW_SKU"]

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_JOINED_UNIT_RE = re.compile(r"^(\d+(?:\.\d+)?)(g|gm|gms|ml|kg|l|pcs|pc)$")
_UNIT_TOKEN_NORMALIZATION = {
    "gm": "g",
    "gms": "g",
    "gram": "g",
    "grams": "g",
    "mls": "ml",
    "pc": "pcs",
}
_BASE_WEIGHT_MULTIPLIERS: dict[WeightUnit, tuple[str, Decimal]] = {
    "g": ("mass", Decimal("1")),
    "kg": ("mass", Decimal("1000")),
    "ml": ("volume", Decimal("1")),
    "l": ("volume", Decimal("1000")),
    "pcs": ("count", Decimal("1")),
}


class CatalogRecord(BaseModel):
    """Validated master catalog SKU row."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    sku_id: str = Field(..., min_length=1)
    brand: str = Field(..., min_length=1)
    product_name: str = Field(..., min_length=1)
    variant_or_shade: str | None = None
    category: str = Field(default="")
    net_weight_value: Decimal = Field(..., gt=Decimal("0"))
    net_weight_unit: WeightUnit
    pack_quantity: int = Field(default=1, ge=1)
    mrp: Decimal = Field(..., gt=Decimal("0"))
    baseline_cost: Decimal = Field(..., ge=Decimal("0"))
    currency: str = Field(default="INR", pattern=r"^[A-Z]{3}$")


class SKUCandidate(BaseModel):
    """Candidate catalog match with component and combined confidence scores."""

    model_config = ConfigDict(extra="forbid")

    sku_id: str
    brand: str
    product_name: str
    variant_or_shade: str | None = None
    net_weight_value: Decimal
    net_weight_unit: WeightUnit
    pack_quantity: int
    mrp: Decimal
    baseline_cost: Decimal
    bm25_score: float = Field(..., ge=0.0, le=1.0)
    semantic_score: float = Field(..., ge=0.0, le=1.0)
    attribute_score: float = Field(..., ge=0.0, le=1.0)
    combined_score: float = Field(..., ge=0.0, le=1.0)


class ResolutionResult(BaseModel):
    """Structured SKU resolution result and human-review routing decision."""

    model_config = ConfigDict(extra="forbid")

    decision: ResolutionDecision
    confidence: float = Field(..., ge=0.0, le=1.0)
    best_match: SKUCandidate | None = None
    candidates: list[SKUCandidate] = Field(default_factory=list)
    review_reasons: list[str] = Field(default_factory=list)


def _tokenize(text: str) -> list[str]:
    """Tokenize product strings while preserving shade codes and joined/split size units."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        normalized_unit = _UNIT_TOKEN_NORMALIZATION.get(tok, tok)
        match = _JOINED_UNIT_RE.match(normalized_unit)
        if match:
            num_part, unit_part = match.groups()
            canonical_unit = _UNIT_TOKEN_NORMALIZATION.get(unit_part, unit_part)
            tokens.append(f"{num_part}{canonical_unit}")
            tokens.append(num_part)
            tokens.append(canonical_unit)
        else:
            tokens.append(normalized_unit)
    return tokens


def _format_decimal_compact(value: Decimal) -> str:
    """Format Decimal cleanly without trailing fractional zeroes for text search."""
    normalized = value.normalize()
    text = format(normalized, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _catalog_search_text(record: CatalogRecord) -> str:
    """Build canonical search document for a catalog SKU."""
    weight_str = f"{_format_decimal_compact(record.net_weight_value)}{record.net_weight_unit}"
    weight_spaced = f"{_format_decimal_compact(record.net_weight_value)} {record.net_weight_unit}"
    parts = [
        record.brand,
        record.product_name,
        record.variant_or_shade or "",
        record.category,
        weight_str,
        weight_spaced,
        f"pack {record.pack_quantity}" if record.pack_quantity > 1 else "single",
        record.sku_id,
    ]
    return " ".join(part for part in parts if part).strip()


def _product_query_text(product: NormalizedProduct) -> str:
    """Build canonical search query string from a NormalizedProduct."""
    weight_str = f"{_format_decimal_compact(product.net_weight_value)}{product.net_weight_unit}"
    weight_spaced = f"{_format_decimal_compact(product.net_weight_value)} {product.net_weight_unit}"
    parts = [
        product.brand,
        product.product_name,
        product.variant_or_shade or "",
        weight_str,
        weight_spaced,
        f"pack {product.pack_quantity}" if product.pack_quantity > 1 else "single",
    ]
    return " ".join(part for part in parts if part).strip()


def _to_base_measurement(value: Decimal, unit: WeightUnit) -> tuple[str, Decimal]:
    dimension, multiplier = _BASE_WEIGHT_MULTIPLIERS[unit]
    return dimension, value * multiplier


def _has_token_or_prefix_overlap(left_text: str, right_text: str) -> bool:
    left_tokens = set(_tokenize(left_text))
    right_tokens = set(_tokenize(right_text))
    if left_tokens & right_tokens:
        return True
    for lt in left_tokens:
        if len(lt) < 3:
            continue
        for rt in right_tokens:
            if len(rt) < 3:
                continue
            if lt.startswith(rt) or rt.startswith(lt):
                return True
    return False


def _evaluate_attributes(
    product: NormalizedProduct,
    record: CatalogRecord,
) -> tuple[float, float | None, list[str], bool]:
    """Evaluate structural compatibility between extracted product and catalog SKU.

    Returns (attribute_score, hard_cap, reasons, full_agreement).
    """
    reasons: list[str] = []
    cap: float | None = None
    score = 1.0

    brand_matches = _has_token_or_prefix_overlap(product.brand, record.brand)
    if not brand_matches:
        score *= 0.75

    q_dim, q_base = _to_base_measurement(product.net_weight_value, product.net_weight_unit)
    c_dim, c_base = _to_base_measurement(record.net_weight_value, record.net_weight_unit)
    weight_matches = q_dim == c_dim and abs(q_base - c_base) <= Decimal("0.0001")
    if not weight_matches:
        reasons.append("net_weight_mismatch")
        score *= 0.65
        cap = MAX_MISMATCH_CAP if cap is None else min(cap, MAX_MISMATCH_CAP)

    pack_matches = product.pack_quantity == record.pack_quantity
    if not pack_matches:
        reasons.append("pack_quantity_mismatch")
        score *= 0.65
        cap = MAX_MISMATCH_CAP if cap is None else min(cap, MAX_MISMATCH_CAP)

    variant_agrees = True
    if product.variant_or_shade and record.variant_or_shade:
        q_var = set(_tokenize(product.variant_or_shade))
        c_var = set(_tokenize(record.variant_or_shade))
        q_codes = {t for t in q_var if any(ch.isdigit() for ch in t)}
        c_codes = {t for t in c_var if any(ch.isdigit() for ch in t)}
        if (q_codes and c_codes and not (q_codes & c_codes)) or not _has_token_or_prefix_overlap(
            product.variant_or_shade, record.variant_or_shade
        ):
            variant_agrees = False
            reasons.append("variant_conflict")
            score *= 0.50
            cap = MAX_MISMATCH_CAP if cap is None else min(cap, MAX_MISMATCH_CAP)
    elif record.variant_or_shade and not product.variant_or_shade:
        variant_agrees = False
        reasons.append("missing_variant_or_shade")
        score *= 0.80
        cap = MAX_MISMATCH_CAP if cap is None else min(cap, MAX_MISMATCH_CAP)

    full_agreement = brand_matches and weight_matches and pack_matches and variant_agrees
    return max(0.0, min(1.0, score)), cap, reasons, full_agreement


def _build_default_cpu_embedding_function(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> EmbeddingFunction[Documents]:
    """Create ChromaDB's SentenceTransformer embedding function pinned to CPU."""
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    return SentenceTransformerEmbeddingFunction(
        model_name=model_name,
        device="cpu",
        normalize_embeddings=True,
    )


def load_master_catalog(catalog_path: Path | str = DEFAULT_CATALOG_PATH) -> list[CatalogRecord]:
    """Load and validate master catalog SKUs from CSV."""
    path = Path(catalog_path)
    if not path.exists():
        raise FileNotFoundError(f"Master catalog file not found: {path}")

    records: list[CatalogRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cleaned = {k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
            if not cleaned.get("variant_or_shade"):
                cleaned["variant_or_shade"] = None
            records.append(CatalogRecord(**cleaned))

    if not records:
        raise ValueError(f"Master catalog CSV is empty: {path}")
    return records


class HybridSKUMatcher:
    """Hybrid BM25 + CPU ChromaDB semantic SKU matcher."""

    def __init__(
        self,
        catalog_path: Path | str = DEFAULT_CATALOG_PATH,
        *,
        chroma_dir: Path | str | None = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_function: EmbeddingFunction[Documents] | None = None,
        use_ephemeral_chroma: bool = False,
    ) -> None:
        self.catalog: list[CatalogRecord] = load_master_catalog(catalog_path)
        self._records_by_sku: dict[str, CatalogRecord] = {r.sku_id: r for r in self.catalog}
        self._documents: list[str] = [_catalog_search_text(r) for r in self.catalog]
        self._tokenized_docs: list[list[str]] = [_tokenize(doc) for doc in self._documents]
        self._bm25 = BM25Okapi(self._tokenized_docs)

        self._embedding_fn = embedding_function or _build_default_cpu_embedding_function()
        if use_ephemeral_chroma or chroma_dir is None:
            self._chroma_client = chromadb.EphemeralClient()
        else:
            persist_path = Path(chroma_dir)
            persist_path.mkdir(parents=True, exist_ok=True)
            self._chroma_client = chromadb.PersistentClient(path=str(persist_path))

        # Rebuild collection deterministically from catalog records so updates stay in sync.
        try:
            self._chroma_client.delete_collection(name=collection_name)
        except Exception:
            pass

        self._collection = self._chroma_client.create_collection(
            name=collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self._collection.add(
            ids=[r.sku_id for r in self.catalog],
            documents=self._documents,
            metadatas=[
                {
                    "brand": r.brand,
                    "product_name": r.product_name,
                    "variant_or_shade": r.variant_or_shade or "",
                    "pack_quantity": r.pack_quantity,
                }
                for r in self.catalog
            ],
        )

    def _compute_bm25_scores(self, query_text: str) -> dict[str, float]:
        """Compute bounded [0, 1] BM25 scores normalized against ideal query self-match."""
        query_tokens = _tokenize(query_text)
        if not query_tokens:
            return {r.sku_id: 0.0 for r in self.catalog}

        raw_scores = self._bm25.get_scores(query_tokens)
        corpus_size = max(len(self.catalog), 1)
        unseen_idf = math.log(corpus_size + 1.0)
        k1 = self._bm25.k1

        ideal_score = 0.0
        for token in set(query_tokens):
            idf = self._bm25.idf.get(token, unseen_idf)
            effective_idf = max(float(idf), 0.15)
            ideal_score += effective_idf * (k1 + 1.0) / (1.0 + k1)

        denom = max(ideal_score, 1e-6)
        return {
            record.sku_id: max(0.0, min(1.0, float(raw) / denom))
            for record, raw in zip(self.catalog, raw_scores)
        }

    def _compute_semantic_scores(self, query_text: str) -> dict[str, float]:
        """Query ChromaDB for cosine similarities across catalog SKUs."""
        n_results = len(self.catalog)
        response = self._collection.query(
            query_texts=[query_text],
            n_results=n_results,
            include=["distances"],
        )
        ids = response.get("ids", [[]])[0]
        distances = response.get("distances", [[]])[0]

        scores: dict[str, float] = {r.sku_id: 0.0 for r in self.catalog}
        for sku_id, dist in zip(ids, distances):
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            scores[sku_id] = sim
        return scores

    def resolve(
        self,
        normalized_product: NormalizedProduct,
        *,
        top_k: int = 5,
    ) -> ResolutionResult:
        """Resolve a NormalizedProduct against the master catalog."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")

        query_text = _product_query_text(normalized_product)
        bm25_scores = self._compute_bm25_scores(query_text)
        semantic_scores = self._compute_semantic_scores(query_text)

        scored_entries: list[tuple[SKUCandidate, list[str]]] = []
        for record in self.catalog:
            bm25_score = bm25_scores.get(record.sku_id, 0.0)
            semantic_score = semantic_scores.get(record.sku_id, 0.0)
            base_score = BM25_WEIGHT * bm25_score + SEMANTIC_WEIGHT * semantic_score

            attr_score, hard_cap, reasons, full_agreement = _evaluate_attributes(
                normalized_product, record
            )
            combined = base_score
            if full_agreement and base_score >= 0.60:
                combined = min(1.0, combined + 0.12)
            elif reasons:
                combined *= attr_score

            if hard_cap is not None:
                combined = min(combined, hard_cap)

            combined = round(max(0.0, min(1.0, combined)), 4)
            candidate = SKUCandidate(
                sku_id=record.sku_id,
                brand=record.brand,
                product_name=record.product_name,
                variant_or_shade=record.variant_or_shade,
                net_weight_value=record.net_weight_value,
                net_weight_unit=record.net_weight_unit,
                pack_quantity=record.pack_quantity,
                mrp=record.mrp,
                baseline_cost=record.baseline_cost,
                bm25_score=round(bm25_score, 4),
                semantic_score=round(semantic_score, 4),
                attribute_score=round(attr_score, 4),
                combined_score=combined,
            )
            scored_entries.append((candidate, reasons))

        scored_entries.sort(key=lambda item: item[0].combined_score, reverse=True)
        top_entries = scored_entries[:top_k]
        candidates = [entry[0] for entry in top_entries]

        if not top_entries:
            return ResolutionResult(
                decision="NEW_SKU",
                confidence=0.0,
                best_match=None,
                candidates=[],
                review_reasons=["no_credible_match"],
            )

        best_match, best_reasons = top_entries[0]
        confidence = best_match.combined_score
        reasons = list(dict.fromkeys(best_reasons))

        if confidence < NEW_SKU_THRESHOLD:
            if "no_credible_match" not in reasons:
                reasons.append("no_credible_match")
            decision: ResolutionDecision = "NEW_SKU"
        elif confidence < MATCH_THRESHOLD:
            if "confidence_below_threshold" not in reasons:
                reasons.append("confidence_below_threshold")
            decision = "NEEDS_REVIEW"
        elif (
            len(candidates) >= 2
            and (candidates[0].combined_score - candidates[1].combined_score) < MIN_TOP_MARGIN
        ):
            reasons.append("ambiguous_top_candidates")
            decision = "NEEDS_REVIEW"
        else:
            decision = "MATCH"

        if normalized_product.source_modality == "handwritten":
            if "handwritten_requires_review" not in reasons:
                reasons.append("handwritten_requires_review")
            confidence = min(confidence, MAX_MISMATCH_CAP)
            if decision == "MATCH":
                decision = "NEEDS_REVIEW"

        if (
            normalized_product.ocr_confidence is not None
            and normalized_product.ocr_confidence < MATCH_THRESHOLD
        ):
            if "low_ocr_confidence" not in reasons:
                reasons.append("low_ocr_confidence")
            confidence = min(confidence, MAX_MISMATCH_CAP)
            if decision == "MATCH":
                decision = "NEEDS_REVIEW"

        return ResolutionResult(
            decision=decision,
            confidence=confidence,
            best_match=best_match,
            candidates=candidates,
            review_reasons=reasons,
        )


_DEFAULT_MATCHER: HybridSKUMatcher | None = None


def resolve_sku(
    normalized_product: NormalizedProduct,
    *,
    matcher: HybridSKUMatcher | None = None,
    top_k: int = 5,
) -> ResolutionResult:
    """Resolve a NormalizedProduct using a provided or lazily initialized HybridSKUMatcher."""
    global _DEFAULT_MATCHER
    if matcher is None:
        if _DEFAULT_MATCHER is None:
            _DEFAULT_MATCHER = HybridSKUMatcher()
        matcher = _DEFAULT_MATCHER
    return matcher.resolve(normalized_product, top_k=top_k)


def route_to_review_queue(
    result: ResolutionResult,
    product: NormalizedProduct,
    *,
    queue_dir: Path | str = DEFAULT_REVIEW_QUEUE_DIR,
) -> Path | None:
    """Persist low-confidence or new-SKU resolution results to data/review_queue/ as JSON."""
    if result.decision == "MATCH":
        return None

    target_dir = Path(queue_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", f"{product.brand}-{product.product_name}".lower()).strip("-")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"{timestamp}_{slug[:40]}_{uuid4().hex[:8]}.json"
    out_path = target_dir / filename

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "product": product.model_dump(mode="json"),
        "resolution": result.model_dump(mode="json"),
    }
    import json

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


__all__ = [
    "BM25_WEIGHT",
    "CatalogRecord",
    "HybridSKUMatcher",
    "MATCH_THRESHOLD",
    "MIN_TOP_MARGIN",
    "NEW_SKU_THRESHOLD",
    "ResolutionDecision",
    "ResolutionResult",
    "SEMANTIC_WEIGHT",
    "SKUCandidate",
    "load_master_catalog",
    "resolve_sku",
    "route_to_review_queue",
]
