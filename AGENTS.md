# Engineering Rules & Agent Guidelines

This document defines the standing engineering rules for **Automated E-Commerce Catalog & Pricing Intelligence Agent**.

## 1. Workflow & Planning
- **Plan-first before editing code:** Inspect relevant modules and present or agree on an implementation plan before making non-trivial code changes.
- **No unverified claims:** Report only observed file paths, symbol names, and command/test outputs.

## 2. Deterministic Pricing & Math
- **Zero LLM arithmetic:** Never delegate pricing, discount, tax, FX, or margin math to an LLM.
- **Deterministic Python math only:** All unit costs, landed costs, margins, markups, and recommended prices must be computed deterministically in Python (prefer `decimal.Decimal` with explicit rounding rules).

## 3. Structured Extraction & Contracts
- **Strict Pydantic v2 + Instructor contracts:** Every structured LLM extraction or classification output must be validated against an explicit Pydantic v2 model via Instructor.
- **Bounded retries:** Configure Instructor structured calls with `max_retries=2`. Fail explicitly or route to review rather than silently coercing invalid payloads.

## 4. Human-in-the-Loop Confidence Gate
- **Low-confidence SKU routing:** Any SKU resolution match with confidence `< 0.80` must be routed to `data/review_queue/` for human verification instead of auto-applying catalog or pricing updates.

## 5. Strict Layer Separation
Maintain clean boundaries across layers—do not import UI or API concerns into domain layers, and keep orchestration decoupled:
1. `src/ingestion/` — Document loading, parsing, and normalization of supplier invoices and catalog feeds.
2. `src/extraction/` — LLM-backed structured line-item extraction via Pydantic v2 + Instructor.
3. `src/resolution/` — Hybrid SKU matching (BM25 + ChromaDB vector search) and `< 0.80` review-queue routing.
4. `src/pricing/` — Pure deterministic pricing, margin, and guardrail calculations.
5. `src/api/` — FastAPI HTTP boundary and request/response schemas.
6. `src/ui/` — Streamlit operator interface and review-queue dashboard.

## 6. Testing & CI Discipline
- **Unit tests for every module:** Each package under `src/` must have corresponding unit tests under `tests/`.
- **Mocked LLM fixtures in CI:** Tests running in CI (`.github/workflows/`) must use deterministic mocked LLM fixtures rather than live external LLM API calls or real secrets.
