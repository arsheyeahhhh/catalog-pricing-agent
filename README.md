# Automated E-Commerce Catalog & Pricing Intelligence Agent

Production-minded agentic workflow for ingesting supplier invoices, extracting structured line items, resolving SKUs against a master catalog via hybrid search (BM25 + ChromaDB), and computing deterministic pricing recommendations with human-in-the-loop review for low-confidence matches.

## Architecture (4 Core Layers + Interfaces)

1. **Ingestion (`src/ingestion/`)** — Parses supplier invoices and master catalog inputs into normalized documents.
2. **Extraction (`src/extraction/`)** — Extracts validated line items using Pydantic v2 + Instructor (`max_retries=2`).
3. **Resolution (`src/resolution/`)** — Matches extracted items against the master catalog with hybrid BM25 + ChromaDB retrieval, routing matches below `0.80` confidence to `data/review_queue/`.
4. **Pricing (`src/pricing/`)** — Applies deterministic Python margin, cost, and guardrail calculations (no LLM arithmetic).
5. **Interfaces (`src/api/`, `src/ui/`)** — FastAPI backend service and Streamlit operator/review UI, orchestrated with LangGraph.

## Local Setup (Windows PowerShell)

1. Copy `.env.example` to `.env` and populate your local values:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Activate the local Python virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies and run tests (once package manifests and modules are added).
