# Automated E-Commerce Catalog & Pricing Intelligence Agent

![CI](https://github.com/<your-username>/catalog-pricing-agent/actions/workflows/ci.yml/badge.svg)

Production-minded agentic workflow for ingesting supplier invoices, validating structured product records, resolving SKUs against a master catalog via hybrid search (BM25 + CPU ChromaDB), computing deterministic `Decimal` pricing recommendations, and routing low-confidence or new-SKU items to human review.

## Architecture (4 Layers)

1. **Layer 1 — Contracts & Fixtures (`src/ingestion/`, `src/extraction/`):**
   - Deterministic CSV/TXT/PDF invoice parsing (`src/ingestion/parser.py`).
   - Strict Pydantic v2 contracts (`InvoiceLineItem`, `NormalizedProduct`) rejecting negative prices, booleans, and non-numeric currency strings (`src/extraction/schemas.py`).
2. **Layer 2 — Hybrid Entity Resolution (`src/resolution/matcher.py`):**
   - `BM25Okapi` lexical scoring combined with ChromaDB cosine semantic search (`device="cpu"`).
   - Structural attribute guardrails for pack quantity, net weight, and variant/shade agreement.
   - Routes matches `< 0.80` confidence to `NEEDS_REVIEW` (`data/review_queue/`) and `< 0.45` to `NEW_SKU`.
3. **Layer 3 — Deterministic Pricing & LangGraph (`src/pricing/calculator.py`, `src/resolution/workflow.py`):**
   - Pure `decimal.Decimal` pricing math (`ROUND_HALF_UP`) — zero LLM arithmetic.
   - Flags `> 10.00%` cost spikes, `< 15.00%` gross margins, negative margins, and missing MRPs.
   - Stateful LangGraph orchestration (`resolve_sku` → `calculate_pricing` → `flag_anomalies` / `approve`, or `route_to_review_queue`).
4. **Layer 4 — Serving, UI, Docker & CI (`src/api/`, `src/ui/`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`):**
   - FastAPI backend exposing `GET /health`, `POST /api/v1/invoices/process`, and `GET /api/v1/review-queue`.
   - Decoupled Streamlit UI communicating exclusively over HTTP via `httpx` and `API_BASE_URL`.

## Local Setup (Windows PowerShell)

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Activate the virtual environment and install dependencies:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Run the offline test suite:
   ```powershell
   python -m pytest -v tests/
   ```
4. Start the FastAPI backend:
   ```powershell
   uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
   ```
5. Start the Streamlit operator UI (in a second terminal):
   ```powershell
   streamlit run src/ui/app.py
   ```

## Docker & Compose

```powershell
docker build -t catalog-agent .
docker compose up --build
```

`docker-compose.yml` mounts `./data:/app/data` so `data/chroma_db` and `data/review_queue` persist across restarts.
