"""FastAPI HTTP boundary for catalog pricing intelligence and review-queue access."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.export.analytics_export import (
    ANALYTICS_SUMMARY_COLUMNS,
    BRAND_SUMMARY_COLUMNS,
    LINE_ITEMS_COLUMNS,
    REVIEW_QUEUE_COLUMNS,
    build_analytics_summary_rows,
    build_brand_summary_rows,
    build_line_items_rows,
    build_review_queue_rows,
    export_to_csv_bytes,
    export_to_xlsx_bytes,
)
from src.extraction.schemas import NormalizedProduct
from src.ingestion.parser import (
    InvoiceParseError,
    SUPPORTED_EXTENSIONS,
    get_max_upload_bytes,
    parse_invoice_upload,
)

ALLOWED_UPLOAD_MIME_TYPES = {
    "",
    "application/octet-stream",
    "text/csv",
    "application/csv",
    "application/vnd.ms-excel",
    "text/plain",
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/jpg",
}
from src.pricing.calculator import AnomalyFlag, PricingResult
from src.resolution.matcher import (
    DEFAULT_CATALOG_PATH,
    DEFAULT_CHROMA_DIR,
    DEFAULT_REVIEW_QUEUE_DIR,
    HybridSKUMatcher,
    ResolutionResult,
    clear_or_archive_review_queue,
    deduplicate_review_queue,
    load_master_catalog,
)
from src.resolution.workflow import WorkflowStatus, run_pricing_workflow


class HealthResponse(BaseModel):
    """Service health and catalog/index counts."""

    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
    catalog_count: int = Field(..., ge=0)
    index_count: int = Field(..., ge=0)
    review_queue_count: int = Field(..., ge=0)


class ProcessedLineItemResponse(BaseModel):
    """Full workflow output for one parsed invoice line item."""

    model_config = ConfigDict(extra="forbid")

    product: NormalizedProduct
    resolution: ResolutionResult
    pricing: PricingResult | None = None
    final_status: WorkflowStatus
    review_queue_path: str | None = None


class MatchedSKUSummary(BaseModel):
    """Compact summary for matched SKUs."""

    model_config = ConfigDict(extra="forbid")

    sku_id: str
    brand: str
    product_name: str
    variant_or_shade: str | None = None
    confidence: float
    effective_unit_cost: Decimal | None = None
    gross_margin_pct: Decimal | None = None
    final_status: WorkflowStatus


class AnomalySummary(BaseModel):
    """Compact summary for flagged pricing anomalies."""

    model_config = ConfigDict(extra="forbid")

    sku_id: str
    product_name: str
    anomaly_flags: list[AnomalyFlag]
    effective_unit_cost: Decimal
    cost_change_pct: Decimal | None = None
    gross_margin_pct: Decimal | None = None


class ReviewQueueEntry(BaseModel):
    """Pending human-in-the-loop review queue item."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    item_key: str | None = None
    occurrence_count: int = Field(default=1, ge=1)
    created_at: str | None = None
    updated_at: str | None = None
    product: dict[str, Any]
    resolution: dict[str, Any]


class DeduplicateResponse(BaseModel):
    """Result summary for review-queue deduplication."""

    model_config = ConfigDict(extra="forbid")

    before_count: int = Field(..., ge=0)
    after_count: int = Field(..., ge=0)
    removed_duplicates: int = Field(..., ge=0)


class ReviewQueueResetResponse(BaseModel):
    """Result summary for archiving or clearing stale review-queue files."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["archive", "clear"]
    affected_count: int = Field(..., ge=0)
    archive_path: str | None = None


class InvoiceProcessResponse(BaseModel):
    """Aggregated response returned by POST /api/v1/invoices/process."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    total_items: int = Field(..., ge=0)
    matched_count: int = Field(..., ge=0)
    approved_count: int = Field(..., ge=0)
    anomaly_flagged_count: int = Field(..., ge=0)
    review_queued_count: int = Field(..., ge=0)
    items: list[ProcessedLineItemResponse] = Field(default_factory=list)
    matched_skus: list[MatchedSKUSummary] = Field(default_factory=list)
    anomalies: list[AnomalySummary] = Field(default_factory=list)
    review_queue_entries: list[ReviewQueueEntry] = Field(default_factory=list)


class ReviewQueueResponse(BaseModel):
    """Pending items stored in data/review_queue/."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(..., ge=0)
    items: list[ReviewQueueEntry] = Field(default_factory=list)
    corrupted_files: list[str] = Field(default_factory=list)


def _get_or_init_matcher(app: FastAPI) -> HybridSKUMatcher:
    matcher: HybridSKUMatcher | None = app.state.matcher
    if matcher is None:
        matcher = HybridSKUMatcher(
            catalog_path=app.state.catalog_path,
            chroma_dir=app.state.chroma_dir,
        )
        app.state.matcher = matcher
    return matcher


def _count_review_queue_files(review_queue_dir: Path) -> int:
    if not review_queue_dir.exists():
        return 0
    return sum(1 for path in review_queue_dir.glob("*.json") if path.is_file())


def _read_review_queue_file(path: Path) -> ReviewQueueEntry:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "product" not in payload or "resolution" not in payload:
        raise ValueError(f"Unexpected review queue JSON structure in {path.name}.")
    return ReviewQueueEntry(
        filename=path.name,
        item_key=payload.get("item_key"),
        occurrence_count=int(payload.get("occurrence_count", 1)),
        created_at=payload.get("created_at"),
        updated_at=payload.get("updated_at"),
        product=payload["product"],
        resolution=payload["resolution"],
    )


def create_app(
    *,
    matcher: HybridSKUMatcher | None = None,
    catalog_path: Path | str | None = None,
    chroma_dir: Path | str | None = None,
    review_queue_dir: Path | str | None = None,
    auto_hydrate: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if application.state.matcher is None and application.state.auto_hydrate:
            if application.state.catalog_path.exists():
                _get_or_init_matcher(application)
        yield

    application = FastAPI(
        title="Automated E-Commerce Catalog & Pricing Intelligence Agent",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.state.matcher = matcher
    application.state.auto_hydrate = auto_hydrate
    application.state.catalog_path = Path(
        catalog_path or os.getenv("MASTER_CATALOG_PATH", str(DEFAULT_CATALOG_PATH))
    )
    application.state.chroma_dir = Path(
        chroma_dir or os.getenv("CHROMA_PERSIST_DIR", str(DEFAULT_CHROMA_DIR))
    )
    application.state.review_queue_dir = Path(
        review_queue_dir or os.getenv("REVIEW_QUEUE_DIR", str(DEFAULT_REVIEW_QUEUE_DIR))
    )
    application.state.last_processed_items = []

    def _collect_review_queue_entries() -> tuple[list[ReviewQueueEntry], list[str]]:
        queue_dir: Path = application.state.review_queue_dir
        if not queue_dir.exists():
            return [], []

        json_files = sorted(queue_dir.glob("*.json"), key=lambda p: p.name, reverse=True)
        entries: list[ReviewQueueEntry] = []
        corrupted: list[str] = []
        for path in json_files:
            try:
                entries.append(_read_review_queue_file(path))
            except (OSError, json.JSONDecodeError, ValueError):
                corrupted.append(path.name)
        return entries, corrupted

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        active_matcher: HybridSKUMatcher | None = application.state.matcher
        if active_matcher is None and application.state.auto_hydrate and application.state.catalog_path.exists():
            active_matcher = _get_or_init_matcher(application)

        if active_matcher is not None:
            catalog_count = len(active_matcher.catalog)
            index_count = int(active_matcher._collection.count())
        else:
            catalog_count = (
                len(load_master_catalog(application.state.catalog_path))
                if application.state.catalog_path.exists()
                else 0
            )
            index_count = 0

        return HealthResponse(
            status="ok",
            catalog_count=catalog_count,
            index_count=index_count,
            review_queue_count=_count_review_queue_files(application.state.review_queue_dir),
        )

    @application.post("/api/v1/index/rebuild", response_model=HealthResponse)
    def rebuild_index() -> HealthResponse:
        active_matcher = _get_or_init_matcher(application)
        index_count = active_matcher.rebuild_index()
        return HealthResponse(
            status="ok",
            catalog_count=len(active_matcher.catalog),
            index_count=index_count,
            review_queue_count=_count_review_queue_files(application.state.review_queue_dir),
        )

    @application.post("/api/v1/invoices/process", response_model=InvoiceProcessResponse)
    async def process_invoice(file: UploadFile = File(...)) -> InvoiceProcessResponse:
        filename = file.filename or "upload"
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail={
                    "error_code": "unsupported_file_type",
                    "message": f"Unsupported file type '{ext or 'unknown'}'. Expected CSV, TXT, PDF, PNG, JPG, or JPEG.",
                },
            )

        content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
        if content_type not in ALLOWED_UPLOAD_MIME_TYPES:
            raise HTTPException(
                status_code=400,
                detail={
                    "error_code": "unsupported_mime_type",
                    "message": f"Unsupported MIME type '{content_type}'.",
                },
            )

        content = await file.read()
        if not content:
            raise HTTPException(
                status_code=400,
                detail={"error_code": "empty_file", "message": "Uploaded invoice file is empty."},
            )
        max_bytes = get_max_upload_bytes()
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail={
                    "error_code": "file_too_large",
                    "message": f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes.",
                },
            )

        try:
            products = parse_invoice_upload(filename, content)
        except InvoiceParseError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error_code": exc.error_code, "message": str(exc)},
            ) from exc
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error_code": "validation_error", "message": str(exc)},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error_code": "parse_error", "message": str(exc)},
            ) from exc

        active_matcher = _get_or_init_matcher(application)
        queue_dir: Path = application.state.review_queue_dir

        items: list[ProcessedLineItemResponse] = []
        matched_skus: list[MatchedSKUSummary] = []
        anomalies: list[AnomalySummary] = []
        review_entries: list[ReviewQueueEntry] = []

        matched_count = 0
        approved_count = 0
        anomaly_flagged_count = 0
        review_queued_count = 0

        for product in products:
            state = run_pricing_workflow(
                product,
                matcher=active_matcher,
                review_queue_dir=queue_dir,
            )
            resolution = state["resolution"]
            pricing = state["pricing"]
            final_status = state["final_status"]
            review_path_str = state["review_queue_path"]

            if resolution is None or final_status is None:
                raise HTTPException(status_code=500, detail="Workflow returned incomplete state.")

            items.append(
                ProcessedLineItemResponse(
                    product=product,
                    resolution=resolution,
                    pricing=pricing,
                    final_status=final_status,
                    review_queue_path=review_path_str,
                )
            )

            if resolution.decision == "MATCH" and resolution.best_match is not None:
                matched_count += 1
                matched_skus.append(
                    MatchedSKUSummary(
                        sku_id=resolution.best_match.sku_id,
                        brand=resolution.best_match.brand,
                        product_name=resolution.best_match.product_name,
                        variant_or_shade=resolution.best_match.variant_or_shade,
                        confidence=resolution.confidence,
                        effective_unit_cost=pricing.effective_unit_cost if pricing else None,
                        gross_margin_pct=pricing.gross_margin_pct if pricing else None,
                        final_status=final_status,
                    )
                )

            if final_status == "APPROVED":
                approved_count += 1
            elif final_status == "ANOMALY_FLAGGED":
                anomaly_flagged_count += 1
                if pricing is not None:
                    anomalies.append(
                        AnomalySummary(
                            sku_id=pricing.sku_id,
                            product_name=product.product_name,
                            anomaly_flags=pricing.anomaly_flags,
                            effective_unit_cost=pricing.effective_unit_cost,
                            cost_change_pct=pricing.cost_change_pct,
                            gross_margin_pct=pricing.gross_margin_pct,
                        )
                    )
            elif final_status == "REVIEW_QUEUED":
                review_queued_count += 1
                if review_path_str is not None:
                    queued_path = Path(review_path_str)
                    if queued_path.exists():
                        review_entries.append(_read_review_queue_file(queued_path))

        application.state.last_processed_items = items

        return InvoiceProcessResponse(
            filename=filename,
            total_items=len(items),
            matched_count=matched_count,
            approved_count=approved_count,
            anomaly_flagged_count=anomaly_flagged_count,
            review_queued_count=review_queued_count,
            items=items,
            matched_skus=matched_skus,
            anomalies=anomalies,
            review_queue_entries=review_entries,
        )

    @application.get("/api/v1/review-queue", response_model=ReviewQueueResponse)
    def list_review_queue() -> ReviewQueueResponse:
        items, corrupted = _collect_review_queue_entries()
        return ReviewQueueResponse(
            count=len(items),
            items=items,
            corrupted_files=corrupted,
        )

    @application.post("/api/v1/review-queue/deduplicate", response_model=DeduplicateResponse)
    def dedup_review_queue() -> DeduplicateResponse:
        summary = deduplicate_review_queue(application.state.review_queue_dir)
        return DeduplicateResponse(**summary)

    @application.delete("/api/v1/review-queue", response_model=ReviewQueueResetResponse)
    def reset_review_queue(
        mode: Literal["archive", "clear"] = Query(default="archive"),
    ) -> ReviewQueueResetResponse:
        summary = clear_or_archive_review_queue(application.state.review_queue_dir, mode=mode)
        return ReviewQueueResetResponse(**summary)

    @application.get("/api/v1/exports/csv")
    def export_csv(
        scope: Literal["line_items", "analytics_summary", "brand_summary", "review_queue"] = Query(
            default="line_items"
        ),
    ) -> Response:
        queue_entries, _ = _collect_review_queue_entries()
        processed_items = application.state.last_processed_items

        if scope == "analytics_summary":
            rows = build_analytics_summary_rows(processed_items, queue_entries)
            columns = ANALYTICS_SUMMARY_COLUMNS
            out_name = "analytics_summary.csv"
        elif scope == "brand_summary":
            rows = build_brand_summary_rows(processed_items)
            columns = BRAND_SUMMARY_COLUMNS
            out_name = "brand_summary.csv"
        elif scope == "review_queue":
            rows = build_review_queue_rows(queue_entries)
            columns = REVIEW_QUEUE_COLUMNS
            out_name = "review_queue.csv"
        else:
            rows = build_line_items_rows(processed_items)
            columns = LINE_ITEMS_COLUMNS
            out_name = "line_items.csv"

        csv_bytes = export_to_csv_bytes(rows, columns=columns)
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
        )

    @application.get("/api/v1/exports/xlsx")
    def export_xlsx() -> Response:
        queue_entries, _ = _collect_review_queue_entries()
        xlsx_bytes = export_to_xlsx_bytes(application.state.last_processed_items, queue_entries)
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="catalog_analytics.xlsx"'},
        )

    @application.post("/api/v1/exports/xlsx")
    def export_xlsx_from_payload(payload: InvoiceProcessResponse) -> Response:
        queue_entries, _ = _collect_review_queue_entries()
        xlsx_bytes = export_to_xlsx_bytes(payload.items, queue_entries)
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="catalog_analytics.xlsx"'},
        )

    return application


app = create_app()

__all__ = [
    "AnomalySummary",
    "DeduplicateResponse",
    "HealthResponse",
    "InvoiceProcessResponse",
    "MatchedSKUSummary",
    "ProcessedLineItemResponse",
    "ReviewQueueEntry",
    "ReviewQueueResetResponse",
    "ReviewQueueResponse",
    "app",
    "create_app",
]
