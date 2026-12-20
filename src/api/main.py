"""FastAPI HTTP boundary for catalog pricing intelligence, HITL governance, and telemetry."""

from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.analytics.engine import UniversalAnalytics, build_document_analytics
from src.core.compute_telemetry import ComputeTelemetryReport, probe_compute_telemetry
from src.export.analytics_export import (
    ANALYTICS_SUMMARY_COLUMNS,
    BRAND_SUMMARY_COLUMNS,
    CATEGORY_SUMMARY_COLUMNS,
    DOCUMENT_PROFILE_COLUMNS,
    LINE_ITEMS_COLUMNS,
    NUMERIC_SUMMARY_COLUMNS,
    REVIEW_QUEUE_COLUMNS,
    SUPPLIER_SUMMARY_COLUMNS,
    build_analytics_summary_rows,
    build_brand_summary_rows,
    build_category_summary_rows,
    build_document_profile_rows,
    build_line_items_rows,
    build_numeric_summary_rows,
    build_review_queue_rows,
    build_supplier_summary_rows,
    export_to_csv_bytes,
    export_to_xlsx_bytes,
)
from src.extraction.schemas import NormalizedProduct
from src.ingestion.parser import (
    InvoiceParseError,
    SUPPORTED_EXTENSIONS,
    get_max_upload_bytes,
    parse_document_upload,
)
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
    route_to_review_queue,
)
from src.resolution.review_store import (
    ReviewStatus,
    approve_review_item,
    archive_resolved_items,
    collect_audit_log,
    list_review_items,
    reject_review_item,
)
from src.resolution.workflow import WorkflowStatus, run_pricing_workflow

ALLOWED_UPLOAD_MIME_TYPES = {
    "",
    "application/octet-stream",
    "text/csv",
    "application/csv",
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "text/plain",
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/jpg",
}

AUDIT_LOG_COLUMNS = [
    "timestamp",
    "action",
    "item_id",
    "actor",
    "brand",
    "product_name",
    "note",
    "changes",
]


class HealthResponse(BaseModel):
    """Service health, catalog/index counts, queue status breakdown, and hardware telemetry."""

    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
    catalog_count: int = Field(..., ge=0)
    index_count: int = Field(..., ge=0)
    review_queue_count: int = Field(..., ge=0)
    queue_counts: dict[str, int] = Field(
        default_factory=lambda: {"pending": 0, "approved": 0, "rejected": 0, "cataloged": 0}
    )
    compute_telemetry: ComputeTelemetryReport | None = None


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
    """Human-in-the-loop review queue item with lifecycle & audit metadata."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    item_id: str | None = None
    item_key: str | None = None
    status: str = "pending"
    catalog_status: str | None = None
    batch_id: str | None = None
    occurrence_count: int = Field(default=1, ge=1)
    created_at: str | None = None
    updated_at: str | None = None
    last_seen_at: str | None = None
    reviewer: str | None = None
    reviewed_at: str | None = None
    reviewer_note: str | None = None
    reject_reason: str | None = None
    promoted_sku_id: str | None = None
    audit_log: list[dict[str, Any]] = Field(default_factory=list)
    product: dict[str, Any]
    resolution: dict[str, Any]


class ReviewApproveRequest(BaseModel):
    """Payload for approving a review-queue item with optional overrides and promotion."""

    model_config = ConfigDict(extra="forbid")

    brand: str | None = None
    product_name: str | None = None
    variant_or_shade: str | None = None
    unit_cost: str | Decimal | float | None = None
    mrp: str | Decimal | float | None = None
    sku_id: str | None = None
    reviewer: str = "operator"
    reviewer_note: str | None = None
    promote_to_catalog: bool = False


class ReviewRejectRequest(BaseModel):
    """Payload for rejecting a review-queue item with mandatory reason."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(..., min_length=1)
    reviewer: str = "operator"


class BulkReviewActionRequest(BaseModel):
    """Payload for bulk approve/reject operations on selected review-queue IDs."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "reject"]
    item_ids: list[str] = Field(..., min_length=1)
    reviewer: str = "operator"
    note: str | None = None
    promote_to_catalog: bool = False


class BulkReviewActionResponse(BaseModel):
    """Result summary for bulk review actions."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "reject"]
    succeeded: list[str] = Field(default_factory=list)
    failed: list[dict[str, str]] = Field(default_factory=list)
    queue_counts: dict[str, int] = Field(default_factory=dict)


class DeduplicateResponse(BaseModel):
    """Result summary for review-queue deduplication."""

    model_config = ConfigDict(extra="forbid")

    before_count: int = Field(..., ge=0)
    after_count: int = Field(..., ge=0)
    removed_duplicates: int = Field(..., ge=0)


class ReviewQueueResetResponse(BaseModel):
    """Result summary for archiving or clearing review-queue files."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["archive", "clear", "archive_resolved"]
    affected_count: int = Field(..., ge=0)
    archive_path: str | None = None


class InvoiceProcessResponse(BaseModel):
    """Aggregated response returned by POST /api/v1/invoices/process."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    batch_id: str | None = None
    document_type: str = "catalog_invoice"
    parser_stage: str = "known_vendor"
    llm_verification_status: str | None = None
    llm_reconciliation_diff: Decimal | None = None
    parse_status: str = "OK"
    warnings: list[str] = Field(default_factory=list)
    currency: str = "INR"
    catalog_applicability: str = "CATALOG_APPLICABLE"
    analysis_mode: str = "invoice_reconciliation"
    has_time_axis: bool = False
    total_items: int = Field(..., ge=0)
    matched_count: int = Field(..., ge=0)
    approved_count: int = Field(..., ge=0)
    anomaly_flagged_count: int = Field(..., ge=0)
    review_queued_count: int = Field(..., ge=0)
    items: list[ProcessedLineItemResponse] = Field(default_factory=list)
    matched_skus: list[MatchedSKUSummary] = Field(default_factory=list)
    anomalies: list[AnomalySummary] = Field(default_factory=list)
    review_queue_entries: list[ReviewQueueEntry] = Field(default_factory=list)
    analytics: UniversalAnalytics | None = None


class ReviewQueueResponse(BaseModel):
    """Filtered, paginated review-queue response with status breakdown."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(..., ge=0)
    pending_count: int = Field(default=0, ge=0)
    approved_count: int = Field(default=0, ge=0)
    rejected_count: int = Field(default=0, ge=0)
    cataloged_count: int = Field(default=0, ge=0)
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


def _dict_to_review_entry(payload: dict[str, Any], filename: str) -> ReviewQueueEntry:
    item_id = payload.get("item_id") or payload.get("item_key")
    return ReviewQueueEntry(
        filename=filename,
        item_id=item_id,
        item_key=payload.get("item_key") or item_id,
        status=str(payload.get("status") or "pending").lower(),
        catalog_status=payload.get("catalog_status"),
        batch_id=payload.get("batch_id"),
        occurrence_count=int(payload.get("occurrence_count", 1)),
        created_at=payload.get("created_at"),
        updated_at=payload.get("updated_at") or payload.get("created_at"),
        last_seen_at=payload.get("last_seen_at") or payload.get("updated_at") or payload.get("created_at"),
        reviewer=payload.get("reviewer"),
        reviewed_at=payload.get("reviewed_at"),
        reviewer_note=payload.get("reviewer_note"),
        reject_reason=payload.get("reject_reason"),
        promoted_sku_id=payload.get("promoted_sku_id"),
        audit_log=list(payload.get("audit_log") or []),
        product=payload["product"],
        resolution=payload["resolution"],
    )


def _read_review_queue_file(path: Path) -> ReviewQueueEntry:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "product" not in payload or "resolution" not in payload:
        raise ValueError(f"Unexpected review queue JSON structure in {path.name}.")
    return _dict_to_review_entry(payload, path.name)


def _new_batch_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"batch_{stamp}_{uuid.uuid4().hex[:6]}"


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
        version="1.0.0",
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
    application.state.last_analytics = None
    application.state.last_batch_id = None

    def _collect_all_review_entries() -> tuple[list[ReviewQueueEntry], dict[str, int], list[str]]:
        raw_items, counts, corrupted = list_review_items(
            application.state.review_queue_dir,
            status="all",
            limit=10_000,
            offset=0,
        )
        entries = [_dict_to_review_entry(row, str(row["filename"])) for row in raw_items]
        return entries, counts, corrupted

    def _build_health() -> HealthResponse:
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

        _, counts, _ = list_review_items(application.state.review_queue_dir, status="pending", limit=1, offset=0)
        telemetry = probe_compute_telemetry()
        return HealthResponse(
            status="ok",
            catalog_count=catalog_count,
            index_count=index_count,
            review_queue_count=counts["pending"],
            queue_counts=counts,
            compute_telemetry=telemetry,
        )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return _build_health()

    @application.get("/api/v1/health", response_model=HealthResponse)
    def api_health() -> HealthResponse:
        return _build_health()

    @application.post("/api/v1/index/rebuild", response_model=HealthResponse)
    def rebuild_index() -> HealthResponse:
        active_matcher = _get_or_init_matcher(application)
        active_matcher.rebuild_index()
        return _build_health()

    @application.post("/api/v1/invoices/process", response_model=InvoiceProcessResponse)
    async def process_invoice(file: UploadFile = File(...)) -> InvoiceProcessResponse:
        filename = file.filename or "upload"
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail={
                    "error_code": "unsupported_file_type",
                    "message": (
                        f"Unsupported file type '{ext or 'unknown'}'. "
                        "Expected CSV, TXT, PDF, XLSX, XLS, PNG, JPG, or JPEG."
                    ),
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
            parsed_doc = parse_document_upload(filename, content)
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

        products = parsed_doc.products
        queue_dir: Path = application.state.review_queue_dir
        is_telemetry = parsed_doc.analysis_mode == "supply_chain_telemetry"
        active_matcher = (
            _get_or_init_matcher(application)
            if (products and not is_telemetry)
            else application.state.matcher
        )
        batch_id = _new_batch_id()
        pre_applicability: Literal["CATALOG_APPLICABLE", "CATALOG_NOT_APPLICABLE"] = (
            "CATALOG_NOT_APPLICABLE"
            if is_telemetry
            else (
                "CATALOG_APPLICABLE"
                if parsed_doc.document_type in {"catalog_invoice", "order_summary"} or parsed_doc.is_catalog_like
                else "CATALOG_NOT_APPLICABLE"
            )
        )

        items: list[ProcessedLineItemResponse] = []
        matched_skus: list[MatchedSKUSummary] = []
        anomalies: list[AnomalySummary] = []
        review_entries: list[ReviewQueueEntry] = []

        matched_count = 0
        approved_count = 0
        anomaly_flagged_count = 0
        review_queued_count = 0

        force_llm_unverified = (
            parsed_doc.parser_stage == "llm_fallback"
            and parsed_doc.llm_verification_status == "LLM_UNVERIFIED"
        )

        for raw_product in products:
            product = (
                raw_product
                if raw_product.catalog_applicability is not None
                else raw_product.model_copy(update={"catalog_applicability": pre_applicability})
            )
            if is_telemetry:
                resolution = ResolutionResult(
                    decision="NOT_APPLICABLE",
                    confidence=0.0,
                    best_match=None,
                    candidates=[],
                    review_reasons=["supply_chain_telemetry_analytics_only"],
                )
                pricing = None
                final_status: WorkflowStatus = "ANALYTICS_ONLY"
                review_path_str: str | None = None
            elif force_llm_unverified:
                unverified_reasons = ["llm_unverified"]
                if parsed_doc.llm_reconciliation_diff is not None:
                    unverified_reasons.append(
                        f"reconciliation_diff:{format(parsed_doc.llm_reconciliation_diff, 'f')}"
                    )
                extra_reason = product.source_identifiers.get("llm_verification_reason")
                if extra_reason and extra_reason not in unverified_reasons:
                    unverified_reasons.append(extra_reason)
                resolution = ResolutionResult(
                    decision="NEEDS_REVIEW",
                    confidence=0.0,
                    best_match=None,
                    candidates=[],
                    review_reasons=unverified_reasons,
                )
                pricing = None
                final_status = "REVIEW_QUEUED"
                queued_path_obj = route_to_review_queue(
                    resolution,
                    product,
                    queue_dir=queue_dir,
                    batch_id=batch_id,
                    catalog_status="LLM_UNVERIFIED",
                )
                review_path_str = str(queued_path_obj) if queued_path_obj is not None else None
            else:
                assert active_matcher is not None
                state = run_pricing_workflow(
                    product,
                    matcher=active_matcher,
                    review_queue_dir=queue_dir,
                    batch_id=batch_id,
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

        universal_analytics = build_document_analytics(parsed_doc, items)
        application.state.last_processed_items = items
        application.state.last_analytics = universal_analytics
        application.state.last_batch_id = batch_id

        return InvoiceProcessResponse(
            filename=filename,
            batch_id=batch_id,
            document_type=parsed_doc.document_type,
            parser_stage=parsed_doc.parser_stage,
            llm_verification_status=parsed_doc.llm_verification_status,
            llm_reconciliation_diff=parsed_doc.llm_reconciliation_diff,
            parse_status=parsed_doc.parse_status,
            warnings=parsed_doc.warnings,
            currency=parsed_doc.currency,
            catalog_applicability=universal_analytics.profile.catalog_applicability,
            analysis_mode=universal_analytics.profile.analysis_mode,
            has_time_axis=universal_analytics.profile.has_time_axis,
            total_items=len(items),
            matched_count=matched_count,
            approved_count=approved_count,
            anomaly_flagged_count=anomaly_flagged_count,
            review_queued_count=review_queued_count,
            items=items,
            matched_skus=matched_skus,
            anomalies=anomalies,
            review_queue_entries=review_entries,
            analytics=universal_analytics,
        )

    @application.get("/api/v1/review-queue", response_model=ReviewQueueResponse)
    def list_review_queue(
        status: ReviewStatus = Query(default="pending"),
        catalog_status: str | None = Query(default=None),
        batch_id: str | None = Query(default=None),
        q: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> ReviewQueueResponse:
        page_rows, counts, corrupted = list_review_items(
            application.state.review_queue_dir,
            status=status,
            catalog_status=catalog_status,
            batch_id=batch_id,
            q=q,
            limit=limit,
            offset=offset,
        )
        entries = [_dict_to_review_entry(row, str(row["filename"])) for row in page_rows]
        return ReviewQueueResponse(
            count=len(entries),
            pending_count=counts["pending"],
            approved_count=counts["approved"],
            rejected_count=counts["rejected"],
            cataloged_count=counts["cataloged"],
            items=entries,
            corrupted_files=corrupted,
        )

    @application.post("/api/v1/review-queue/{item_id}/approve", response_model=ReviewQueueEntry)
    def approve_item(item_id: str, body: ReviewApproveRequest) -> ReviewQueueEntry:
        overrides = {
            k: v
            for k, v in {
                "brand": body.brand,
                "product_name": body.product_name,
                "variant_or_shade": body.variant_or_shade,
                "unit_cost": body.unit_cost,
                "mrp": body.mrp,
                "sku_id": body.sku_id,
            }.items()
            if v is not None
        }
        active_matcher = _get_or_init_matcher(application) if body.promote_to_catalog else application.state.matcher
        try:
            updated = approve_review_item(
                application.state.review_queue_dir,
                item_id,
                overrides=overrides,
                reviewer=body.reviewer,
                reviewer_note=body.reviewer_note,
                promote_to_catalog=body.promote_to_catalog,
                matcher=active_matcher,
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail={"error_code": "review_item_not_found", "message": str(exc)},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error_code": "invalid_override", "message": str(exc)},
            ) from exc
        return _dict_to_review_entry(updated, str(updated["filename"]))

    @application.post("/api/v1/review-queue/{item_id}/reject", response_model=ReviewQueueEntry)
    def reject_item(item_id: str, body: ReviewRejectRequest) -> ReviewQueueEntry:
        try:
            updated = reject_review_item(
                application.state.review_queue_dir,
                item_id,
                reason=body.reason,
                reviewer=body.reviewer,
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail={"error_code": "review_item_not_found", "message": str(exc)},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error_code": "invalid_reject_reason", "message": str(exc)},
            ) from exc
        return _dict_to_review_entry(updated, str(updated["filename"]))

    @application.post("/api/v1/review-queue/bulk-action", response_model=BulkReviewActionResponse)
    def bulk_review_action(body: BulkReviewActionRequest) -> BulkReviewActionResponse:
        if body.action == "reject" and not (body.note or "").strip():
            raise HTTPException(
                status_code=422,
                detail={"error_code": "invalid_reject_reason", "message": "Rejection reason is required."},
            )
        active_matcher = (
            _get_or_init_matcher(application)
            if (body.action == "approve" and body.promote_to_catalog)
            else application.state.matcher
        )
        succeeded: list[str] = []
        failed: list[dict[str, str]] = []
        for item_id in body.item_ids:
            try:
                if body.action == "approve":
                    approve_review_item(
                        application.state.review_queue_dir,
                        item_id,
                        reviewer=body.reviewer,
                        reviewer_note=body.note,
                        promote_to_catalog=body.promote_to_catalog,
                        matcher=active_matcher,
                    )
                else:
                    reject_review_item(
                        application.state.review_queue_dir,
                        item_id,
                        reason=str(body.note),
                        reviewer=body.reviewer,
                    )
                succeeded.append(item_id)
            except (FileNotFoundError, ValueError) as exc:
                failed.append({"item_id": item_id, "error": str(exc)})

        _, counts, _ = list_review_items(application.state.review_queue_dir, status="pending", limit=1, offset=0)
        return BulkReviewActionResponse(
            action=body.action,
            succeeded=succeeded,
            failed=failed,
            queue_counts=counts,
        )

    @application.post("/api/v1/review-queue/archive-resolved", response_model=ReviewQueueResetResponse)
    def archive_resolved(confirm: bool = Query(default=False)) -> ReviewQueueResetResponse:
        if not confirm:
            raise HTTPException(
                status_code=400,
                detail={
                    "error_code": "confirmation_required",
                    "message": "Pass confirm=true to archive resolved review-queue items.",
                },
            )
        summary = archive_resolved_items(application.state.review_queue_dir)
        return ReviewQueueResetResponse(mode="archive_resolved", **summary)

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

    @application.get("/api/v1/audit-log")
    def get_audit_log(format: Literal["json", "csv"] = Query(default="json")) -> Response:
        events = collect_audit_log(application.state.review_queue_dir)
        if format == "csv":
            csv_rows = [
                {
                    "timestamp": e.get("timestamp"),
                    "action": e.get("action"),
                    "item_id": e.get("item_id"),
                    "actor": e.get("actor"),
                    "brand": e.get("brand"),
                    "product_name": e.get("product_name"),
                    "note": e.get("note"),
                    "changes": json.dumps(e.get("changes") or {}, ensure_ascii=False),
                }
                for e in events
            ]
            csv_bytes = export_to_csv_bytes(csv_rows, columns=AUDIT_LOG_COLUMNS)
            return Response(
                content=csv_bytes,
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="audit_log.csv"'},
            )
        return Response(
            content=json.dumps({"count": len(events), "events": events}, ensure_ascii=False),
            media_type="application/json",
        )

    @application.get("/api/v1/exports/csv")
    def export_csv(
        scope: Literal[
            "line_items",
            "analytics_summary",
            "brand_summary",
            "entity_summary",
            "category_summary",
            "supplier_summary",
            "review_queue",
            "document_profile",
            "numeric_summary",
        ] = Query(default="line_items"),
    ) -> Response:
        queue_entries, _, _ = _collect_all_review_entries()
        processed_items = application.state.last_processed_items
        analytics = application.state.last_analytics
        last_batch_id = application.state.last_batch_id
        catalog_applicability = (
            analytics.profile.catalog_applicability if analytics is not None else "CATALOG_APPLICABLE"
        )

        if scope == "analytics_summary":
            rows = build_analytics_summary_rows(processed_items, queue_entries, batch_id=last_batch_id)
            columns = ANALYTICS_SUMMARY_COLUMNS
            out_name = "analytics_summary.csv"
        elif scope in {"brand_summary", "entity_summary"}:
            rows = build_brand_summary_rows(processed_items)
            columns = BRAND_SUMMARY_COLUMNS
            out_name = f"{scope}.csv"
        elif scope == "category_summary":
            rows = build_category_summary_rows(analytics)
            columns = CATEGORY_SUMMARY_COLUMNS
            out_name = "category_summary.csv"
        elif scope == "supplier_summary":
            rows = build_supplier_summary_rows(analytics)
            columns = SUPPLIER_SUMMARY_COLUMNS
            out_name = "supplier_summary.csv"
        elif scope == "review_queue":
            rows = build_review_queue_rows(
                queue_entries,
                catalog_applicability=catalog_applicability,
            )
            columns = REVIEW_QUEUE_COLUMNS
            out_name = "review_queue.csv"
        elif scope == "document_profile":
            rows = build_document_profile_rows(analytics)
            columns = DOCUMENT_PROFILE_COLUMNS
            out_name = "document_profile.csv"
        elif scope == "numeric_summary":
            rows = build_numeric_summary_rows(analytics)
            columns = NUMERIC_SUMMARY_COLUMNS
            out_name = "numeric_summary.csv"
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
        queue_entries, _, _ = _collect_all_review_entries()
        xlsx_bytes = export_to_xlsx_bytes(
            application.state.last_processed_items,
            queue_entries,
            universal_analytics=application.state.last_analytics,
            batch_id=application.state.last_batch_id,
        )
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="catalog_analytics.xlsx"'},
        )

    @application.post("/api/v1/exports/xlsx")
    def export_xlsx_from_payload(payload: InvoiceProcessResponse) -> Response:
        queue_entries, _, _ = _collect_all_review_entries()
        xlsx_bytes = export_to_xlsx_bytes(
            payload.items,
            queue_entries,
            universal_analytics=payload.analytics,
            batch_id=payload.batch_id or application.state.last_batch_id,
        )
        return Response(
            content=xlsx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="catalog_analytics.xlsx"'},
        )

    return application


app = create_app()

__all__ = [
    "AnomalySummary",
    "BulkReviewActionRequest",
    "BulkReviewActionResponse",
    "DeduplicateResponse",
    "HealthResponse",
    "InvoiceProcessResponse",
    "MatchedSKUSummary",
    "ProcessedLineItemResponse",
    "ReviewApproveRequest",
    "ReviewQueueEntry",
    "ReviewQueueResetResponse",
    "ReviewQueueResponse",
    "ReviewRejectRequest",
    "app",
    "create_app",
]
