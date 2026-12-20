"""Persistent human-in-the-loop review governance, audit log, and catalog promotion helpers."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from src.resolution.matcher import (
    CatalogRecord,
    DEFAULT_REVIEW_QUEUE_DIR,
    HybridSKUMatcher,
    compute_review_item_key,
)

ReviewStatus = Literal["pending", "approved", "rejected", "all"]
_PARSE_ERROR_REASONS = {
    "handwritten_requires_review",
    "low_ocr_confidence",
    "parse_error",
    "ocr_failed",
    "unparseable_invoice",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _infer_catalog_status(payload: dict[str, Any]) -> str:
    explicit = payload.get("catalog_status")
    if explicit:
        return str(explicit)
    product = payload.get("product") or {}
    resolution = payload.get("resolution") or {}
    reasons = {str(r).strip().lower() for r in (resolution.get("review_reasons") or []) if r}
    if (
        not str(product.get("brand") or "").strip()
        or not str(product.get("product_name") or "").strip()
        or (reasons & _PARSE_ERROR_REASONS)
    ):
        return "PARSE_ERROR"
    if (
        product.get("catalog_applicability") == "CATALOG_NOT_APPLICABLE"
        or str(product.get("source_modality") or "") in {"generic_bill"}
    ):
        return "CATALOG_NOT_APPLICABLE"
    return "CATALOG_GAP"


def _find_review_file(queue_dir: Path, item_id: str) -> tuple[Path, dict[str, Any]]:
    if not queue_dir.exists():
        raise FileNotFoundError(f"Review item '{item_id}' not found.")

    for path in sorted(queue_dir.glob("*.json")):
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or "product" not in payload or "resolution" not in payload:
            continue
        key = str(payload.get("item_id") or payload.get("item_key") or compute_review_item_key(payload["product"]))
        if key == item_id or path.stem == item_id or path.name == item_id:
            payload["item_id"] = key
            payload["item_key"] = key
            return path, payload
    raise FileNotFoundError(f"Review item '{item_id}' not found.")


def _generate_sku_id(brand: str, product_name: str, variant: str | None, item_id: str) -> str:
    parts = [brand[:4], product_name[:8], (variant or "")[:4]]
    slug = re.sub(r"[^A-Z0-9]+", "-", "-".join(p.upper() for p in parts if p)).strip("-")
    suffix = item_id[:6].upper()
    return f"SKU-{slug or 'ITEM'}-{suffix}"


def _parse_override_decimal(value: Any, *, field_name: str, allow_zero: bool) -> Decimal:
    try:
        dec = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid Decimal value for {field_name}: '{value}'.") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite.")
    if allow_zero and dec < Decimal("0"):
        raise ValueError(f"{field_name} cannot be negative.")
    if not allow_zero and dec <= Decimal("0"):
        raise ValueError(f"{field_name} must be greater than zero.")
    return dec.quantize(Decimal("0.01"))


def list_review_items(
    queue_dir: Path | str = DEFAULT_REVIEW_QUEUE_DIR,
    *,
    status: ReviewStatus = "pending",
    catalog_status: str | None = None,
    batch_id: str | None = None,
    q: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    """List review-queue entries with filtering, pagination, and status counts."""
    target_dir = Path(queue_dir)
    counts = {"pending": 0, "approved": 0, "rejected": 0, "cataloged": 0}
    if not target_dir.exists():
        return [], counts, []

    json_files = sorted(
        (p for p in target_dir.glob("*.json") if p.is_file()),
        key=lambda p: p.name,
        reverse=True,
    )
    all_entries: list[dict[str, Any]] = []
    corrupted: list[str] = []

    for path in json_files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or "product" not in payload or "resolution" not in payload:
                raise ValueError("Invalid review queue JSON structure.")
        except (OSError, json.JSONDecodeError, ValueError):
            corrupted.append(path.name)
            continue

        item_status = str(payload.get("status") or "pending").lower()
        if item_status not in {"pending", "approved", "rejected"}:
            item_status = "pending"
        counts[item_status] += 1
        if payload.get("promoted_sku_id"):
            counts["cataloged"] += 1

        item_id = str(payload.get("item_id") or payload.get("item_key") or compute_review_item_key(payload["product"]))
        cat_status = _infer_catalog_status(payload)
        entry = {
            "filename": path.name,
            "item_id": item_id,
            "item_key": item_id,
            "status": item_status,
            "catalog_status": cat_status,
            "batch_id": payload.get("batch_id"),
            "occurrence_count": int(payload.get("occurrence_count", 1)),
            "created_at": payload.get("created_at"),
            "updated_at": payload.get("updated_at") or payload.get("created_at"),
            "last_seen_at": payload.get("last_seen_at") or payload.get("updated_at") or payload.get("created_at"),
            "reviewer": payload.get("reviewer"),
            "reviewed_at": payload.get("reviewed_at"),
            "reviewer_note": payload.get("reviewer_note"),
            "reject_reason": payload.get("reject_reason"),
            "promoted_sku_id": payload.get("promoted_sku_id"),
            "audit_log": payload.get("audit_log") or [],
            "product": payload["product"],
            "resolution": payload["resolution"],
        }
        all_entries.append(entry)

    filtered: list[dict[str, Any]] = []
    search_lower = (q or "").strip().lower()
    for entry in all_entries:
        if status != "all" and entry["status"] != status:
            continue
        if catalog_status and entry["catalog_status"] != catalog_status:
            continue
        if batch_id and str(entry.get("batch_id") or "") != batch_id:
            continue
        if search_lower:
            prod = entry["product"]
            haystack = " ".join(
                str(prod.get(k) or "") for k in ("brand", "product_name", "variant_or_shade", "raw_product_name")
            ).lower()
            if search_lower not in haystack and search_lower not in entry["item_id"].lower():
                continue
        filtered.append(entry)

    page = filtered[offset : offset + max(1, limit)]
    return page, counts, corrupted


def approve_review_item(
    queue_dir: Path | str,
    item_id: str,
    *,
    overrides: dict[str, Any] | None = None,
    reviewer: str = "operator",
    reviewer_note: str | None = None,
    promote_to_catalog: bool = False,
    matcher: HybridSKUMatcher | None = None,
) -> dict[str, Any]:
    """Approve a review-queue item with optional field overrides and catalog promotion."""
    target_dir = Path(queue_dir)
    path, payload = _find_review_file(target_dir, item_id)
    now_iso = _now_iso()
    product = dict(payload["product"])
    applied_changes: dict[str, Any] = {}

    if overrides:
        for str_field in ("brand", "product_name", "variant_or_shade"):
            if str_field in overrides and overrides[str_field] is not None:
                val = str(overrides[str_field]).strip()
                if str_field == "variant_or_shade":
                    product[str_field] = val or None
                elif val:
                    product[str_field] = val
                applied_changes[str_field] = product[str_field]

        if "unit_cost" in overrides and overrides["unit_cost"] is not None:
            dec_cost = _parse_override_decimal(overrides["unit_cost"], field_name="unit_cost", allow_zero=True)
            product["unit_cost"] = format(dec_cost, "f")
            applied_changes["unit_cost"] = product["unit_cost"]

        if "mrp" in overrides and overrides["mrp"] not in (None, ""):
            dec_mrp = _parse_override_decimal(overrides["mrp"], field_name="mrp", allow_zero=False)
            product["mrp"] = format(dec_mrp, "f")
            applied_changes["mrp"] = product["mrp"]

    promoted_sku_id: str | None = payload.get("promoted_sku_id")
    if promote_to_catalog:
        if matcher is None:
            raise ValueError("Cannot promote SKU to catalog without an active matcher.")
        sku_id = str((overrides or {}).get("sku_id") or "").strip() or _generate_sku_id(
            str(product.get("brand") or ""),
            str(product.get("product_name") or ""),
            product.get("variant_or_shade"),
            payload["item_id"],
        )
        baseline_cost = _parse_override_decimal(
            product.get("unit_cost") or "0.00",
            field_name="unit_cost",
            allow_zero=True,
        )
        mrp_val = (
            _parse_override_decimal(product["mrp"], field_name="mrp", allow_zero=False)
            if product.get("mrp") not in (None, "")
            else max(baseline_cost, Decimal("1.00"))
        )
        net_wt = Decimal(str(product.get("net_weight_value") or "1"))
        if net_wt <= Decimal("0"):
            net_wt = Decimal("1")
        record = CatalogRecord(
            sku_id=sku_id,
            brand=str(product.get("brand") or "Unknown"),
            product_name=str(product.get("product_name") or "Unknown"),
            variant_or_shade=product.get("variant_or_shade") or None,
            category="Promoted from Review",
            net_weight_value=net_wt,
            net_weight_unit=str(product.get("net_weight_unit") or "pcs"),  # type: ignore[arg-type]
            pack_quantity=int(product.get("pack_quantity") or 1),
            mrp=mrp_val,
            baseline_cost=baseline_cost,
            currency="INR",
        )
        matcher.upsert_catalog_record(record)
        promoted_sku_id = sku_id
        applied_changes["promoted_sku_id"] = sku_id

    audit_log = list(payload.get("audit_log") or [])
    audit_log.append(
        {
            "action": "approve_and_promote" if promote_to_catalog else "approve",
            "item_id": payload["item_id"],
            "actor": reviewer.strip() or "operator",
            "timestamp": now_iso,
            "note": reviewer_note,
            "changes": applied_changes,
        }
    )

    payload.update(
        {
            "status": "approved",
            "updated_at": now_iso,
            "reviewed_at": now_iso,
            "reviewer": reviewer.strip() or "operator",
            "reviewer_note": reviewer_note,
            "promoted_sku_id": promoted_sku_id,
            "overrides": applied_changes,
            "product": product,
            "audit_log": audit_log,
        }
    )
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {**payload, "filename": path.name, "catalog_status": _infer_catalog_status(payload)}


def reject_review_item(
    queue_dir: Path | str,
    item_id: str,
    *,
    reason: str,
    reviewer: str = "operator",
) -> dict[str, Any]:
    """Reject a review-queue item with mandatory reason and audit entry."""
    cleaned_reason = (reason or "").strip()
    if not cleaned_reason:
        raise ValueError("Rejection reason is required.")

    target_dir = Path(queue_dir)
    path, payload = _find_review_file(target_dir, item_id)
    now_iso = _now_iso()

    audit_log = list(payload.get("audit_log") or [])
    audit_log.append(
        {
            "action": "reject",
            "item_id": payload["item_id"],
            "actor": reviewer.strip() or "operator",
            "timestamp": now_iso,
            "note": cleaned_reason,
            "changes": {},
        }
    )
    payload.update(
        {
            "status": "rejected",
            "updated_at": now_iso,
            "reviewed_at": now_iso,
            "reviewer": reviewer.strip() or "operator",
            "reviewer_note": cleaned_reason,
            "reject_reason": cleaned_reason,
            "audit_log": audit_log,
        }
    )
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {**payload, "filename": path.name, "catalog_status": _infer_catalog_status(payload)}


def archive_resolved_items(queue_dir: Path | str = DEFAULT_REVIEW_QUEUE_DIR) -> dict[str, Any]:
    """Move approved and rejected entries into data/review_queue/archive/<timestamp>/."""
    target_dir = Path(queue_dir)
    if not target_dir.exists():
        return {"affected_count": 0, "archive_path": None}

    resolved_paths: list[Path] = []
    for path in target_dir.glob("*.json"):
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and str(payload.get("status") or "pending").lower() in {"approved", "rejected"}:
            resolved_paths.append(path)

    if not resolved_paths:
        return {"affected_count": 0, "archive_path": None}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_dir = target_dir / "archive" / f"resolved_{stamp}"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for path in resolved_paths:
        shutil.move(str(path), str(archive_dir / path.name))
    return {"affected_count": len(resolved_paths), "archive_path": str(archive_dir)}


def collect_audit_log(queue_dir: Path | str = DEFAULT_REVIEW_QUEUE_DIR) -> list[dict[str, Any]]:
    """Collect human-review audit log events across active and archived review JSON files."""
    target_dir = Path(queue_dir)
    if not target_dir.exists():
        return []

    events: list[dict[str, Any]] = []
    for path in target_dir.rglob("*.json"):
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        for event in payload.get("audit_log") or []:
            if isinstance(event, dict):
                events.append(
                    {
                        "item_id": event.get("item_id") or payload.get("item_id") or payload.get("item_key"),
                        "action": event.get("action"),
                        "actor": event.get("actor"),
                        "timestamp": event.get("timestamp"),
                        "note": event.get("note"),
                        "changes": event.get("changes") or {},
                        "brand": (payload.get("product") or {}).get("brand"),
                        "product_name": (payload.get("product") or {}).get("product_name"),
                    }
                )
    events.sort(key=lambda e: str(e.get("timestamp") or ""), reverse=True)
    return events


__all__ = [
    "ReviewStatus",
    "approve_review_item",
    "archive_resolved_items",
    "collect_audit_log",
    "list_review_items",
    "reject_review_item",
]
