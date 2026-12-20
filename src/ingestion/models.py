"""Document-level Pydantic v2 envelope for universal bill, invoice, and spreadsheet ingestion."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.extraction.schemas import NormalizedProduct, SourceModality

DocumentType = Literal[
    "catalog_invoice",
    "order_summary",
    "general_bill",
    "spreadsheet",
    "receipt",
]
ParserStage = Literal[
    "known_vendor",
    "generic_table",
    "summary_only",
    "spreadsheet_mapped",
    "llm_fallback",
]
ParseStatus = Literal["OK", "PARTIAL_PARSE"]
AnalysisMode = Literal["invoice_reconciliation", "supply_chain_telemetry"]


class DocumentSummaryTotals(BaseModel):
    """Reported summary totals and metadata parsed from any bill, invoice, or receipt."""

    model_config = ConfigDict(extra="forbid")

    currency: str | None = None
    invoice_date: str | None = None
    subtotal: Decimal | None = None
    tax_amount: Decimal | None = None
    discount_amount: Decimal | None = None
    grand_total: Decimal | None = None

    def has_any_amount(self) -> bool:
        return any(
            val is not None
            for val in (self.subtotal, self.tax_amount, self.discount_amount, self.grand_total)
        )


class ParsedDocument(BaseModel):
    """Unified ingestion result returned by parse_document_upload."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    file_format: str
    document_type: DocumentType
    source_modality: SourceModality
    parser_stage: ParserStage
    parse_status: ParseStatus = "OK"
    warnings: list[str] = Field(default_factory=list)
    sheet_names: list[str] = Field(default_factory=list)
    page_count: int | None = None
    currency: str = Field(default="INR", pattern=r"^[A-Z]{3}$")
    vendor_name: str | None = None
    date_values: list[str] = Field(default_factory=list)
    summary_totals: DocumentSummaryTotals = Field(default_factory=DocumentSummaryTotals)
    products: list[NormalizedProduct] = Field(default_factory=list)
    raw_rows: list[dict[str, Any]] = Field(default_factory=list)
    numeric_columns: dict[str, list[Decimal]] = Field(default_factory=dict)
    summary_numeric_columns: dict[str, list[Decimal]] = Field(default_factory=dict)
    is_catalog_like: bool = False
    analysis_mode: AnalysisMode = "invoice_reconciliation"
    llm_verification_status: Literal["LLM_VERIFIED", "LLM_UNVERIFIED"] | None = None
    llm_reconciliation_diff: Decimal | None = None


__all__ = [
    "AnalysisMode",
    "DocumentSummaryTotals",
    "DocumentType",
    "ParseStatus",
    "ParsedDocument",
    "ParserStage",
]
