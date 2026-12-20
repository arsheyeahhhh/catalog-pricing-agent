"""Opt-in LLM-assisted extraction fallback (LLM proposes, deterministic Python verifies)."""

from src.llm.extractor import (
    DEFAULT_LLM_MODEL,
    RECONCILIATION_TOLERANCE,
    LLMExtractedInvoice,
    LLMExtractedItem,
    LLMExtractionError,
    LLMVerificationResult,
    extract_invoice_with_llm,
    is_llm_fallback_enabled,
    llm_extraction_to_parsed_document,
    verify_llm_extraction,
)

__all__ = [
    "DEFAULT_LLM_MODEL",
    "LLMExtractedInvoice",
    "LLMExtractedItem",
    "LLMExtractionError",
    "LLMVerificationResult",
    "RECONCILIATION_TOLERANCE",
    "extract_invoice_with_llm",
    "is_llm_fallback_enabled",
    "llm_extraction_to_parsed_document",
    "verify_llm_extraction",
]
