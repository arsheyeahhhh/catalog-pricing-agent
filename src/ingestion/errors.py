"""Shared structured ingestion error type."""

from __future__ import annotations


class InvoiceParseError(ValueError):
    """Structured parse/OCR error carrying an error_code and HTTP status hint."""

    def __init__(self, error_code: str, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.status_code = status_code


__all__ = ["InvoiceParseError"]
