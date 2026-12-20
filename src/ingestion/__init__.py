"""Layer 1 universal ingestion, preprocessing, OCR routing, and document parsing package."""

from src.ingestion.errors import InvoiceParseError
from src.ingestion.models import (
    DocumentSummaryTotals,
    DocumentType,
    ParseStatus,
    ParsedDocument,
    ParserStage,
)
from src.ingestion.ocr import OCRResult, resolve_ocr_device, run_ocr
from src.ingestion.parser import (
    DEFAULT_MAX_UPLOAD_BYTES,
    IMAGE_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    get_max_upload_bytes,
    parse_csv_invoice,
    parse_document_upload,
    parse_image_invoice,
    parse_invoice_upload,
    parse_pdf_invoice,
    parse_txt_invoice,
)
from src.ingestion.preprocess import (
    PreprocessingMode,
    PreprocessingReport,
    estimate_skew_angle,
    preprocess_image,
    render_pdf_pages_to_images,
)
from src.ingestion.spreadsheet import (
    COLUMN_SYNONYMS,
    SPREADSHEET_EXTENSIONS,
    detect_currency_code,
    detect_header_row_index,
    infer_column_roles,
    normalize_date_value,
    parse_csv_document,
    parse_decimal_cell,
    parse_spreadsheet_document,
)

__all__ = [
    "COLUMN_SYNONYMS",
    "DEFAULT_MAX_UPLOAD_BYTES",
    "DocumentSummaryTotals",
    "DocumentType",
    "IMAGE_EXTENSIONS",
    "InvoiceParseError",
    "OCRResult",
    "ParseStatus",
    "ParsedDocument",
    "ParserStage",
    "PreprocessingMode",
    "PreprocessingReport",
    "SPREADSHEET_EXTENSIONS",
    "SUPPORTED_EXTENSIONS",
    "detect_currency_code",
    "detect_header_row_index",
    "estimate_skew_angle",
    "get_max_upload_bytes",
    "infer_column_roles",
    "normalize_date_value",
    "parse_csv_document",
    "parse_csv_invoice",
    "parse_document_upload",
    "parse_image_invoice",
    "parse_invoice_upload",
    "parse_pdf_invoice",
    "parse_spreadsheet_document",
    "parse_txt_invoice",
    "preprocess_image",
    "render_pdf_pages_to_images",
    "resolve_ocr_device",
    "run_ocr",
]
