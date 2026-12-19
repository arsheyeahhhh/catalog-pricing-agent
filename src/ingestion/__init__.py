"""Layer 1 invoice ingestion, preprocessing, OCR routing, and document parsing package."""

from src.ingestion.errors import InvoiceParseError
from src.ingestion.ocr import OCRResult, resolve_ocr_device, run_ocr
from src.ingestion.parser import (
    IMAGE_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    parse_csv_invoice,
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

__all__ = [
    "IMAGE_EXTENSIONS",
    "InvoiceParseError",
    "OCRResult",
    "PreprocessingMode",
    "PreprocessingReport",
    "SUPPORTED_EXTENSIONS",
    "estimate_skew_angle",
    "parse_csv_invoice",
    "parse_image_invoice",
    "parse_invoice_upload",
    "parse_pdf_invoice",
    "parse_txt_invoice",
    "preprocess_image",
    "render_pdf_pages_to_images",
    "resolve_ocr_device",
    "run_ocr",
]
