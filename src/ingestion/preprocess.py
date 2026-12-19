"""CPU-only PDF rendering and image cleanup (deskew, contrast, denoise) for OCR."""

from __future__ import annotations

from typing import Literal

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from pydantic import BaseModel, ConfigDict

from src.ingestion.errors import InvoiceParseError

PreprocessingMode = Literal["scanned", "photo", "handwritten"]


class PreprocessingReport(BaseModel):
    """Summary of image preprocessing applied prior to OCR."""

    model_config = ConfigDict(extra="forbid")

    skew_angle_deg: float
    width: int
    height: int
    mode: PreprocessingMode


def render_pdf_pages_to_images(data: bytes, *, dpi: int = 200) -> list[Image.Image]:
    """Render PDF bytes to RGB PIL images using optional pypdfium2."""
    if not data:
        raise InvoiceParseError("empty_file", "PDF invoice upload is empty.", status_code=400)
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
    except ImportError as exc:
        raise InvoiceParseError(
            "ocr_dependency_missing",
            "PDF image rendering requires optional package 'pypdfium2'. Install pypdfium2 and an OCR backend.",
            status_code=400,
        ) from exc

    scale = max(dpi / 72.0, 1.0)
    document = pdfium.PdfDocument(data)
    images: list[Image.Image] = []
    for page_index in range(len(document)):
        bitmap = document[page_index].render(scale=scale)
        images.append(bitmap.to_pil().convert("RGB"))
    return images


def estimate_skew_angle(
    gray_image: Image.Image,
    *,
    max_angle: float = 10.0,
    step: float = 1.0,
) -> float:
    """Estimate document skew angle via horizontal projection variance sweep."""
    width, height = gray_image.size
    if width < 20 or height < 20:
        return 0.0

    # Downscale large pages so skew detection stays fast on CPU.
    scale = min(1.0, 600.0 / float(max(width, height)))
    small = gray_image.resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        resample=Image.Resampling.BILINEAR,
    )
    arr = np.asarray(small, dtype=np.uint8)
    threshold = float(np.percentile(arr, 30))
    if float(arr.max() - arr.min()) < 10.0:
        return 0.0

    binary = (arr < threshold).astype(np.uint8) * 255
    mask_img = Image.fromarray(binary, mode="L")

    best_angle = 0.0
    best_variance = -1.0
    angles = np.arange(-max_angle, max_angle + (step * 0.5), step)
    for angle in angles:
        rotated = mask_img.rotate(float(angle), resample=Image.Resampling.NEAREST, fillcolor=0)
        proj = np.asarray(rotated, dtype=np.float32).sum(axis=1)
        variance = float(np.var(proj))
        if variance > best_variance:
            best_variance = variance
            best_angle = float(angle)
    return round(best_angle, 2)


def preprocess_image(
    image: Image.Image,
    *,
    mode: PreprocessingMode = "scanned",
) -> tuple[Image.Image, PreprocessingReport]:
    """Apply grayscale conversion, contrast cleanup, deskew, and mode-aware filtering."""
    gray = ImageOps.grayscale(image)
    gray = ImageOps.autocontrast(gray, cutoff=1)

    if mode == "handwritten":
        # Preserve faint pen strokes with gentler contrast and light denoising.
        gray = ImageEnhance.Contrast(gray).enhance(1.35)
        gray = gray.filter(ImageFilter.MedianFilter(size=3))
    elif mode == "photo":
        gray = ImageEnhance.Contrast(gray).enhance(1.45)
        gray = gray.filter(ImageFilter.MedianFilter(size=3))
        gray = gray.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=3))
    else:
        gray = ImageEnhance.Contrast(gray).enhance(1.5)
        gray = gray.filter(ImageFilter.UnsharpMask(radius=1.2, percent=140, threshold=3))

    skew_angle = estimate_skew_angle(gray)
    if abs(skew_angle) > 0.5:
        gray = gray.rotate(
            skew_angle,
            resample=Image.Resampling.BICUBIC,
            fillcolor=255,
            expand=False,
        )

    arr = np.asarray(gray, dtype=np.uint8)
    if mode == "scanned" and float(arr.max() - arr.min()) >= 15.0:
        white_point = float(np.percentile(arr, 88))
        if white_point > 40.0:
            arr = np.where(arr >= white_point, 255, arr).astype(np.uint8)
        cleaned = Image.fromarray(arr, mode="L")
    elif mode == "handwritten" and float(arr.max() - arr.min()) >= 15.0:
        # Soft background lifting without hard-dropping faint handwriting strokes.
        bg_point = float(np.percentile(arr, 94))
        if bg_point > 80.0:
            arr = np.where(arr >= bg_point, 255, arr).astype(np.uint8)
        cleaned = Image.fromarray(arr, mode="L")
    else:
        cleaned = gray

    report = PreprocessingReport(
        skew_angle_deg=skew_angle,
        width=cleaned.width,
        height=cleaned.height,
        mode=mode,
    )
    return cleaned, report


__all__ = [
    "PreprocessingMode",
    "PreprocessingReport",
    "estimate_skew_angle",
    "preprocess_image",
    "render_pdf_pages_to_images",
]
