"""Configurable OCR routing (GTX 1650 CUDA with safe CPU fallback) and explicit diagnostics."""

from __future__ import annotations

import os
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from src.ingestion.errors import InvoiceParseError

OCREngineName = Literal["auto", "rapidocr", "easyocr", "tesseract", "none"]
OCRDevice = Literal["cpu", "cuda"]
DetectedModality = Literal["scanned_pdf", "handwritten"]

_LOW_OCR_HANDWRITING_THRESHOLD = 0.72
_SUPPORTED_ENGINES = ("rapidocr", "easyocr", "tesseract")


class OCRResult(BaseModel):
    """Structured OCR result across one or more preprocessed document pages."""

    model_config = ConfigDict(extra="forbid")

    text: str
    confidence: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    engine_used: str
    device_used: OCRDevice
    fallback_reason: str | None = None
    detected_modality: DetectedModality = "scanned_pdf"


def resolve_ocr_device(requested_device: str | None = None) -> tuple[OCRDevice, str | None]:
    """Resolve requested OCR device safely, falling back to CPU when CUDA is unavailable."""
    raw = (requested_device if requested_device is not None else os.getenv("OCR_DEVICE", "cpu")).strip().lower()
    if raw == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda", None
        except Exception:
            return "cpu", "cuda_unavailable_fallback_to_cpu"
        return "cpu", "cuda_unavailable_fallback_to_cpu"
    return "cpu", None


def _resolve_requested_engines(engine: str | None = None) -> list[str]:
    raw = (engine if engine is not None else os.getenv("OCR_ENGINE", "auto")).strip().lower()
    if raw == "none":
        raise InvoiceParseError(
            "ocr_disabled",
            "OCR_ENGINE is set to 'none'. Configure OCR_ENGINE (auto|rapidocr|easyocr|tesseract) or upload CSV/TXT.",
            status_code=400,
        )
    if raw == "auto":
        return list(_SUPPORTED_ENGINES)
    if raw not in _SUPPORTED_ENGINES:
        raise InvoiceParseError(
            "ocr_invalid_engine",
            f"Unsupported OCR_ENGINE '{raw}'. Expected one of: auto, rapidocr, easyocr, tesseract, none.",
            status_code=400,
        )
    return [raw]


def _run_rapidocr(images: list[Image.Image]) -> tuple[str, float]:
    from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

    engine = RapidOCR()
    lines: list[str] = []
    confidences: list[float] = []
    for image in images:
        rgb = np.asarray(image.convert("RGB"))
        result, _ = engine(rgb)
        if not result:
            continue
        for entry in result:
            if len(entry) >= 3:
                text_part = str(entry[1]).strip()
                if text_part:
                    lines.append(text_part)
                    confidences.append(max(0.0, min(1.0, float(entry[2]))))
    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return "\n".join(lines).strip(), round(mean_conf, 4)


def _run_easyocr(images: list[Image.Image], *, device: OCRDevice) -> tuple[str, float]:
    import easyocr  # type: ignore[import-not-found]

    reader = easyocr.Reader(["en"], gpu=(device == "cuda"), verbose=False)
    lines: list[str] = []
    confidences: list[float] = []
    for image in images:
        rgb = np.asarray(image.convert("RGB"))
        results = reader.readtext(rgb, detail=1, paragraph=False)
        for item in results:
            if len(item) >= 3:
                text_part = str(item[1]).strip()
                if text_part:
                    lines.append(text_part)
                    confidences.append(max(0.0, min(1.0, float(item[2]))))
    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return "\n".join(lines).strip(), round(mean_conf, 4)


def _run_tesseract(images: list[Image.Image]) -> tuple[str, float]:
    import pytesseract  # type: ignore[import-not-found]

    lines: list[str] = []
    confidences: list[float] = []
    for image in images:
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        words = data.get("text", [])
        confs = data.get("conf", [])
        page_words: list[str] = []
        for word, conf_raw in zip(words, confs):
            token = str(word).strip()
            if not token:
                continue
            page_words.append(token)
            try:
                conf_val = float(conf_raw)
            except (TypeError, ValueError):
                continue
            if conf_val >= 0.0:
                confidences.append(max(0.0, min(1.0, conf_val / 100.0)))
        if page_words:
            lines.append(" ".join(page_words))
    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return "\n".join(lines).strip(), round(mean_conf, 4)


def run_ocr(
    images: list[Image.Image],
    *,
    engine: str | None = None,
    device: str | None = None,
    is_handwritten_hint: bool = False,
) -> OCRResult:
    """Run configured OCR backend over preprocessed images with safe CPU fallback."""
    if not images:
        raise InvoiceParseError("empty_file", "No images supplied for OCR.", status_code=400)

    candidates = _resolve_requested_engines(engine)
    resolved_device, fallback_reason = resolve_ocr_device(device)
    missing_engines: list[str] = []
    last_runtime_error: Exception | None = None

    for candidate in candidates:
        try:
            if candidate == "rapidocr":
                text, conf = _run_rapidocr(images)
                used_device: OCRDevice = "cpu"
            elif candidate == "easyocr":
                try:
                    text, conf = _run_easyocr(images, device=resolved_device)
                    used_device = resolved_device
                except RuntimeError as gpu_exc:
                    if resolved_device == "cuda":
                        text, conf = _run_easyocr(images, device="cpu")
                        used_device = "cpu"
                        fallback_reason = "cuda_runtime_fallback_to_cpu"
                    else:
                        raise gpu_exc
            else:
                text, conf = _run_tesseract(images)
                used_device = "cpu"
        except ImportError:
            missing_engines.append(candidate)
            continue
        except Exception as exc:
            last_runtime_error = exc
            continue

        detected_modality: DetectedModality = (
            "handwritten"
            if (is_handwritten_hint or (conf > 0.0 and conf < _LOW_OCR_HANDWRITING_THRESHOLD))
            else "scanned_pdf"
        )
        return OCRResult(
            text=text,
            confidence=conf,
            engine_used=candidate,
            device_used=used_device,
            fallback_reason=fallback_reason,
            detected_modality=detected_modality,
        )

    if last_runtime_error is not None and len(missing_engines) < len(candidates):
        raise InvoiceParseError(
            "ocr_failed",
            f"OCR inference failed: {last_runtime_error}",
            status_code=422,
        ) from last_runtime_error

    missing_str = ", ".join(missing_engines) or ", ".join(candidates)
    raise InvoiceParseError(
        "ocr_dependency_missing",
        (
            f"OCR backend(s) unavailable ({missing_str}). "
            "Install optional dependencies (e.g., pypdfium2 and rapidocr-onnxruntime, easyocr, or pytesseract)."
        ),
        status_code=400,
    )


__all__ = [
    "DetectedModality",
    "OCRDevice",
    "OCREngineName",
    "OCRResult",
    "resolve_ocr_device",
    "run_ocr",
]
