"""Honest runtime compute & AI hardware telemetry registry (zero faked GPU claims)."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ComputeDevice = Literal["cuda", "cpu", "none"]


class ComputeStageStatus(BaseModel):
    """Execution backend status for one pipeline stage."""

    model_config = ConfigDict(extra="forbid")

    stage: Literal["ocr", "embeddings", "reranker", "analytics_decimal"]
    device: ComputeDevice
    provider: str
    available: bool = True
    fallback_reason: str | None = None


class ComputeTelemetryReport(BaseModel):
    """Aggregated hardware and per-stage provider telemetry."""

    model_config = ConfigDict(extra="forbid")

    gpu_available: bool
    device_name: str
    cuda_version: str | None = None
    onnx_providers: list[str] = Field(default_factory=list)
    active_providers: dict[str, str] = Field(default_factory=dict)
    fallback_reason: str | None = None
    stages: list[ComputeStageStatus] = Field(default_factory=list)


def _probe_cuda() -> tuple[bool, str | None, str | None, str | None]:
    """Return (available, device_name, cuda_version, reason)."""
    try:
        import torch

        if torch.cuda.is_available():
            name = str(torch.cuda.get_device_name(0))
            cuda_ver = getattr(torch.version, "cuda", None)
            return True, name, str(cuda_ver) if cuda_ver else None, None
        return False, None, None, "cuda_unavailable"
    except ImportError:
        return False, None, None, "torch_not_installed"
    except Exception as exc:
        return False, None, None, f"thermal_or_driver_error:{type(exc).__name__}"


def _probe_onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        return [str(p) for p in ort.get_available_providers()]
    except Exception:
        return []


def probe_compute_telemetry() -> ComputeTelemetryReport:
    """Inspect real PyTorch CUDA, ONNX Runtime, and env-configured AI/compute routing."""
    cuda_ok, cuda_name, cuda_ver, cuda_reason = _probe_cuda()
    onnx_providers = _probe_onnx_providers()
    onnx_has_cuda = "CUDAExecutionProvider" in onnx_providers

    ocr_enabled = os.getenv("ENABLE_PDF_OCR", "false").strip().lower() == "true"
    ocr_req_device = os.getenv("OCR_DEVICE", "cpu").strip().lower()
    embed_req_device = os.getenv("EMBEDDING_DEVICE", "cpu").strip().lower()

    gpu_available = bool(cuda_ok or onnx_has_cuda)
    device_name = cuda_name or ("CUDA (ONNX)" if onnx_has_cuda else "CPU")

    # Stage 1: OCR
    if not ocr_enabled:
        ocr_stage = ComputeStageStatus(
            stage="ocr",
            device="none",
            provider="disabled",
            available=False,
            fallback_reason="ocr_disabled_by_env",
        )
    elif ocr_req_device == "cuda" and (cuda_ok or onnx_has_cuda):
        ocr_stage = ComputeStageStatus(
            stage="ocr",
            device="cuda",
            provider="CUDAExecutionProvider" if onnx_has_cuda else "torch.cuda",
            available=True,
            fallback_reason=None,
        )
    elif ocr_req_device == "cuda":
        ocr_stage = ComputeStageStatus(
            stage="ocr",
            device="cpu",
            provider="CPUExecutionProvider" if onnx_providers else "cpu",
            available=True,
            fallback_reason=cuda_reason or "cuda_unavailable",
        )
    else:
        ocr_stage = ComputeStageStatus(
            stage="ocr",
            device="cpu",
            provider="CPUExecutionProvider" if onnx_providers else "cpu",
            available=True,
            fallback_reason="cpu_only_mode",
        )

    # Stage 2: Embeddings (ChromaDB / sentence-transformers)
    if embed_req_device == "cuda" and cuda_ok:
        emb_stage = ComputeStageStatus(
            stage="embeddings",
            device="cuda",
            provider="sentence-transformers:cuda",
            available=True,
            fallback_reason=None,
        )
    elif embed_req_device == "cuda":
        emb_stage = ComputeStageStatus(
            stage="embeddings",
            device="cpu",
            provider="sentence-transformers:cpu",
            available=True,
            fallback_reason=cuda_reason or "cuda_unavailable",
        )
    else:
        emb_stage = ComputeStageStatus(
            stage="embeddings",
            device="cpu",
            provider="sentence-transformers:cpu",
            available=True,
            fallback_reason="cpu_only_mode",
        )

    # Stage 3: Optional reranker (currently heuristic/hybrid deterministic BM25 + cosine)
    reranker_stage = ComputeStageStatus(
        stage="reranker",
        device="cpu",
        provider="bm25+attribute-guardrails",
        available=True,
        fallback_reason="not_applicable_tabular",
    )

    # Stage 4: Deterministic Decimal analytics / reconciliation / exports
    decimal_stage = ComputeStageStatus(
        stage="analytics_decimal",
        device="cpu",
        provider="python-decimal-round-half-up",
        available=True,
        fallback_reason="deterministic_cpu_only",
    )

    top_fallback: str | None = None
    if not gpu_available:
        top_fallback = cuda_reason or "cuda_unavailable"
    elif ocr_req_device != "cuda" and embed_req_device != "cuda":
        top_fallback = "cpu_only_mode"

    stages = [ocr_stage, emb_stage, reranker_stage, decimal_stage]
    active_providers = {s.stage: f"{s.provider} ({s.device})" for s in stages}

    return ComputeTelemetryReport(
        gpu_available=gpu_available,
        device_name=device_name,
        cuda_version=cuda_ver,
        onnx_providers=onnx_providers,
        active_providers=active_providers,
        fallback_reason=top_fallback,
        stages=stages,
    )


__all__ = [
    "ComputeDevice",
    "ComputeStageStatus",
    "ComputeTelemetryReport",
    "probe_compute_telemetry",
]
