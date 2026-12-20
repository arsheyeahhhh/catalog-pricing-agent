"""Shared pytest fixtures isolating environment paths from the live data/ directory."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_live_data_env_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect app data environment variables to per-test temporary directories."""
    monkeypatch.setenv("MASTER_CATALOG_PATH", str(tmp_path / "master_catalog.csv"))
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma_db"))
    monkeypatch.setenv("REVIEW_QUEUE_DIR", str(tmp_path / "review_queue"))
