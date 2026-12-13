"""Thin wrapper kept for callers that want GenerationError instead of PreprocessError."""
from __future__ import annotations

from pathlib import Path

from gpu_worker.preprocessing.pipeline import (
    SUPPORTED_SUFFIXES,
    InputLimits,
    LoadedImage,
    PreprocessError,
    load_image,
)

__all__ = ["SUPPORTED_SUFFIXES", "open_image"]


def open_image(path: str | Path, limits: InputLimits | None = None) -> LoadedImage:
    """Validate, decode and EXIF-orient an image. Raises GenerationError('invalid_input')."""
    from gpu_worker.models.adapter import GenerationError

    try:
        return load_image(path, limits or InputLimits())
    except PreprocessError as exc:
        raise GenerationError("invalid_input", f"{exc} [{exc.code}]") from exc
