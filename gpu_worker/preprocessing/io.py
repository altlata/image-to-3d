"""Image loading with the minimum safety needed in week 2.

Week 3 expands this into the full pipeline (size limits, segmentation, crop, canvas).
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from gpu_worker.models.adapter import GenerationError

SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg"}


def open_image(path: str | Path) -> Image.Image:
    """Open, fully decode and EXIF-orient an image. Raises GenerationError('invalid_input')."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise GenerationError("invalid_input", f"unsupported file type {path.suffix!r} (PNG/JPEG only)")
    try:
        with Image.open(path) as img:
            img.load()  # force decode now so truncated files fail here, not mid-inference
            img = ImageOps.exif_transpose(img)
            return img.convert("RGBA") if "A" in img.getbands() else img.convert("RGB")
    except FileNotFoundError as exc:
        raise GenerationError("invalid_input", f"file not found: {path}") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise GenerationError("invalid_input", f"cannot decode image {path.name}: {exc}") from exc
