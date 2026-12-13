"""Foreground segmentation backends.

Every backend maps an RGB(A) uint8 image (H, W, C) to a soft mask (H, W) uint8 where 255 is
foreground. Backends are optional so the pipeline can be ablated (see
docs/preprocessing_ablation.md):

    alpha   use the image's own alpha channel (pre-cut PNGs)
    rembg   U^2-Net via rembg (default for photos; model downloaded on first use)
    border  classical, no model: background colour estimated from the image border
    none    whole frame is foreground (segmentation OFF)
    auto    alpha if the image has a meaningful alpha channel, else rembg
"""
from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

BACKENDS = ("auto", "alpha", "rembg", "border", "none")


def has_meaningful_alpha(rgba: np.ndarray, min_transparent_fraction: float = 0.01) -> bool:
    """True if the image has an alpha channel that actually hides part of the frame."""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        return False
    alpha = rgba[:, :, 3]
    transparent = np.count_nonzero(alpha < 250) / alpha.size
    return bool(transparent >= min_transparent_fraction and alpha.max() > 0)


class Segmenter(Protocol):
    name: str

    def __call__(self, image: np.ndarray) -> np.ndarray: ...


class NoneSegmenter:
    name = "none"

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return np.full(image.shape[:2], 255, np.uint8)


class AlphaSegmenter:
    name = "alpha"

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3 and image.shape[2] == 4:
            return image[:, :, 3].copy()
        return np.full(image.shape[:2], 255, np.uint8)


class BorderSegmenter:
    """Background = colour of the image border; foreground = pixels far from it.

    Good enough for product-style shots on a plain backdrop, needs no model download,
    and gives the ablation a 'cheap classical' point between none and rembg.
    """

    name = "border"

    def __init__(self, border_px: int = 8) -> None:
        self.border_px = border_px

    def __call__(self, image: np.ndarray) -> np.ndarray:
        rgb = np.ascontiguousarray(image[:, :, :3])
        h, w = rgb.shape[:2]
        b = max(1, min(self.border_px, h // 4, w // 4))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                                 lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
        background = np.median(border, axis=0)
        # 75th percentile: robust when the object itself covers up to a quarter of the border.
        border_spread = np.percentile(np.linalg.norm(border - background, axis=1), 75)
        distance = np.linalg.norm(lab - background, axis=2)
        dist8 = np.clip(distance * (255.0 / max(distance.max(), 1e-6)), 0, 255).astype(np.uint8)
        otsu, _ = cv2.threshold(dist8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Never call border noise "foreground": threshold at least 2x the border's own spread.
        floor = border_spread * 2.0 * (255.0 / max(distance.max(), 1e-6))
        _, mask = cv2.threshold(dist8, max(otsu, floor, 10), 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        # Background must be background-coloured AND connected to the image border.
        # Without this, any interior region that happens to match the backdrop (a white
        # face on a white backdrop, a chair's pale cushion) is punched out of the object.
        candidates = (mask == 0).astype(np.uint8)
        _, labels = cv2.connectedComponents(candidates, connectivity=4)
        edge_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        edge_labels = edge_labels[edge_labels != 0]
        background = np.isin(labels, edge_labels)
        return np.where(background, 0, 255).astype(np.uint8)


class RembgSegmenter:
    name = "rembg"

    def __init__(self, model: str = "u2net") -> None:
        try:
            import rembg
        except ImportError as exc:  # pragma: no cover - exercised on machines without rembg
            raise ImportError("rembg is not installed; use --segmentation border or none") from exc
        self._rembg = rembg
        self.model = model
        self._session = rembg.new_session(model)  # downloads the ONNX model on first use

    def __call__(self, image: np.ndarray) -> np.ndarray:
        from PIL import Image

        rgb = Image.fromarray(np.ascontiguousarray(image[:, :, :3]))
        mask = self._rembg.remove(rgb, session=self._session, only_mask=True)
        return np.asarray(mask.convert("L"), dtype=np.uint8)


def make_segmenter(name: str, rembg_model: str = "u2net") -> Segmenter:
    if name == "none":
        return NoneSegmenter()
    if name == "alpha":
        return AlphaSegmenter()
    if name == "border":
        return BorderSegmenter()
    if name == "rembg":
        return RembgSegmenter(rembg_model)
    raise ValueError(f"unknown segmentation backend {name!r}; choose from {BACKENDS}")


def clean_mask(mask: np.ndarray, threshold: int = 128,
               min_component_ratio: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Drop specks: keep connected components >= min_component_ratio of the largest one.

    Returns (soft mask with dropped components zeroed, binary mask of kept pixels).
    Holes are NOT filled on purpose (mug handles, chair backs have real holes).
    """
    binary = (mask >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:  # background only
        return np.zeros_like(mask), np.zeros_like(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_ids = 1 + np.flatnonzero(areas >= areas.max() * min_component_ratio)
    keep = np.isin(labels, keep_ids)
    # Soft edges stay, but only around kept components (dilate so anti-aliased rims survive).
    near_keep = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    soft = np.where(near_keep, mask, 0).astype(np.uint8)
    return soft, (keep * 255).astype(np.uint8)
