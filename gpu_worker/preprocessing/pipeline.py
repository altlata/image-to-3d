"""Computer-vision preprocessing pipeline (week 3).

Stage 1 - load_image(path):     validate + normalise.  Never modifies the original file.
    extension and magic bytes (PNG/JPEG only), file size, pixel-count guard (decompression
    bombs), full decode (truncated files fail here), EXIF orientation, mode -> RGB/RGBA,
    shortest-edge minimum.

Stage 2 - Preprocessor.run(img): make the model input.
    working copy capped at work_max_side -> segmentation (alpha / rembg / border / none)
    -> mask cleanup (drop specks) -> empty-mask check (error or full-frame fallback)
    -> foreground bbox + padding -> aspect-preserving resize with an upscale cap
    -> centre on a canvas (gray / white / transparent) -> preprocessed.png, mask.png,
    preprocess.json (deterministic names).

CLI:
    python -m gpu_worker.preprocessing.pipeline --input <files/dirs> --output <dir>
        [--segmentation auto|alpha|rembg|border|none] [--canvas-size 512]
        [--foreground-ratio 0.85] [--background gray|white|transparent]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from gpu_worker.preprocessing.segmentation import (
    BACKENDS,
    Segmenter,
    clean_mask,
    has_meaningful_alpha,
    make_segmenter,
)

SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg"}
MAGIC = {"png": b"\x89PNG\r\n\x1a\n", "jpeg": b"\xff\xd8\xff"}
BACKGROUND_RGB = {"gray": (127, 127, 127), "white": (255, 255, 255)}  # TripoSR uses 0.5 gray
EXIF_ORIENTATION_TAG = 274


class PreprocessError(Exception):
    """Input rejected before it reaches the GPU. `code` is stable and user-safe."""

    CODES = ("unsupported_format", "file_too_large", "image_too_large", "image_too_small",
             "corrupt_image", "no_foreground", "file_not_found")

    def __init__(self, code: str, message: str) -> None:
        if code not in self.CODES:
            raise ValueError(f"unknown preprocess error code {code!r}")
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class InputLimits:
    max_file_mb: float = 10.0
    min_edge_px: int = 256
    max_pixels: int = 40_000_000  # ~7300x5500; guards against decompression bombs


@dataclass(frozen=True)
class PreprocessConfig:
    segmentation: Literal["auto", "alpha", "rembg", "border", "none"] = "auto"
    rembg_model: str = "u2net"
    canvas_size: int = 512
    foreground_ratio: float = 0.85   # object's longer side / canvas side
    bbox_padding: float = 0.02       # extra margin around the bbox, fraction of its longer side
    max_upscale: float = 2.0         # never enlarge the crop more than this (blurry inputs)
    background: Literal["gray", "white", "transparent"] = "gray"
    work_max_side: int = 2048        # segmentation runs on a copy at most this large
    min_foreground_fraction: float = 0.0005  # 20x20 px in an 800x800 frame still counts
    empty_mask: Literal["error", "full_frame"] = "error"

    def __post_init__(self) -> None:
        if self.segmentation not in BACKENDS:
            raise ValueError(f"segmentation must be one of {BACKENDS}")
        if not 0.1 <= self.foreground_ratio <= 1.0:
            raise ValueError("foreground_ratio must be in [0.1, 1.0]")
        if self.canvas_size < 64:
            raise ValueError("canvas_size must be >= 64")
        if self.max_upscale < 1.0:
            raise ValueError("max_upscale must be >= 1.0")


@dataclass
class LoadedImage:
    image: Image.Image          # RGB or RGBA, upright
    path: str | None
    format: str                 # png / jpeg
    file_bytes: int
    sha256: str
    original_size: tuple[int, int]   # as stored, before EXIF rotation
    size: tuple[int, int]            # after EXIF rotation
    original_mode: str
    exif_orientation: int | None
    warnings: list[str] = field(default_factory=list)


@dataclass
class PreprocessResult:
    image: Image.Image          # model input (RGB, or RGBA if background=transparent)
    mask: Image.Image           # L, canvas-sized
    info: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    paths: dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- stage 1
def _sniff(header: bytes) -> str | None:
    for fmt, magic in MAGIC.items():
        if header.startswith(magic):
            return fmt
    return None


def _normalise_mode(img: Image.Image) -> Image.Image:
    mode = img.mode
    if mode in ("RGB", "RGBA"):
        return img
    if mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float64)
        top = arr.max() if arr.max() > 0 else 1.0
        return Image.fromarray((arr / top * 255.0).astype(np.uint8), "L").convert("RGB")
    if mode == "P":
        return img.convert("RGBA") if "transparency" in img.info else img.convert("RGB")
    if mode in ("LA", "PA", "RGBa", "La"):
        return img.convert("RGBA")
    return img.convert("RGB")  # L, 1, CMYK, YCbCr, ...


def load_image(path: str | Path, limits: InputLimits = InputLimits()) -> LoadedImage:
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise PreprocessError("unsupported_format",
                              f"unsupported file type {path.suffix or '(none)'!r}: PNG or JPEG only")
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise PreprocessError("file_not_found", f"file not found: {path.name}") from exc
    if len(data) > limits.max_file_mb * 1024 * 1024:
        raise PreprocessError("file_too_large",
                              f"{path.name} is {len(data) / 1048576:.1f} MB; limit {limits.max_file_mb:g} MB")
    fmt = _sniff(data[:8])
    if fmt is None:
        raise PreprocessError("corrupt_image",
                              f"{path.name} is not a PNG or JPEG file (bad signature)")
    warnings: list[str] = []
    ext_fmt = "png" if path.suffix.lower() == ".png" else "jpeg"
    if fmt != ext_fmt:
        warnings.append(f"extension {path.suffix} but content is {fmt.upper()}; using content")
    return _decode(data, fmt, str(path), limits, warnings)


def _decode(data: bytes, fmt: str, path: str | None, limits: InputLimits,
            warnings: list[str]) -> LoadedImage:
    import io

    try:
        img = Image.open(io.BytesIO(data))
        w, h = img.size  # header only, before decoding pixels
        if w * h > limits.max_pixels:
            raise PreprocessError("image_too_large",
                                  f"{w}x{h} = {w * h / 1e6:.0f} MP exceeds {limits.max_pixels / 1e6:.0f} MP")
        img.load()  # full decode now: truncated/corrupt files fail here, not mid-pipeline
    except PreprocessError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise PreprocessError("corrupt_image", f"cannot decode {Path(path).name if path else 'image'}: {exc}") from exc

    orientation = img.getexif().get(EXIF_ORIENTATION_TAG)
    original_mode, original_size = img.mode, img.size
    upright = ImageOps.exif_transpose(img)
    if orientation not in (None, 1):
        warnings.append(f"applied EXIF orientation {orientation}")
    upright = _normalise_mode(upright)

    if min(upright.size) < limits.min_edge_px:
        raise PreprocessError("image_too_small",
                              f"shortest edge {min(upright.size)} px < {limits.min_edge_px} px")
    return LoadedImage(
        image=upright, path=path, format=fmt, file_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(), original_size=original_size, size=upright.size,
        original_mode=original_mode, exif_orientation=orientation, warnings=warnings,
    )


# --------------------------------------------------------------------------- stage 2
def _resize(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """size = (w, h). INTER_AREA to shrink, LANCZOS to enlarge."""
    h, w = arr.shape[:2]
    interp = cv2.INTER_AREA if size[0] * size[1] <= w * h else cv2.INTER_LANCZOS4
    return cv2.resize(arr, size, interpolation=interp)


class Preprocessor:
    """Holds the segmentation model so it is loaded once per process."""

    def __init__(self, config: PreprocessConfig = PreprocessConfig()) -> None:
        self.config = config
        self._segmenters: dict[str, Segmenter] = {}

    def _segmenter(self, name: str) -> Segmenter:
        if name not in self._segmenters:
            self._segmenters[name] = make_segmenter(name, self.config.rembg_model)
        return self._segmenters[name]

    def warm_up(self) -> None:
        """Load the default segmentation model now (e.g. at worker start).

        With "auto", a missing rembg is not fatal yet: pre-cut PNGs never need it. The
        ImportError surfaces on the first image that does.
        """
        if self.config.segmentation == "rembg":
            self._segmenter("rembg")
        elif self.config.segmentation == "auto":
            try:
                self._segmenter("rembg")
            except ImportError:
                pass

    def run(self, loaded: LoadedImage | Image.Image, output_dir: str | Path | None = None) -> PreprocessResult:
        cfg = self.config
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        if isinstance(loaded, Image.Image):
            img, warnings = _normalise_mode(ImageOps.exif_transpose(loaded)), []
        else:
            img, warnings = loaded.image, list(loaded.warnings)
        full = np.asarray(img)
        full_h, full_w = full.shape[:2]

        # Working copy: a 12 MP phone photo is shrunk once instead of on every operation.
        scale_to_work = min(1.0, cfg.work_max_side / max(full_w, full_h))
        work = full if scale_to_work == 1.0 else _resize(
            full, (round(full_w * scale_to_work), round(full_h * scale_to_work)))
        has_alpha = has_meaningful_alpha(work)

        backend = cfg.segmentation
        if backend == "auto":
            backend = "alpha" if has_alpha else "rembg"
        t = time.perf_counter()
        raw_mask = self._segmenter(backend)(work)
        timings["segmentation_ms"] = round((time.perf_counter() - t) * 1000, 2)

        soft, keep = clean_mask(raw_mask)
        fg_fraction = float(np.count_nonzero(keep)) / keep.size
        fallback_used = False
        if fg_fraction < cfg.min_foreground_fraction:
            if cfg.empty_mask == "error" or backend == "none":
                raise PreprocessError(
                    "no_foreground",
                    f"segmentation ({backend}) found no object "
                    f"({fg_fraction:.2%} of pixels); try a plainer background")
            warnings.append(f"{backend} found no object; falling back to the full frame")
            soft = keep = np.full(work.shape[:2], 255, np.uint8)
            fg_fraction, fallback_used = 1.0, True

        # Foreground bbox (+ padding) in working coordinates.
        ys, xs = np.nonzero(keep)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        pad = round(max(x1 - x0, y1 - y0) * cfg.bbox_padding)
        wh, ww = keep.shape
        touches_edge = x0 == 0 or y0 == 0 or x1 == ww or y1 == wh
        if touches_edge and backend != "none" and not fallback_used:
            warnings.append("object touches the image border; it may be cut off")
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(ww, x1 + pad), min(wh, y1 + pad)

        rgb = work[:, :, :3]
        crop_rgb = rgb[y0:y1, x0:x1]
        crop_alpha = soft[y0:y1, x0:x1]
        if backend == "alpha" or (has_alpha and backend != "none"):
            # Respect existing transparency even when another backend drew the mask.
            crop_alpha = np.minimum(crop_alpha, work[y0:y1, x0:x1, 3]) if work.shape[2] == 4 else crop_alpha

        # Scale so the longer side = foreground_ratio * canvas, but cap upscaling.
        canvas = cfg.canvas_size
        target = cfg.foreground_ratio * canvas
        ch, cw = crop_rgb.shape[:2]
        scale = target / max(cw, ch)
        crop_scale_in_original = scale * scale_to_work
        if crop_scale_in_original > cfg.max_upscale:
            scale = cfg.max_upscale / scale_to_work
            filled = max(cw, ch) * scale / canvas
            warnings.append(f"object is small ({max(cw, ch) / scale_to_work:.0f} px); upscaling capped at "
                            f"{cfg.max_upscale:g}x, it fills {filled:.0%} of the canvas instead of "
                            f"{cfg.foreground_ratio:.0%}")
        new_w, new_h = max(1, round(cw * scale)), max(1, round(ch * scale))
        obj_rgb = _resize(np.ascontiguousarray(crop_rgb), (new_w, new_h))
        obj_a = _resize(np.ascontiguousarray(crop_alpha), (new_w, new_h))

        # Compose on the canvas, centred.
        ox, oy = (canvas - new_w) // 2, (canvas - new_h) // 2
        mask_canvas = np.zeros((canvas, canvas), np.uint8)
        mask_canvas[oy:oy + new_h, ox:ox + new_w] = obj_a
        if cfg.background == "transparent":
            out = np.zeros((canvas, canvas, 4), np.uint8)
            out[oy:oy + new_h, ox:ox + new_w, :3] = obj_rgb
            out[:, :, 3] = mask_canvas
            out_img = Image.fromarray(out, "RGBA")
        else:
            bg = np.empty((canvas, canvas, 3), np.uint8)
            bg[:] = BACKGROUND_RGB[cfg.background]
            region = bg[oy:oy + new_h, ox:ox + new_w]
            a = obj_a[:, :, None].astype(np.uint16)
            region[:] = ((obj_rgb.astype(np.uint16) * a + region.astype(np.uint16) * (255 - a) + 127) // 255)
            out_img = Image.fromarray(bg, "RGB")
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        inv = 1.0 / scale_to_work
        info: dict[str, Any] = {
            "config": asdict(cfg),
            "segmentation_used": backend,
            "had_alpha": has_alpha,
            "fallback_full_frame": fallback_used,
            "input_size": [full_w, full_h],
            "work_scale": round(scale_to_work, 6),
            "foreground_fraction": round(fg_fraction, 5),
            "bbox_xyxy_original": [round(x0 * inv), round(y0 * inv), round(x1 * inv), round(y1 * inv)],
            "object_size_on_canvas": [new_w, new_h],
            "object_fill": round(max(new_w, new_h) / canvas, 4),
            "upscale_factor": round(min(crop_scale_in_original, cfg.max_upscale), 4),
            "touches_border": bool(touches_edge),
            "timings_ms": timings,
        }
        if not isinstance(loaded, Image.Image):
            info.update(source_path=loaded.path, source_sha256=loaded.sha256, source_format=loaded.format,
                        source_bytes=loaded.file_bytes, exif_orientation=loaded.exif_orientation,
                        original_mode=loaded.original_mode)
        info["warnings"] = warnings
        result = PreprocessResult(image=out_img, mask=Image.fromarray(mask_canvas, "L"), info=info,
                                  warnings=warnings)
        if output_dir is not None:
            result.paths = save_result(result, Path(output_dir))
        return result


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def save_result(result: PreprocessResult, output_dir: Path) -> dict[str, str]:
    """Deterministic names inside output_dir; the original upload is never touched."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"image": output_dir / "preprocessed.png", "mask": output_dir / "mask.png",
             "info": output_dir / "preprocess.json"}
    result.image.save(paths["image"], compress_level=6)
    result.mask.save(paths["mask"], compress_level=6)
    paths["info"].write_text(json.dumps(result.info, indent=2, default=_json_default) + "\n",
                             encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


# --------------------------------------------------------------------------- CLI
def _collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        files.extend(sorted(f for f in p.iterdir() if f.is_file()) if p.is_dir() else [p])
    return files


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m gpu_worker.preprocessing.pipeline",
                                description="Preprocess photos into model inputs (no GPU needed).")
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--segmentation", default="auto", choices=BACKENDS)
    p.add_argument("--canvas-size", type=int, default=512)
    p.add_argument("--foreground-ratio", type=float, default=0.85)
    p.add_argument("--background", default="gray", choices=["gray", "white", "transparent"])
    p.add_argument("--max-upscale", type=float, default=2.0)
    p.add_argument("--empty-mask", default="error", choices=["error", "full_frame"])
    p.add_argument("--max-file-mb", type=float, default=10.0)
    p.add_argument("--min-edge-px", type=int, default=256)
    args = p.parse_args(argv)

    try:
        config = PreprocessConfig(segmentation=args.segmentation, canvas_size=args.canvas_size,
                                  foreground_ratio=args.foreground_ratio, background=args.background,
                                  max_upscale=args.max_upscale, empty_mask=args.empty_mask)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    limits = InputLimits(max_file_mb=args.max_file_mb, min_edge_px=args.min_edge_px)
    pre = Preprocessor(config)
    files = _collect(args.input)
    if not files:
        print("error: no input files", file=sys.stderr)
        return 2
    failures = 0
    for f in files:
        try:
            result = pre.run(load_image(f, limits), args.output / f.stem)
        except PreprocessError as exc:
            failures += 1
            print(f"[FAIL] {f.name}: [{exc.code}] {exc}", file=sys.stderr)
            continue
        i = result.info
        print(f"[ ok ] {f.name}: {i['segmentation_used']}  fg={i['foreground_fraction']:.1%}  "
              f"fill={i['object_fill']:.0%}  {i['timings_ms']['total_ms']:.0f} ms")
        for w in result.warnings:
            print(f"[warn] {f.name}: {w}", file=sys.stderr)
    print(f"[done] {len(files) - failures}/{len(files)} ok -> {args.output}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
