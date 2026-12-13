"""Preprocessing ablation: same images, same model settings, preprocessing variants side by side.

    # On the GPU machine (real result for docs/preprocessing_ablation.md):
    python -m benchmarks.scripts.ablation_preprocessing --input benchmarks/datasets/images \\
        --output outputs/ablation --model triposr --limit 10

    # Without a GPU: only compare the model inputs the variants produce
    python -m benchmarks.scripts.ablation_preprocessing --input <imgs> --output <dir> --model none

Variants (default "off=none,on=auto"; any segmentation backend can be added, e.g. "border=border"):
    off   segmentation none: the whole photo, aspect-preserving, centred on the gray canvas
    on    segmentation auto: alpha channel if present, else rembg; crop to the object

Writes to --output:
    <variant>/<image_id>/...     generate_3d outputs (mesh, preprocessed.png, mask.png, meta.json)
    <variant>/runs.csv           benchmark rows (same schema as week02.csv)
    sheets/<image_id>.jpg        input | per variant: model input + mesh front + mesh 3/4
    ablation_sheet.jpg           all images stacked (first 10)
    scores.csv                   manual 1-5 scoring template (one row per image x variant)
    summary.md                   success rate, failures, foreground stats, timings per variant
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from gpu_worker.config import GenerationConfig
from gpu_worker.export.preview import render_views
from gpu_worker.metrics.telemetry import Telemetry
from gpu_worker.models.adapter import GenerationError, get_adapter
from gpu_worker.preprocessing.io import SUPPORTED_SUFFIXES
from gpu_worker.preprocessing.pipeline import (
    InputLimits,
    PreprocessConfig,
    PreprocessError,
    Preprocessor,
    load_image,
)
from gpu_worker.preprocessing.segmentation import BACKENDS

TILE = 224
SCORE_COLUMNS = ["image_id", "variant", "success", "object_complete_1to5", "cropped_regions_yn",
                 "mesh_noise_1to5", "texture_loss_1to5", "notes"]


def parse_variants(spec: str) -> dict[str, str]:
    variants: dict[str, str] = {}
    for part in spec.split(","):
        name, _, backend = part.partition("=")
        name, backend = name.strip(), backend.strip()
        if backend not in BACKENDS:
            raise ValueError(f"variant {name!r}: unknown segmentation {backend!r}; choose from {BACKENDS}")
        variants[name] = backend
    return variants


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 18), (255, 255, 255), -1)
    cv2.putText(out, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
    return out


def _fit(img_rgb: np.ndarray, size: int = TILE) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    s = size / max(h, w)
    small = cv2.resize(img_rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    tile = np.full((size, size, 3), 255, np.uint8)
    y, x = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    tile[y:y + small.shape[0], x:x + small.shape[1]] = small
    return tile


def _placeholder(text: str, width: int = TILE) -> np.ndarray:
    tile = np.full((TILE, width, 3), 235, np.uint8)
    for i, line in enumerate(text.split("\n")[:4]):
        cv2.putText(tile, line[:34], (8, TILE // 2 - 10 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (40, 40, 180), 1, cv2.LINE_AA)
    return tile


def _read_rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model", default="triposr", choices=["triposr", "fake", "none"])
    p.add_argument("--variants", default="off=none,on=auto")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--quality", default="default")
    p.add_argument("--max-file-mb", type=float, default=10.0)
    args = p.parse_args(argv)

    try:
        variants = parse_variants(args.variants)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    files = sorted(f for f in args.input.iterdir() if f.suffix.lower() in SUPPORTED_SUFFIXES)[: args.limit]
    if not files:
        print("error: no images", file=sys.stderr)
        return 2
    limits = InputLimits(max_file_mb=args.max_file_mb)
    base = GenerationConfig.from_preset(args.quality, device=args.device, limits=limits)

    adapter = None
    if args.model != "none":
        adapter = get_adapter(args.model)
        try:
            adapter.load(base, Telemetry(device=base.device))  # loaded ONCE for every variant
        except GenerationError as exc:
            print(f"error: [{exc.code}] {exc}", file=sys.stderr)
            return 2
    preprocessors: dict[str, Preprocessor] = {}

    # results[image_id][variant] = dict
    results: dict[str, dict[str, dict]] = {}
    for name, backend in variants.items():
        cfg = replace(base, preprocess=PreprocessConfig(segmentation=backend))
        rows = []
        for f in files:
            out = args.output / name / f.stem
            rec: dict = {"variant": name, "segmentation": backend}
            try:
                loaded = load_image(f, limits)
                if adapter is None:
                    pre = preprocessors.setdefault(name, Preprocessor(cfg.preprocess))
                    r = pre.run(loaded, out)
                    rec.update(success=True, input=r.paths["image"], info=r.info)
                else:
                    tel = Telemetry(device=cfg.device)
                    r = adapter.generate(loaded, out, cfg, tel)
                    rec.update(success=True, input=str(r.processed_input_path), mesh=str(r.mesh_path),
                               info=r.preprocess_info, timings=r.timings_ms, vertices=r.mesh.vertices,
                               faces=r.mesh.faces, peak_mb=r.peak_memory_allocated_mb)
                    (out / "meta.json").write_text(json.dumps(
                        {"variant": name, "timings_ms": r.timings_ms, "mesh": r.mesh.to_dict(),
                         "preprocess": r.preprocess_info, "warnings": r.warnings}, indent=2) + "\n")
            except (GenerationError, PreprocessError) as exc:
                rec.update(success=False, error=f"{exc.code}: {exc}")
            print(f"[{name:>6}] {f.stem}: " + ("ok" if rec["success"] else rec["error"]))
            results.setdefault(f.stem, {})[name] = rec
            rows.append({"image_id": f.stem, **{k: rec.get(k) for k in ("success", "vertices", "faces", "peak_mb")},
                         "error": rec.get("error", ""),
                         "fg_fraction": rec.get("info", {}).get("foreground_fraction"),
                         "e2e_ms": sum((rec.get("timings") or {}).get(k, 0) for k in
                                       ("preprocessing", "inference", "mesh_extraction", "export")) or None})
        (args.output / name).mkdir(parents=True, exist_ok=True)
        with open(args.output / name / "runs.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if adapter is not None:
        adapter.close()

    # ---------------- contact sheets
    sheets_dir = args.output / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    stacked = []
    for f in files:
        tiles = [_label(_fit(_read_rgb(f)), f"{f.stem} (original)")]
        for name in variants:
            rec = results[f.stem][name]
            if not rec["success"]:
                n = 3 if adapter else 1
                tiles.append(_label(_placeholder("FAILED\n" + rec["error"][:60], TILE * n), name))
                continue
            tiles.append(_label(_fit(_read_rgb(Path(rec["input"]))), f"{name}: model input"))
            if adapter is not None:
                views = render_views(rec["mesh"], TILE)
                tiles.append(_label(views[:, :TILE], f"{name}: mesh front"))
                tiles.append(_label(views[:, TILE:], f"{name}: mesh 3/4"))
        row = np.hstack(tiles)
        cv2.imwrite(str(sheets_dir / f"{f.stem}.jpg"), row[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        stacked.append(row)
    cv2.imwrite(str(args.output / "ablation_sheet.jpg"), np.vstack(stacked[:10])[:, :, ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 85])

    # ---------------- scoring template + summary
    scores = args.output / "scores.csv"
    if not scores.exists():  # never overwrite manual scores
        with open(scores, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=SCORE_COLUMNS)
            w.writeheader()
            for f in files:
                for name in variants:
                    w.writerow({"image_id": f.stem, "variant": name,
                                "success": results[f.stem][name]["success"]})

    lines = [f"# Preprocessing ablation: {args.model}, {len(files)} images", "",
             "| Variant | Segmentation | Succeeded | Median foreground fraction | Median e2e ms (warm+cold) |",
             "|---|---|---|---|---|"]
    for name, backend in variants.items():
        recs = [results[f.stem][name] for f in files]
        ok = [r for r in recs if r["success"]]
        fg = [r["info"]["foreground_fraction"] for r in ok]
        e2e = [sum(r["timings"].get(k, 0) for k in ("preprocessing", "inference", "mesh_extraction", "export"))
               for r in ok if r.get("timings")]
        lines.append(f"| {name} | {backend} | {len(ok)}/{len(recs)} | "
                     f"{statistics.median(fg):.1%} | {statistics.median(e2e):,.0f} |" if e2e else
                     f"| {name} | {backend} | {len(ok)}/{len(recs)} | "
                     f"{(statistics.median(fg) if fg else 0):.1%} | — |")
    failures = [(f.stem, n, results[f.stem][n]["error"]) for f in files for n in variants
                if not results[f.stem][n]["success"]]
    if failures:
        lines += ["", "Failures:", ""] + [f"- `{i}` ({n}): {e}" for i, n, e in failures]
    lines += ["", "Manual scores: fill `scores.csv` (1 = bad, 5 = good) while looking at `sheets/`."]
    (args.output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
