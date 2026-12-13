"""CLI: image(s) -> validated 3D mesh(es), with per-stage timings and peak VRAM.

Examples
    python -m gpu_worker.generate_3d --input photo.jpg --output outputs/run1
    python -m gpu_worker.generate_3d --input benchmarks/datasets/images --output outputs/week02 \\
        --results-csv benchmarks/results/week02.csv
    python -m gpu_worker.generate_3d --input photo.jpg --output out --model fake --device cpu

Output layout
    <output>/<image_id>/mesh.glb            validated mesh
    <output>/<image_id>/preprocessed.png    what the model actually saw
    <output>/<image_id>/mask.png            segmentation mask on the canvas
    <output>/<image_id>/preprocess.json     bbox, foreground fraction, upscale, warnings
    <output>/<image_id>/meta.json           config, timings, VRAM, mesh report, model version
    <output>/manifest.csv                   one line per image (examples manifest)
    --results-csv                           one benchmark row per run (appended)

Timing model
    The model is loaded once (load_ms, reported on the first row only). The first generation
    in the process is run_type=cold (CUDA context, cuDNN autotuning, allocator growth); every
    later one is warm. end_to_end_ms = preprocessing + inference + mesh_extraction + export,
    i.e. never includes model loading.

Exit codes: 0 all images succeeded | 1 at least one image failed | 2 setup failed (nothing ran)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gpu_worker.config import QUALITY_PRESETS, GenerationConfig
from gpu_worker.metrics.telemetry import Telemetry, environment_info
from gpu_worker.models.adapter import GenerationError, available_adapters, get_adapter
from gpu_worker.preprocessing.io import SUPPORTED_SUFFIXES, open_image
from gpu_worker.preprocessing.pipeline import InputLimits, PreprocessConfig
from gpu_worker.preprocessing.segmentation import BACKENDS

RUN_COLUMNS = [
    "run_id", "image_id", "timestamp_utc", "model", "model_commit", "gpu_name", "vram_gb",
    "cuda_version", "torch_version", "dtype", "preset", "mc_resolution", "run_type", "input_w",
    "input_h", "preprocess", "segmentation", "foreground_fraction", "object_fill", "load_ms", "preprocessing_ms", "inference_ms", "mesh_extraction_ms",
    "export_ms", "end_to_end_ms", "peak_memory_allocated_mb", "peak_memory_reserved_mb",
    "output_bytes", "output_vertices", "output_faces", "has_color", "success", "error_code",
]
MANIFEST_COLUMNS = ["image_id", "input_path", "mesh_path", "success", "vertices", "faces",
                    "bytes", "end_to_end_ms", "error_code", "error_message"]


def collect_inputs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in SUPPORTED_SUFFIXES))
        else:
            files.append(p)  # nonexistent / unsupported files are reported per image, not dropped
    return files


def build_config(args: argparse.Namespace) -> GenerationConfig:
    segmentation = "none" if args.no_remove_bg else args.segmentation
    preprocess = PreprocessConfig(
        segmentation=segmentation, canvas_size=args.canvas_size,
        foreground_ratio=args.foreground_ratio, background=args.background,
        max_upscale=args.max_upscale, empty_mask=args.empty_mask,
    )
    overrides: dict[str, Any] = {
        "device": args.device,
        "seed": args.seed,
        "output_format": args.format,
        "preprocess": preprocess,
        "limits": InputLimits(max_file_mb=args.max_file_mb, min_edge_px=args.min_edge_px),
        "gltf_orientation": not args.no_gltf_orientation,
        "model_id": args.model_id,
    }
    if args.mc_resolution:
        overrides["mc_resolution"] = args.mc_resolution
    return GenerationConfig.from_preset(args.quality, **overrides)


def append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RUN_COLUMNS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m gpu_worker.generate_3d",
                                description="Generate 3D meshes from single-object photos.",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", nargs="+", required=True, help="image files and/or directories")
    p.add_argument("--output", required=True, type=Path, help="output directory")
    p.add_argument("--model", default="triposr", choices=available_adapters())
    p.add_argument("--device", default="cuda", help="cuda, cuda:1, or cpu")
    p.add_argument("--quality", default="default", choices=sorted(QUALITY_PRESETS))
    p.add_argument("--mc-resolution", type=int, default=None, help="override the preset's grid size")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--format", default="glb", choices=["glb", "obj"])
    pre = p.add_argument_group("preprocessing (week 3)")
    pre.add_argument("--segmentation", default="auto", choices=BACKENDS,
                     help="auto = alpha channel if present, else rembg; none = OFF (ablation)")
    pre.add_argument("--no-remove-bg", action="store_true", help="alias for --segmentation none")
    pre.add_argument("--foreground-ratio", type=float, default=0.85)
    pre.add_argument("--canvas-size", type=int, default=512)
    pre.add_argument("--background", default="gray", choices=["gray", "white", "transparent"])
    pre.add_argument("--max-upscale", type=float, default=2.0)
    pre.add_argument("--empty-mask", default="error", choices=["error", "full_frame"])
    pre.add_argument("--max-file-mb", type=float, default=10.0)
    pre.add_argument("--min-edge-px", type=int, default=256)
    p.add_argument("--no-gltf-orientation", action="store_true", help="keep the model's native frame")
    p.add_argument("--model-id", default="stabilityai/TripoSR",
                   help="Hugging Face repo id or local dir with config.yaml + model.ckpt")
    p.add_argument("--repeats", type=int, default=1, help="runs per image (for timing statistics)")
    p.add_argument("--results-csv", type=Path, default=None,
                   help="append benchmark rows here (default: <output>/runs.csv)")
    args = p.parse_args(argv)
    if args.repeats < 1:
        p.error("--repeats must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    inputs = collect_inputs(args.input)
    if not inputs:
        print("error: no input images found", file=sys.stderr)
        return 2
    try:
        config = build_config(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    args.output.mkdir(parents=True, exist_ok=True)
    results_csv = args.results_csv or args.output / "runs.csv"
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    telemetry = Telemetry(device=config.device)

    adapter = get_adapter(args.model)
    print(f"[load] model={args.model} device={config.device} preset={config.quality} "
          f"mc_resolution={config.mc_resolution}")
    try:
        adapter.load(config, telemetry)
    except GenerationError as exc:
        print(f"error: [{exc.code}] {exc}", file=sys.stderr)
        return 2
    load_ms = telemetry.timings_ms.get("load")
    env = environment_info(config.device)
    version = adapter.version_info()
    print(f"[load] {load_ms:.0f} ms  gpu={env['gpu_name']}  model_commit={version.get('model_commit')}"
          f"  marching_cubes={version.get('marching_cubes')}")

    rows: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    failures = 0
    first_generation = True

    for path in inputs:
        image_id = path.stem
        out_dir = args.output / image_id
        for repeat in range(args.repeats):
            telemetry.reset_timings()
            row: dict[str, Any] = {
                "run_id": run_id, "image_id": image_id,
                "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "model": version.get("model"), "model_commit": version.get("model_commit"),
                "gpu_name": env["gpu_name"], "vram_gb": env["vram_gb"],
                "cuda_version": env["cuda_version"], "torch_version": env["torch_version"],
                "dtype": version.get("dtype"), "preset": config.quality,
                "mc_resolution": config.mc_resolution,
                "run_type": "", "load_ms": "",
                "preprocess": "pipeline-v1",
            }
            entry = {"image_id": image_id, "input_path": str(path), "success": False}
            try:
                image = open_image(path, config.limits)
                row["input_w"], row["input_h"] = image.size
                # "cold" = first call that actually reaches the model; a file rejected before
                # inference must not consume it, or the real cold run gets labelled warm.
                row["run_type"] = "cold" if first_generation else "warm"
                row["load_ms"] = load_ms if first_generation else ""
                first_generation = False
                result = adapter.generate(image, out_dir, config, telemetry)
            except GenerationError as exc:
                failures += 1
                row.update(success=False, error_code=exc.code)
                entry.update(error_code=exc.code, error_message=str(exc))
                print(f"[FAIL] {image_id}: [{exc.code}] {exc}", file=sys.stderr)
                if exc.code == "cuda_oom":
                    telemetry.reset_peak_memory()
            else:
                t = result.timings_ms
                e2e = sum(t.get(k, 0.0) for k in ("preprocessing", "inference", "mesh_extraction", "export"))
                row.update(
                    preprocessing_ms=t.get("preprocessing"), inference_ms=t.get("inference"),
                    mesh_extraction_ms=t.get("mesh_extraction"), export_ms=t.get("export"),
                    end_to_end_ms=round(e2e, 3),
                    peak_memory_allocated_mb=result.peak_memory_allocated_mb,
                    peak_memory_reserved_mb=result.peak_memory_reserved_mb,
                    output_bytes=result.mesh.bytes, output_vertices=result.mesh.vertices,
                    output_faces=result.mesh.faces,
                    has_color=result.mesh.has_vertex_colors or result.mesh.has_texture,
                    success=True, error_code="",
                    segmentation=result.preprocess_info.get("segmentation_used"),
                    foreground_fraction=result.preprocess_info.get("foreground_fraction"),
                    object_fill=result.preprocess_info.get("object_fill"),
                )
                entry.update(mesh_path=str(result.mesh_path), success=True,
                             vertices=result.mesh.vertices, faces=result.mesh.faces,
                             bytes=result.mesh.bytes, end_to_end_ms=round(e2e, 1))
                meta = {"image_id": image_id, "input_path": str(path), "run_id": run_id,
                        "run_type": row["run_type"], "config": config.to_dict(),
                        "model": version, "environment": env, "timings_ms": t,
                        "load_ms": row["load_ms"] or None,
                        "peak_memory_allocated_mb": result.peak_memory_allocated_mb,
                        "peak_memory_reserved_mb": result.peak_memory_reserved_mb,
                        "mesh": result.mesh.to_dict(), "preprocess": result.preprocess_info,
                        "warnings": result.warnings}
                (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                vram = (f"  peak={result.peak_memory_allocated_mb:.0f}/{result.peak_memory_reserved_mb:.0f} MiB"
                        if result.peak_memory_allocated_mb is not None else "")
                print(f"[ ok ] {image_id} ({row['run_type']}) {e2e:.0f} ms  "
                      f"{result.mesh.vertices} v / {result.mesh.faces} f{vram} -> {result.mesh_path}")
                for warning in result.warnings:
                    print(f"[warn] {image_id}: {warning}", file=sys.stderr)
            rows.append(row)
            if repeat == args.repeats - 1:
                manifest.append(entry)

    adapter.close()
    append_rows(results_csv, rows)
    with open(args.output / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(manifest)

    ok = sum(1 for m in manifest if m["success"])
    print(f"[done] {ok}/{len(manifest)} images succeeded; rows -> {results_csv}; "
          f"manifest -> {args.output / 'manifest.csv'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
