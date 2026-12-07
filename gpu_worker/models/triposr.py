"""TripoSR adapter (week-2 baseline).

Requires the TripoSR source (`tsr` package, not on PyPI). It is found via, in order:
  1. the TRIPOSR_PATH environment variable
  2. <repo>/third_party/TripoSR  (created by scripts/setup_gpu_worker.ps1 / .sh at a pinned commit)

Inference mirrors TripoSR's official run.py @ TRIPOSR_COMMIT so outputs are comparable with
upstream; preprocessing moves to gpu_worker/preprocessing in week 3.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from gpu_worker.config import GenerationConfig
from gpu_worker.export.glb import (
    MeshValidationError,
    export_mesh,
    gltf_orientation,
    validate_mesh_file,
)
from gpu_worker.metrics.telemetry import Telemetry
from gpu_worker.models import mcubes_shim
from gpu_worker.models.adapter import GenerationError, GenerationResult

TRIPOSR_REPO = "https://github.com/VAST-AI-Research/TripoSR"
TRIPOSR_COMMIT = "107cefdc244c39106fa830359024f6a2f1c78871"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _locate_source() -> Path:
    candidates = [os.environ.get("TRIPOSR_PATH"), REPO_ROOT / "third_party" / "TripoSR"]
    for candidate in candidates:
        if candidate and (Path(candidate) / "tsr" / "system.py").is_file():
            return Path(candidate).resolve()
    raise GenerationError(
        "dependency_missing",
        "TripoSR source not found. Run scripts/setup_gpu_worker.ps1 (Windows) or "
        "scripts/setup_gpu_worker.sh, or set TRIPOSR_PATH to a TripoSR checkout.",
    )


def _git_commit(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


class TripoSRAdapter:
    name = "triposr"

    def __init__(self) -> None:
        self._model = None
        self._rembg_session = None
        self._source: Path | None = None
        self._commit: str | None = None
        self._mcubes_backend = "unknown"
        self._torch = None

    # ------------------------------------------------------------------ lifecycle
    def load(self, config: GenerationConfig, telemetry: Telemetry) -> None:
        try:
            import torch
        except ImportError as exc:
            raise GenerationError("dependency_missing", "torch is not installed") from exc
        self._torch = torch

        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise GenerationError("cuda_unavailable",
                                  "device=cuda requested but torch.cuda.is_available() is False")

        self._source = _locate_source()
        self._commit = _git_commit(self._source)
        if str(self._source) not in sys.path:
            sys.path.insert(0, str(self._source))
        self._mcubes_backend = "scikit-image shim" if mcubes_shim.install_if_missing() else "torchmcubes"

        torch.manual_seed(config.seed)  # TripoSR's forward pass is deterministic; set anyway
        with telemetry.stage("load"):
            try:
                from tsr.system import TSR

                model = TSR.from_pretrained(config.model_id, config_name="config.yaml",
                                            weight_name="model.ckpt")
                model.renderer.set_chunk_size(config.chunk_size)
                model.to(config.device)
                model.eval()
            except ImportError as exc:
                raise GenerationError("dependency_missing", f"TripoSR import failed: {exc}") from exc
            except Exception as exc:
                raise GenerationError("model_load_failed", f"{type(exc).__name__}: {exc}") from exc
            self._model = model

            if config.remove_background:
                try:
                    import rembg
                except ImportError as exc:
                    raise GenerationError("dependency_missing", "rembg is not installed") from exc
                self._rembg_session = rembg.new_session()

    def close(self) -> None:
        self._model = None
        self._rembg_session = None
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def version_info(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "model_repo": TRIPOSR_REPO,
            "model_commit": self._commit or TRIPOSR_COMMIT,
            "pinned_commit": TRIPOSR_COMMIT,
            "commit_matches_pin": self._commit == TRIPOSR_COMMIT if self._commit else None,
            "marching_cubes": self._mcubes_backend,
            "dtype": "fp32",
        }

    # ------------------------------------------------------------------ generation
    def _preprocess(self, image, config: GenerationConfig):
        from PIL import Image

        if not config.remove_background:
            return image.convert("RGB")
        from tsr.utils import remove_background, resize_foreground

        rgba = remove_background(image, self._rembg_session)
        if rgba.mode != "RGBA" or rgba.getextrema()[3][1] == 0:
            raise GenerationError("invalid_input", "background removal left no foreground pixels")
        rgba = resize_foreground(rgba, config.foreground_ratio)
        arr = np.asarray(rgba).astype(np.float32) / 255.0
        rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5  # composite on 50% gray
        return Image.fromarray((rgb * 255.0).astype(np.uint8))

    def generate(self, image, output_dir: Path, config: GenerationConfig,
                 telemetry: Telemetry) -> GenerationResult:
        if self._model is None:
            raise RuntimeError("call load() before generate()")
        torch = self._torch
        output_dir.mkdir(parents=True, exist_ok=True)
        telemetry.reset_peak_memory()
        warnings: list[str] = []

        with telemetry.stage("preprocessing"):
            processed = self._preprocess(image, config)
            processed_path = output_dir / "input_processed.png"
            processed.save(processed_path)

        try:
            with telemetry.stage("inference"), torch.no_grad():
                scene_codes = self._model([processed], device=config.device)
            with telemetry.stage("mesh_extraction"):
                meshes = self._model.extract_mesh(scene_codes, True, resolution=config.mc_resolution,
                                                  threshold=config.mc_threshold)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise GenerationError("cuda_oom", "CUDA out of memory; try --quality fast") from exc
        except GenerationError:
            raise
        except Exception as exc:
            raise GenerationError("inference_failed", f"{type(exc).__name__}: {exc}") from exc

        mesh = meshes[0]
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise GenerationError("empty_mesh", "model produced an empty mesh (nothing above threshold)")
        if mesh.is_watertight and mesh.volume < 0:
            # Inward-facing triangles render dark/inside-out; fix regardless of mcubes backend.
            mesh.invert()
            warnings.append("mesh winding was inverted (normals pointed inward); fixed")
        if config.gltf_orientation:
            mesh = gltf_orientation(mesh)

        with telemetry.stage("export"):
            try:
                path = export_mesh(mesh, output_dir / f"mesh.{config.output_format}")
                report = validate_mesh_file(path)
            except (MeshValidationError, ValueError, OSError) as exc:
                raise GenerationError("export_failed", str(exc)) from exc
        if not report.has_vertex_colors and not report.has_texture:
            warnings.append("exported mesh has no color information")

        allocated, reserved = telemetry.peak_memory_mb()
        return GenerationResult(
            mesh_path=path,
            processed_input_path=processed_path,
            mesh=report,
            timings_ms=dict(telemetry.timings_ms),
            peak_memory_allocated_mb=allocated,
            peak_memory_reserved_mb=reserved,
            warnings=warnings,
        )
