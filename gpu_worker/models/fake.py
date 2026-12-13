"""Deterministic fake adapter: CPU only, no torch, no weights.

Produces a vertex-colored mesh whose shape and size depend on the input image, so
CLI, export, validation and (later) API/queue tests run in CI exactly like the real
path. Never used for reported results.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from gpu_worker.config import GenerationConfig
from gpu_worker.export.glb import MeshValidationError, export_mesh, validate_mesh_file
from gpu_worker.metrics.telemetry import Telemetry
from gpu_worker.models.adapter import (
    GenerationError,
    GenerationResult,
    PreprocessorCache,
    preprocess_or_raise,
)


class FakeAdapter:
    name = "fake"

    def __init__(self) -> None:
        self._loaded = False
        self._pre = PreprocessorCache()

    def load(self, config: GenerationConfig, telemetry: Telemetry) -> None:
        with telemetry.stage("load"):
            self._pre.get(config.preprocess)  # warm the default segmenter once
            self._loaded = True

    def close(self) -> None:
        self._loaded = False
        self._pre.clear()

    def version_info(self) -> dict[str, Any]:
        return {"model": self.name, "model_commit": "fake", "marching_cubes": "n/a", "dtype": "n/a"}

    def generate(self, image, output_dir: Path, config: GenerationConfig,
                 telemetry: Telemetry) -> GenerationResult:
        if not self._loaded:
            raise RuntimeError("call load() before generate()")
        output_dir.mkdir(parents=True, exist_ok=True)

        with telemetry.stage("preprocessing"):
            pre = preprocess_or_raise(self._pre.get(config.preprocess), image, output_dir)
            rgb = np.asarray(pre.image.convert("RGB"))
            obj = rgb[np.asarray(pre.mask) > 128]

        with telemetry.stage("inference"):
            # A pitch-black object stands in for "model produced nothing" in tests.
            if obj.size == 0 or np.percentile(obj, 95) < 10:  # ignore anti-aliased rim pixels
                raise GenerationError("empty_mesh", "fake model: no geometry for a black object")
            digest = hashlib.sha256(obj.tobytes()).digest()
            subdivisions = {"fast": 2, "default": 3, "high": 4}[config.quality]
            mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=0.5)
            stretch = 0.6 + np.frombuffer(digest[:3], dtype=np.uint8) / 255.0  # per-image aspect
            mesh.apply_scale(stretch)

        with telemetry.stage("mesh_extraction"):
            mean_color = obj.reshape(-1, 3).mean(axis=0)
            shade = (mesh.vertices[:, 1:2] - mesh.vertices[:, 1].min()) / max(mesh.extents[1], 1e-6)
            colors = np.clip(mean_color * (0.6 + 0.4 * shade), 0, 255).astype(np.uint8)
            mesh.visual.vertex_colors = np.hstack([colors, np.full((len(colors), 1), 255, np.uint8)])

        with telemetry.stage("export"):
            try:
                path = export_mesh(mesh, output_dir / f"mesh.{config.output_format}")
                report = validate_mesh_file(path)
            except (MeshValidationError, ValueError, OSError) as exc:
                raise GenerationError("export_failed", str(exc)) from exc

        return GenerationResult(mesh_path=path, processed_input_path=Path(pre.paths["image"]),
                                mesh=report, timings_ms=dict(telemetry.timings_ms),
                                warnings=list(pre.warnings), preprocess_info=pre.info)
