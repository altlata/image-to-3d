"""Generation settings shared by the CLI, the worker and the model adapters."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

from gpu_worker.preprocessing.pipeline import InputLimits, PreprocessConfig

QualityPreset = Literal["fast", "default", "high"]
OutputFormat = Literal["glb", "obj"]

# Marching-cubes grid resolution drives mesh detail, extraction time and VRAM.
# chunk_size bounds how many triplane queries run at once (lower = less VRAM, slower).
QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {"mc_resolution": 128, "chunk_size": 8192},
    "default": {"mc_resolution": 256, "chunk_size": 8192},
    "high": {"mc_resolution": 384, "chunk_size": 4096},
}


@dataclass(frozen=True)
class GenerationConfig:
    device: str = "cuda"
    quality: QualityPreset = "default"
    seed: int = 0
    output_format: OutputFormat = "glb"
    # Week 3: our own CV pipeline (gpu_worker/preprocessing/pipeline.py).
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    limits: InputLimits = field(default_factory=InputLimits)
    # Rotate TripoSR's native frame into glTF's +Y-up convention (same transform as TripoSR's demo).
    gltf_orientation: bool = True
    mc_resolution: int = 256
    chunk_size: int = 8192
    mc_threshold: float = 25.0
    model_id: str = "stabilityai/TripoSR"  # HF repo id or a local directory with config.yaml + model.ckpt

    @classmethod
    def from_preset(cls, quality: QualityPreset = "default", **overrides: Any) -> GenerationConfig:
        if quality not in QUALITY_PRESETS:
            raise ValueError(f"unknown quality preset {quality!r}; choose from {sorted(QUALITY_PRESETS)}")
        return cls(quality=quality, **{**QUALITY_PRESETS[quality], **overrides})

    def with_overrides(self, **overrides: Any) -> GenerationConfig:
        return replace(self, **overrides)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
