"""Model adapter interface. Everything model-specific lives behind it.

    run_model(input_image, output_dir, config) -> GenerationResult

The CLI (week 2) and the RQ worker (week 4) only talk to this module, so swapping
TripoSR for Stable Fast 3D, or for the fake adapter in CI, changes no caller.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

from gpu_worker.config import GenerationConfig
from gpu_worker.metrics.telemetry import Telemetry

if TYPE_CHECKING:
    from PIL import Image

    from gpu_worker.export.glb import MeshReport
    from gpu_worker.preprocessing.pipeline import LoadedImage


class GenerationError(Exception):
    """A failure with a stable, user-safe code (stored in generation_jobs.error_code later)."""

    CODES: ClassVar[frozenset[str]] = frozenset({
        "invalid_input",       # unreadable / unsupported image
        "dependency_missing",  # model code or a library not installed
        "model_load_failed",   # weights/config could not be loaded
        "cuda_unavailable",    # device=cuda requested but no usable GPU
        "cuda_oom",            # out of GPU memory
        "no_foreground",       # segmentation found no object in the photo
        "empty_mesh",          # model produced no geometry
        "export_failed",       # mesh could not be written or failed validation
        "inference_failed",    # anything else raised by the model
    })

    def __init__(self, code: str, message: str) -> None:
        if code not in self.CODES:
            raise ValueError(f"unknown error code {code!r}")
        super().__init__(message)
        self.code = code


@dataclass
class GenerationResult:
    mesh_path: Path
    processed_input_path: Path | None
    mesh: MeshReport
    timings_ms: dict[str, float] = field(default_factory=dict)
    peak_memory_allocated_mb: float | None = None
    peak_memory_reserved_mb: float | None = None
    warnings: list[str] = field(default_factory=list)
    preprocess_info: dict[str, Any] = field(default_factory=dict)


class ModelAdapter(Protocol):
    name: str

    def load(self, config: GenerationConfig, telemetry: Telemetry) -> None:
        """Load weights once per process. Timed as the 'load' stage."""

    def generate(
        self, image: Image.Image | LoadedImage, output_dir: Path, config: GenerationConfig,
        telemetry: Telemetry,
    ) -> GenerationResult:
        """Preprocess, infer, extract and export one mesh into output_dir."""

    def version_info(self) -> dict[str, Any]:
        """Model name, code commit, weight id/checksum: recorded in every benchmark row."""

    def close(self) -> None:
        """Release GPU memory."""


_REGISTRY = {
    "triposr": "gpu_worker.models.triposr:TripoSRAdapter",
    "fake": "gpu_worker.models.fake:FakeAdapter",
}


class PreprocessorCache:
    """One Preprocessor (and its segmentation model) per distinct PreprocessConfig.

    Lets a single loaded model serve several preprocessing variants (ablation) without
    reloading weights, while still loading rembg only once.
    """

    def __init__(self) -> None:
        self._by_config: dict[Any, Any] = {}

    def get(self, config: Any) -> Any:
        from gpu_worker.preprocessing.pipeline import Preprocessor

        if config not in self._by_config:
            pre = Preprocessor(config)
            pre.warm_up()
            self._by_config[config] = pre
        return self._by_config[config]

    def clear(self) -> None:
        self._by_config.clear()


def preprocess_or_raise(preprocessor: Any, image: Any, output_dir: Path) -> Any:
    """Run the CV pipeline, translating its errors into GenerationError codes."""
    from gpu_worker.preprocessing.pipeline import PreprocessError

    try:
        return preprocessor.run(image, output_dir)
    except ImportError as exc:  # e.g. rembg needed for this image but not installed
        raise GenerationError("dependency_missing", str(exc)) from exc
    except PreprocessError as exc:
        code = "no_foreground" if exc.code == "no_foreground" else "invalid_input"
        raise GenerationError(code, f"{exc} [{exc.code}]") from exc


def available_adapters() -> list[str]:
    return sorted(_REGISTRY)


def get_adapter(name: str) -> ModelAdapter:
    """Import lazily so the fake adapter works without torch installed."""
    try:
        target = _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {available_adapters()}") from None
    module_name, class_name = target.split(":")
    return getattr(importlib.import_module(module_name), class_name)()


def run_model(
    input_image: Image.Image | str | Path,
    output_dir: str | Path,
    config: GenerationConfig,
    adapter: ModelAdapter | None = None,
    model: str = "triposr",
    telemetry: Telemetry | None = None,
) -> GenerationResult:
    """One-shot convenience wrapper: load (if needed) and generate a single mesh.

    For many images, call adapter.load() once and adapter.generate() per image instead
    (that is what the CLI and worker do) so weights are not reloaded per request.
    """
    from gpu_worker.preprocessing.io import open_image

    telemetry = telemetry or Telemetry(device=config.device)
    image = open_image(input_image, config.limits) if isinstance(input_image, (str, Path)) else input_image
    if adapter is None:
        adapter = get_adapter(model)
        adapter.load(config, telemetry)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return adapter.generate(image, out, config, telemetry)
