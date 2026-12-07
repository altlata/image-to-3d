"""Drop-in replacement for the `torchmcubes` package, backed by scikit-image.

TripoSR imports `from torchmcubes import marching_cubes`. torchmcubes must be compiled
from source (CMake + C++ compiler, plus the CUDA toolkit for the GPU path), which is the
most common install failure on Windows. Marching cubes runs once per mesh on a 256^3 grid,
so a CPU implementation costs well under a second next to the network itself.

Contract reproduced (as used by tsr.models.isosurface.MarchingCubeHelper):
    verts, faces = marching_cubes(volume: Tensor[D0, D1, D2], threshold: float)
    verts: float32 [N, 3] in voxel index units, columns ordered (dim2, dim1, dim0)
           -- TripoSR immediately reorders them with v[..., [2, 1, 0]]
    faces: int64 [M, 3], wound so normals point out of the region where volume > threshold
"""
from __future__ import annotations

import sys
import types

import numpy as np


def marching_cubes_numpy(volume: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    from skimage import measure

    volume = np.ascontiguousarray(volume, dtype=np.float32)
    if not (volume.min() <= threshold <= volume.max()):
        # No surface crosses the threshold: return an empty mesh like torchmcubes does.
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64)
    verts, faces, _normals, _values = measure.marching_cubes(
        volume, level=threshold, gradient_direction="descent"
    )
    # scikit-image's triangles come out with inward-facing winding for a "positive inside"
    # field (negative signed volume; see tests/unit/test_mcubes_shim.py), so reverse them.
    faces = faces[:, ::-1]
    verts = verts[:, ::-1].astype(np.float32)  # (d0, d1, d2) -> (d2, d1, d0), torchmcubes order
    return np.ascontiguousarray(verts), np.ascontiguousarray(faces, dtype=np.int64)


def marching_cubes(volume, threshold: float):  # torch.Tensor in, torch.Tensor out
    import torch

    verts, faces = marching_cubes_numpy(volume.detach().float().cpu().numpy(), float(threshold))
    return torch.from_numpy(verts), torch.from_numpy(faces)


def install_if_missing() -> bool:
    """Register this module as `torchmcubes` unless the real package imports. Returns True if shimmed."""
    try:
        import torchmcubes  # noqa: F401
        return False
    except ImportError:
        pass
    module = types.ModuleType("torchmcubes")
    module.marching_cubes = marching_cubes  # type: ignore[attr-defined]
    module.__dict__["__shim__"] = "gpu_worker.models.mcubes_shim (scikit-image)"
    sys.modules["torchmcubes"] = module
    return True
