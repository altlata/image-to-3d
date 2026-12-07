"""The scikit-image shim must match the torchmcubes contract TripoSR relies on."""
import numpy as np
import pytest
import trimesh

from gpu_worker.models.mcubes_shim import marching_cubes_numpy


def _sphere_field(res: int = 64, radius: float = 0.35) -> np.ndarray:
    """Positive inside a sphere, like TripoSR's level after its double negation."""
    axis = np.linspace(0.0, 1.0, res)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    return radius - np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2)


def _as_triposr_would(verts: np.ndarray, res: int) -> np.ndarray:
    # tsr/models/isosurface.py: v_pos = v_pos[..., [2, 1, 0]] / (resolution - 1)
    return verts[:, [2, 1, 0]] / (res - 1.0)


def test_sphere_has_outward_normals_and_correct_volume() -> None:
    res, radius = 64, 0.35
    verts, faces = marching_cubes_numpy(_sphere_field(res, radius), 0.0)
    mesh = trimesh.Trimesh(_as_triposr_would(verts, res), faces, process=False)
    assert mesh.is_watertight
    assert mesh.volume > 0, "faces must be wound outward (positive signed volume)"
    assert mesh.volume == pytest.approx(4 / 3 * np.pi * radius**3, rel=0.03)


def test_vertex_columns_are_in_torchmcubes_order() -> None:
    # Field that is "inside" only for small dim0 index: after TripoSR's reorder, x must be small.
    res = 32
    field = np.zeros((res, res, res), np.float32) - 1.0
    field[2:8, 8:24, 8:24] = 1.0
    verts, _ = marching_cubes_numpy(field, 0.0)
    v = _as_triposr_would(verts, res)
    assert v[:, 0].max() < 0.3          # dim0 extent (2..8) -> x after reorder
    assert v[:, 1].min() > 0.15 and v[:, 2].min() > 0.15


def test_no_surface_returns_empty_arrays() -> None:
    verts, faces = marching_cubes_numpy(np.full((8, 8, 8), -1.0), 0.0)
    assert verts.shape == (0, 3) and faces.shape == (0, 3)
    assert faces.dtype == np.int64
