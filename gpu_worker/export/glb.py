"""Mesh export (atomic) and validation.

A mesh only counts as produced when the file on disk re-loads with >0 vertices and
faces, finite bounds and a non-zero size. That check runs on the written file, not the
in-memory object, so a bad serializer or a truncated write is caught too.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

SUPPORTED_FORMATS = ("glb", "obj")


class MeshValidationError(Exception):
    pass


@dataclass
class MeshReport:
    path: str
    format: str
    bytes: int
    sha256: str
    vertices: int
    faces: int
    bounds_min: list[float]
    bounds_max: list[float]
    extents: list[float]
    has_vertex_colors: bool
    has_texture: bool
    watertight: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def gltf_orientation(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """TripoSR frame -> glTF (+Y up, viewer looks down -Z). Same rotations as TripoSR's demo."""
    mesh = mesh.copy()
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    return mesh


def export_mesh(mesh: trimesh.Trimesh, path: str | Path) -> Path:
    """Write via a temp file in the same directory, then atomically rename into place."""
    path = Path(path)
    fmt = path.suffix.lstrip(".").lower()
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"unsupported mesh format {fmt!r}; use one of {SUPPORTED_FORMATS}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        data = mesh.export(file_type=fmt)
        if isinstance(data, str):
            data = data.encode("utf-8")
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_mesh_file(path: str | Path) -> MeshReport:
    path = Path(path)
    if not path.is_file():
        raise MeshValidationError(f"mesh file missing: {path}")
    size = path.stat().st_size
    if size == 0:
        raise MeshValidationError(f"mesh file is empty (0 bytes): {path}")

    try:
        loaded = trimesh.load(path, force="mesh", process=False)
    except Exception as exc:
        raise MeshValidationError(f"mesh file could not be parsed: {exc}") from exc

    vertices = np.asarray(loaded.vertices)
    faces = np.asarray(loaded.faces)
    if len(vertices) == 0 or len(faces) == 0:
        raise MeshValidationError(f"mesh has no geometry ({len(vertices)} vertices, {len(faces)} faces)")
    if not np.isfinite(vertices).all():
        raise MeshValidationError("mesh has non-finite vertex coordinates")

    bounds = loaded.bounds
    visual = loaded.visual
    has_texture = getattr(visual, "kind", None) == "texture" and getattr(
        getattr(visual, "material", None), "image", None) is not None
    has_colors = getattr(visual, "kind", None) == "vertex"
    # GLB stores TripoSR's vertex colors as COLOR_0; trimesh may surface them either way.
    if not has_colors and getattr(visual, "kind", None) == "texture":
        has_colors = "color" in getattr(loaded, "vertex_attributes", {})

    return MeshReport(
        path=str(path),
        format=path.suffix.lstrip(".").lower(),
        bytes=size,
        sha256=_sha256(path),
        vertices=len(vertices),
        faces=len(faces),
        bounds_min=[round(float(v), 6) for v in bounds[0]],
        bounds_max=[round(float(v), 6) for v in bounds[1]],
        extents=[round(float(v), 6) for v in loaded.extents],
        has_vertex_colors=bool(has_colors),
        has_texture=bool(has_texture),
        watertight=bool(loaded.is_watertight),
    )
