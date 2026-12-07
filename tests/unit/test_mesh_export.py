"""Export is atomic and validation inspects the file actually written."""
import numpy as np
import pytest
import trimesh

from gpu_worker.export.glb import (
    MeshValidationError,
    export_mesh,
    gltf_orientation,
    validate_mesh_file,
)


def _colored_box() -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=(1.0, 2.0, 3.0))
    mesh.visual.vertex_colors = np.tile([200, 100, 50, 255], (len(mesh.vertices), 1)).astype(np.uint8)
    return mesh


@pytest.mark.parametrize("fmt", ["glb", "obj"])
def test_export_and_validate_roundtrip(tmp_path, fmt) -> None:
    path = export_mesh(_colored_box(), tmp_path / f"mesh.{fmt}")
    report = validate_mesh_file(path)
    assert report.vertices > 0 and report.faces == 12
    assert report.bytes == path.stat().st_size > 0
    assert report.extents == pytest.approx([1.0, 2.0, 3.0])
    assert len(report.sha256) == 64
    assert not list(tmp_path.glob(".*.tmp")), "temp file must not be left behind"


def test_glb_keeps_vertex_colors(tmp_path) -> None:
    report = validate_mesh_file(export_mesh(_colored_box(), tmp_path / "mesh.glb"))
    assert report.has_vertex_colors


def test_zero_byte_file_is_rejected(tmp_path) -> None:
    empty = tmp_path / "mesh.glb"
    empty.write_bytes(b"")
    with pytest.raises(MeshValidationError, match="0 bytes"):
        validate_mesh_file(empty)


def test_corrupt_file_is_rejected(tmp_path) -> None:
    bad = tmp_path / "mesh.glb"
    bad.write_bytes(b"glTF" + b"\x00" * 20)
    with pytest.raises(MeshValidationError):
        validate_mesh_file(bad)


def test_missing_file_is_rejected(tmp_path) -> None:
    with pytest.raises(MeshValidationError, match="missing"):
        validate_mesh_file(tmp_path / "nope.glb")


def test_unsupported_format(tmp_path) -> None:
    with pytest.raises(ValueError):
        export_mesh(_colored_box(), tmp_path / "mesh.fbx")


def test_gltf_orientation_moves_triposr_z_up_to_y_up() -> None:
    # A tall thin box along TripoSR's +Z ends up along glTF's Y axis.
    tall = trimesh.creation.box(extents=(0.1, 0.1, 1.0))
    rotated = gltf_orientation(tall)
    assert rotated.extents == pytest.approx([0.1, 1.0, 0.1], abs=1e-6)
    assert tall.extents == pytest.approx([0.1, 0.1, 1.0])  # original untouched
