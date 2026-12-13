"""CPU mesh preview renderer for contact sheets (no OpenGL, works on any machine).

Painter's algorithm with OpenCV: back faces culled, triangles drawn far-to-near, flat
Lambert shading multiplied by the vertex colour. Not a viewer (that's week 7). It exists
so the preprocessing ablation and quality reports can put meshes next to their inputs.

Input meshes are assumed to be in glTF convention (+Y up, front faces +Z).
"""
from __future__ import annotations

import cv2
import numpy as np
import trimesh

VIEWS = {"front": (0.0, 0.0), "three_quarter": (35.0, 20.0), "side": (90.0, 0.0)}
LIGHT = np.array([0.35, 0.55, 0.75])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def _rotation(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    return rx @ ry


def _face_colors(mesh: trimesh.Trimesh) -> np.ndarray:
    visual = mesh.visual
    try:
        if visual.kind == "texture":
            visual = visual.to_color()
        vc = np.asarray(visual.vertex_colors)[:, :3].astype(np.float32)
        if len(vc) == len(mesh.vertices):
            return vc[mesh.faces].mean(axis=1)
    except (AttributeError, IndexError, TypeError, ValueError):
        pass  # no usable colour information: fall back to neutral clay below
    return np.full((len(mesh.faces), 3), 190.0, np.float32)


def render_preview(mesh: trimesh.Trimesh, size: int = 256, view: str = "three_quarter",
                   background: tuple[int, int, int] = (245, 245, 245)) -> np.ndarray:
    """Return an RGB uint8 image of the mesh from a named view."""
    image = np.empty((size, size, 3), np.uint8)
    image[:] = background
    if len(mesh.faces) == 0:
        return image
    yaw, pitch = VIEWS[view]
    verts = (np.asarray(mesh.vertices, np.float64) - mesh.bounds.mean(axis=0)) @ _rotation(yaw, pitch).T
    extent = np.abs(verts[:, :2]).max() or 1.0
    scale = 0.45 * size / extent
    xy = np.empty((len(verts), 2), np.float64)
    xy[:, 0] = size / 2 + verts[:, 0] * scale
    xy[:, 1] = size / 2 - verts[:, 1] * scale  # image y grows downward

    tri = verts[mesh.faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    visible = (normals[:, 2] > 0) & (lengths > 0)  # camera looks down -Z
    if not visible.any():
        return image
    normals = normals[visible] / lengths[visible, None]
    shade = 0.25 + 0.75 * np.clip(normals @ LIGHT, 0.0, 1.0)
    colors = np.clip(_face_colors(mesh)[visible] * shade[:, None], 0, 255).astype(np.uint8)
    depth = tri[visible][:, :, 2].mean(axis=1)
    pts = np.round(xy[mesh.faces[visible]] * 16).astype(np.int32)  # 4 fractional bits

    order = np.argsort(depth)  # far (small z) first
    bgr = image[:, :, ::-1].copy()
    for i in order:
        c = colors[i]
        cv2.fillConvexPoly(bgr, pts[i], (int(c[2]), int(c[1]), int(c[0])), cv2.LINE_AA, 4)
    return bgr[:, :, ::-1].copy()


def render_views(path_or_mesh, size: int = 256, views: tuple[str, ...] = ("front", "three_quarter")) -> np.ndarray:
    """Load a mesh file (or take a mesh) and return the views side by side, RGB uint8."""
    mesh = path_or_mesh
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.load(path_or_mesh, force="mesh", process=False)
    return np.hstack([render_preview(mesh, size, v) for v in views])
