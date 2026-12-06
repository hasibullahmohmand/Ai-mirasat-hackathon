"""Mesh integrity cleanup, normal calculation, and geometry quality diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass
class MeshValidationStats:
    vertex_count: int
    triangle_count: int
    invalid_triangles: int
    disconnected_components_removed: int
    completeness_score: float
    watertight: bool


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray, *, weld_seams: bool = False) -> np.ndarray:
    """Compute smooth area-weighted vertex normals (N, 3) float32."""
    v = vertices.astype(np.float64)
    f = faces.astype(np.int64)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)  # area-weighted

    if weld_seams:
        unique, original = np.unique(v, axis=0, return_inverse=True)
        original = original.ravel()
        normals = np.zeros_like(unique)
        corners = original[f]
    else:
        normals = np.zeros_like(v)
        corners = f
    for corner in corners.T:
        np.add.at(normals, corner, face_normals)
    if weld_seams:
        normals = normals[original]

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1e-8)
    # Fallback outward radial normal for any isolated vertex
    zero_mask = lengths[:, 0] < 1e-7
    if np.any(zero_mask):
        radial = v[zero_mask]
        r_len = np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-8)
        normals[zero_mask] = radial / r_len
    return normals.astype(np.float32)


def clean_and_validate_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None = None,
    keep_topology_fixed: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, MeshValidationStats]:
    """
    Remove NaN/Inf vertices (clamping when keeping topology fixed), detect degenerate triangles,
    optionally strip disconnected components, and recompute normals.
    """
    verts = np.asarray(vertices, dtype=np.float32).copy()
    tris = np.asarray(faces, dtype=np.int32).copy()

    # Repair any non-finite coordinates
    non_finite = ~np.isfinite(verts)
    if np.any(non_finite):
        verts[non_finite] = 0.0

    # Check degenerate triangles
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    degenerate_mask = (~np.isfinite(areas)) | (areas < 1e-7)
    invalid_tris = int(np.sum(degenerate_mask))

    removed_components = 0
    if not keep_topology_fixed:
        if invalid_tris > 0:
            tris = tris[~degenerate_mask]
        mesh = trimesh.Trimesh(vertices=verts, faces=tris, process=False)
        parts = mesh.split(only_watertight=False)
        if len(parts) > 1:
            removed_components = len(parts) - 1
            largest = max(parts, key=lambda m: len(m.faces))
            verts = np.asarray(largest.vertices, dtype=np.float32)
            tris = np.asarray(largest.faces, dtype=np.int32)
            uvs = None

    normals = compute_vertex_normals(verts, tris, weld_seams=uvs is not None)
    completeness = round(max(0.0, 1.0 - (invalid_tris / max(1, len(tris)))), 4)
    watertight = False
    try:
        tm = trimesh.Trimesh(vertices=verts, faces=tris, process=False)
        watertight = bool(tm.is_watertight)
    except Exception:
        pass

    stats = MeshValidationStats(
        vertex_count=int(len(verts)),
        triangle_count=int(len(tris)),
        invalid_triangles=invalid_tris,
        disconnected_components_removed=removed_components,
        completeness_score=completeness,
        watertight=watertight,
    )
    return verts, tris, normals, uvs, stats
