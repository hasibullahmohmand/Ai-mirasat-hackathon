"""Fit observed geometry while preserving the editable vertex correspondence."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from backend.geometry.canonical_head import CanonicalHeadTemplate
from backend.geometry.mesh_validation import compute_vertex_normals


def limit_mesh_deformation(
    base: np.ndarray, proposed: np.ndarray, faces: np.ndarray,
) -> np.ndarray:
    """Back off a fit that flips triangles or severely compresses or stretches edges."""
    triangles = base[faces]
    edges = np.roll(triangles, -1, axis=1) - triangles
    lengths = np.linalg.norm(edges, axis=2)
    normals = np.cross(edges[:, 0], -edges[:, 2])
    valid = (lengths.min(axis=1) > 1e-4) & (np.linalg.norm(normals, axis=1) > 1e-5)
    delta = proposed - base
    # Ignoring baseline degeneracies avoids letting a UV seam veto an otherwise valid fit.
    for strength in (1.0, 0.75, 0.5, 0.25, 0.125, 0.0625):
        result = base + strength * delta
        if not np.isfinite(result).all():
            break
        triangles = result[faces]
        new_edges = np.roll(triangles, -1, axis=1) - triangles
        ratio = np.linalg.norm(new_edges[valid], axis=2) / lengths[valid]
        new_normals = np.cross(new_edges[valid, 0], -new_edges[valid, 2])
        if (
            np.all((ratio >= 0.50) & (ratio <= 1.8))
            and np.all(np.einsum("ij,ij->i", normals[valid], new_normals) > 0)
        ):
            return result.astype(np.float32)
    return base.astype(np.float32, copy=True)


def register_arbitrary_mesh_to_canonical(
    source_vertices: np.ndarray,
    template: CanonicalHeadTemplate,
    max_correspondence_dist_mm: float = 18.0,
    *,
    fitted_vertices: np.ndarray | None = None,
    region_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Follow nearby surface samples along template normals while keeping vertex order."""
    base = template.vertices if fitted_vertices is None else fitted_vertices
    source = np.asarray(source_vertices, dtype=np.float64)
    source = source[np.isfinite(source).all(axis=1)]
    if len(source) < 3:
        return base.copy()

    indices = np.flatnonzero(template.face_mask if region_weight is None else region_weight > 0.01)
    vertices = base[indices]
    normals = compute_vertex_normals(base, template.faces)[indices]
    distances, nearest = cKDTree(source).query(vertices, k=min(24, len(source)))
    offsets = source[nearest] - vertices[:, None, :]
    normal_offset = np.einsum("ijk,ik->ij", offsets, normals)
    tangent_distance_sq = np.maximum(0.0, distances**2 - normal_offset**2)
    weights = np.exp(-0.5 * (tangent_distance_sq / 3.5**2 + normal_offset**2 / 6.0**2))
    weights *= distances < max_correspondence_dist_mm

    displacement = (weights * normal_offset).sum(axis=1) / np.maximum(2.0, weights.sum(axis=1))
    # Fade into the unobserved head rather than drawing an abrupt line along the mask.
    if region_weight is None and np.any(~template.face_mask):
        distance_to_unobserved, _ = cKDTree(base[~template.face_mask]).query(vertices)
        influence = np.clip(distance_to_unobserved / 16.0, 0.0, 1.0)
    else:
        influence = 1.0 if region_weight is None else region_weight[indices]
    candidate = base.copy()
    candidate[indices] += normals * (influence * np.clip(displacement, -8.0, 8.0))[:, None]
    return limit_mesh_deformation(base, candidate, template.faces)
