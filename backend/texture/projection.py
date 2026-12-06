"""Vectorized UV surface rasterization (3D positions & normals per texel)."""

from __future__ import annotations

import cv2
import numpy as np


def rasterize_uv_surface_maps(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rasterize mesh triangles into UV space at `resolution x resolution` using fast OpenCV 24-bit
    triangle-ID encoding + vectorized barycentric coordinate interpolation.

    Note on image coordinates:
    UV v=1 is top of image (row=0) in standard OpenGL/glTF textures, so pixel_y = (1 - v) * (H - 1).

    Returns:
    - valid_mask: (H, W) bool
    - pos_map: (H, W, 3) float32 world mm position per valid texel
    - norm_map: (H, W, 3) float32 unit world normal per valid texel
    """
    H = W = int(resolution)
    id_canvas = np.zeros((H, W, 3), dtype=np.uint8)

    # Convert UVs to pixel coordinates
    uv_px = np.empty_like(uvs, dtype=np.float32)
    uv_px[:, 0] = uvs[:, 0] * (W - 1)
    uv_px[:, 1] = (1.0 - uvs[:, 1]) * (H - 1)

    uv_int = np.round(uv_px).astype(np.int32)
    for tri_idx in range(len(faces)):
        i0, i1, i2 = faces[tri_idx]
        # Skip triangles wrapping across UV seam (> 0.45 UV jump)
        if abs(uvs[i0, 0] - uvs[i1, 0]) > 0.45 or abs(uvs[i1, 0] - uvs[i2, 0]) > 0.45:
            continue
        tid = tri_idx + 1
        r = tid & 255
        g = (tid >> 8) & 255
        b = (tid >> 16) & 255
        poly = np.array([uv_int[i0], uv_int[i1], uv_int[i2]], dtype=np.int32)
        cv2.fillConvexPoly(id_canvas, poly, color=(r, g, b))

    tri_id_map = (
        id_canvas[:, :, 0].astype(np.int32)
        | (id_canvas[:, :, 1].astype(np.int32) << 8)
        | (id_canvas[:, :, 2].astype(np.int32) << 16)
    )

    valid_mask = tri_id_map > 0
    ys, xs = np.where(valid_mask)
    tids = tri_id_map[ys, xs] - 1

    tri_verts = faces[tids]
    p0 = uv_px[tri_verts[:, 0]]
    p1 = uv_px[tri_verts[:, 1]]
    p2 = uv_px[tri_verts[:, 2]]
    px_pt = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=-1)

    # Barycentric coordinates in 2D UV pixel space
    v0 = p1 - p0
    v1 = p2 - p0
    v2 = px_pt - p0
    denom = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    safe_denom = np.where(np.abs(denom) < 1e-6, 1.0, denom)

    w1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / safe_denom
    w2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / safe_denom
    w0 = 1.0 - w1 - w2

    # Clamp tiny rasterization edge overshoots
    w0 = np.clip(w0, 0.0, 1.0)
    w1 = np.clip(w1, 0.0, 1.0)
    w2 = np.clip(w2, 0.0, 1.0)
    w_sum = np.maximum(w0 + w1 + w2, 1e-6)
    w0 /= w_sum
    w1 /= w_sum
    w2 /= w_sum

    pos_3d = (
        w0[:, None] * vertices[tri_verts[:, 0]]
        + w1[:, None] * vertices[tri_verts[:, 1]]
        + w2[:, None] * vertices[tri_verts[:, 2]]
    )
    norm_3d = (
        w0[:, None] * normals[tri_verts[:, 0]]
        + w1[:, None] * normals[tri_verts[:, 1]]
        + w2[:, None] * normals[tri_verts[:, 2]]
    )
    norm_len = np.maximum(np.linalg.norm(norm_3d, axis=1, keepdims=True), 1e-6)
    norm_3d /= norm_len

    pos_map = np.zeros((H, W, 3), dtype=np.float32)
    norm_map = np.zeros((H, W, 3), dtype=np.float32)
    pos_map[ys, xs] = pos_3d.astype(np.float32)
    norm_map[ys, xs] = norm_3d.astype(np.float32)

    return valid_mask, pos_map, norm_map
