"""Fast per-camera depth buffer generation and occlusion visibility testing."""

from __future__ import annotations

import cv2
import numpy as np

from backend.geometry.registration import CameraView


def render_camera_depth_buffer(
    vertices: np.ndarray,
    faces: np.ndarray,
    cam: CameraView,
    scale_factor: float = 0.5,
) -> tuple[np.ndarray, int, int, float]:
    """
    Render a fast painter's-algorithm Z-buffer for `cam` in image space so self-occluded regions
    (e.g., far side of nose bridge from profile, ears behind cheeks) are cleanly masked out.

    Returns (z_buffer [H_z, W_z] float32, W_z, H_z, actual_scale).
    """
    w_z = max(128, int(round(cam.width * scale_factor)))
    h_z = max(128, int(round(cam.height * scale_factor)))
    sx = w_z / float(cam.width)
    sy = h_z / float(cam.height)

    pts_cam = (cam.R @ vertices.T).T + cam.t[None, :]
    zs = pts_cam[:, 2]
    valid_z = np.maximum(zs, 1.0)
    us = (cam.K[0, 0] * (pts_cam[:, 0] / valid_z) + cam.K[0, 2]) * sx
    vs = (cam.K[1, 1] * (pts_cam[:, 1] / valid_z) + cam.K[1, 2]) * sy

    # Sort triangles back-to-front by average depth so closest triangle overwrites
    f_z = (zs[faces[:, 0]] + zs[faces[:, 1]] + zs[faces[:, 2]]) / 3.0
    valid_tris = np.where((zs[faces[:, 0]] > 10.0) & (zs[faces[:, 1]] > 10.0) & (zs[faces[:, 2]] > 10.0))[0]
    order = valid_tris[np.argsort(-f_z[valid_tris])]

    z_buf = np.full((h_z, w_z), 1e9, dtype=np.float32)
    tri_xy = np.stack([us, vs], axis=-1).astype(np.int32)

    for tri_idx in order:
        i0, i1, i2 = faces[tri_idx]
        poly = np.array([tri_xy[i0], tri_xy[i1], tri_xy[i2]], dtype=np.int32)
        depth_val = float(f_z[tri_idx])
        cv2.fillConvexPoly(z_buf, poly, color=depth_val)

    return z_buf, w_z, h_z, sx
