"""Anatomical coordinate alignment (+X anatomical left, +Y up, +Z forward) and head centering."""

from __future__ import annotations

import numpy as np


def align_head_to_canonical_axes(
    vertices: np.ndarray,
    landmarks_3d: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """
    Orient and center a 3D head mesh so:
    - +X points toward subject's left (viewer right)
    - +Y points superiorly (up)
    - +Z points anteriorly (toward frontal camera)
    - Origin sits near the anatomical head center between ears/eyes-midface.

    Returns (aligned_vertices, aligned_landmarks_3d, 4x4_transform).
    """
    verts = vertices.astype(np.float32, copy=True)
    lms = {k: np.asarray(v, dtype=np.float32).copy() for k, v in (landmarks_3d or {}).items()}

    T = np.eye(4, dtype=np.float32)

    if lms and all(k in lms for k in ("eye_right_outer", "eye_left_outer", "glabella", "chin")):
        r_eye = lms.get("eye_right_inner", lms["eye_right_outer"])
        l_eye = lms.get("eye_left_inner", lms["eye_left_outer"])
        if "eye_right_outer" in lms and "eye_right_inner" in lms:
            r_eye = 0.5 * (lms["eye_right_outer"] + lms["eye_right_inner"])
        if "eye_left_outer" in lms and "eye_left_inner" in lms:
            l_eye = 0.5 * (lms["eye_left_outer"] + lms["eye_left_inner"])

        x_axis = l_eye - r_eye
        nx = np.linalg.norm(x_axis)
        if nx > 1e-5:
            x_axis = x_axis / nx
        else:
            x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        y_approx = lms["glabella"] - lms["chin"]
        ny = np.linalg.norm(y_approx)
        y_approx = (y_approx / ny) if ny > 1e-5 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

        z_axis = np.cross(x_axis, y_approx)
        nz = np.linalg.norm(z_axis)
        z_axis = (z_axis / nz) if nz > 1e-5 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

        # Ensure +Z points toward the nose tip
        if "nose_tip" in lms:
            eye_mid = 0.5 * (r_eye + l_eye)
            if float(np.dot(lms["nose_tip"] - eye_mid, z_axis)) < 0.0:
                z_axis = -z_axis

        y_axis = np.cross(z_axis, x_axis)
        y_axis /= max(1e-5, float(np.linalg.norm(y_axis)))

        R = np.stack([x_axis, y_axis, z_axis], axis=0)  # rows are new basis axes
        # Center on mid-head behind nasion so orbit controls rotate around head center
        if "nasion" in lms:
            pivot = np.array(
                [
                    0.5 * (r_eye[0] + l_eye[0]),
                    lms["nasion"][1] - 12.0,
                    lms["nasion"][2] - 85.0,
                ],
                dtype=np.float32,
            )
            # Only subtract if pivot is sensible; fallback to vertex centroid
            verts_rot = (verts - pivot[None, :]) @ R.T
            # Re-center centroid in X/Y/Z within reasonable head bounds
            centroid = np.mean(verts_rot, axis=0)
            verts = verts_rot - np.array([centroid[0], centroid[1] + 5.0, centroid[2]], dtype=np.float32)
            shift = pivot
            T[:3, :3] = R
            T[:3, 3] = -(R @ shift) - np.array([centroid[0], centroid[1] + 5.0, centroid[2]], dtype=np.float32)
            for k, pt in lms.items():
                lms[k] = (pt - shift) @ R.T - np.array(
                    [centroid[0], centroid[1] + 5.0, centroid[2]], dtype=np.float32
                )
            return verts.astype(np.float32), lms, T

    centroid = np.mean(verts, axis=0, keepdims=True)
    verts = verts - centroid
    T[:3, 3] = -centroid[0]
    for k, pt in lms.items():
        lms[k] = pt - centroid[0]
    return verts.astype(np.float32), lms, T
