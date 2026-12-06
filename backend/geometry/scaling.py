"""Physical millimeter scale calibration using metric priors or inter-pupillary distance."""

from __future__ import annotations

import numpy as np


def calibrate_scale_to_mm(
    vertices: np.ndarray,
    landmarks_3d: dict[str, np.ndarray] | None = None,
    known_scale_to_mm: float | None = None,
    default_ipd_mm: float = 63.0,
) -> tuple[np.ndarray, dict[str, np.ndarray], float, bool]:
    """
    Convert mesh coordinates into millimeters.
    If `known_scale_to_mm` is supplied (e.g. MapAnything metric output), mark calibrated=True.
    Otherwise calibrate via anatomical inter-pupillary distance (63.0 mm default) or head width.

    Returns (scaled_vertices, scaled_landmarks_3d, scale_factor_applied, calibrated).
    """
    verts = vertices.astype(np.float32, copy=True)
    lms = {k: np.asarray(v, dtype=np.float32).copy() for k, v in (landmarks_3d or {}).items()}

    if known_scale_to_mm is not None and known_scale_to_mm > 0.0:
        verts *= float(known_scale_to_mm)
        for k in lms:
            lms[k] *= float(known_scale_to_mm)
        return verts, lms, float(known_scale_to_mm), True

    scale = 1.0
    if lms and all(
        k in lms for k in ("eye_right_outer", "eye_right_inner", "eye_left_inner", "eye_left_outer")
    ):
        r_eye = 0.5 * (lms["eye_right_outer"] + lms["eye_right_inner"])
        l_eye = 0.5 * (lms["eye_left_outer"] + lms["eye_left_inner"])
        ipd = float(np.linalg.norm(l_eye - r_eye))
        if ipd > 1e-4:
            scale = default_ipd_mm / ipd
    else:
        # Fallback: typical adult cranial breadth ~ 148 mm
        span_x = float(np.percentile(verts[:, 0], 98) - np.percentile(verts[:, 0], 2))
        if span_x > 1e-4:
            scale = 148.0 / span_x

    verts *= float(scale)
    for k in lms:
        lms[k] *= float(scale)
    return verts.astype(np.float32), lms, float(scale), False
