"""Anatomical rhinoplasty measurements (nasofrontal/nasolabial angles, lengths, widths, displacement)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _angle_deg(a: np.ndarray, vertex: np.ndarray, b: np.ndarray) -> float:
    """Compute interior angle at `vertex` between segments vertex->a and vertex->b in degrees."""
    va = a - vertex
    vb = b - vertex
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-5 or nb < 1e-5:
        return 0.0
    cos_val = float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
    return round(math.degrees(math.acos(cos_val)), 1)


def _extract_metrics_from_landmarks(lms: dict[str, np.ndarray]) -> dict[str, float]:
    glabella = lms["glabella"]
    nasion = lms["nasion"]
    dorsum = lms["dorsum_mid"]
    tip = lms["nose_tip"]
    columella = lms["columella_mid"]
    subnasale = lms["subnasale"]
    upper_lip = lms["upper_lip"]
    alar_r = lms["alar_right"]
    alar_l = lms["alar_left"]
    bridge_r = lms["bridge_right"]
    bridge_l = lms["bridge_left"]

    # Tip width approximated via lateral tip dome offset or 0.56 * alar span if dedicated landmarks absent
    tip_r = lms.get("nostril_right", tip + np.array([-8.0, 0.0, -4.0], dtype=np.float32))
    tip_l = lms.get("nostril_left", tip + np.array([8.0, 0.0, -4.0], dtype=np.float32))

    # Angles projected cleanly onto sagittal YZ plane (eliminates tiny lateral asymmetry jitter)
    def sag(p: np.ndarray) -> np.ndarray:
        return np.array([0.0, p[1], p[2]], dtype=np.float32)

    nasofrontal = _angle_deg(sag(glabella), sag(nasion), sag(dorsum))
    nasolabial = _angle_deg(sag(columella), sag(subnasale), sag(upper_lip))
    nose_length = round(float(np.linalg.norm(tip - nasion)), 1)
    # Goode/standard tip projection: distance from alar-facial crease plane (average alar Z) to tip Z
    alar_plane_z = 0.5 * (float(alar_r[2]) + float(alar_l[2]))
    tip_projection = round(max(0.0, float(tip[2]) - alar_plane_z), 1)
    alar_width = round(float(np.linalg.norm(alar_l - alar_r)), 1)
    bridge_width = round(float(np.linalg.norm(bridge_l - bridge_r)), 1)
    tip_width = round(float(np.linalg.norm(tip_l - tip_r)), 1)

    return {
        "nasofrontal_angle_deg": nasofrontal,
        "nasolabial_angle_deg": nasolabial,
        "nose_length_mm": nose_length,
        "tip_projection_mm": tip_projection,
        "tip_width_mm": tip_width,
        "alar_base_width_mm": alar_width,
        "bridge_width_mm": bridge_width,
    }


def compute_anatomical_measurements(
    base_vertices: np.ndarray,
    edited_vertices: np.ndarray,
    landmark_indices: dict[str, int],
) -> dict[str, Any]:
    """Compute original, modified, delta anatomical metrics + max vertex displacement (mm)."""
    orig_lms = {k: base_vertices[idx] for k, idx in landmark_indices.items()}
    edit_lms = {k: edited_vertices[idx] for k, idx in landmark_indices.items()}

    m_orig = _extract_metrics_from_landmarks(orig_lms)
    m_edit = _extract_metrics_from_landmarks(edit_lms)

    disps = np.linalg.norm(edited_vertices - base_vertices, axis=1)
    max_disp = round(float(np.max(disps)) if len(disps) else 0.0, 2)
    mean_nose_disp = round(float(np.mean(disps[disps > 0.01])) if np.any(disps > 0.01) else 0.0, 2)

    m_orig["max_displacement_mm"] = 0.0
    m_edit["max_displacement_mm"] = max_disp

    delta = {k: round(m_edit[k] - m_orig[k], 2) for k in m_orig}

    return {
        "original": m_orig,
        "modified": m_edit,
        "delta": delta,
        "mean_active_displacement_mm": mean_nose_disp,
    }
