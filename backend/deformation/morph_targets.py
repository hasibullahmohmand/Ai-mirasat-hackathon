"""Real-time millimeter/degree nose mesh deformation matching the frontend TypeScript engine."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import yaml

from backend.config import get_settings
from backend.schemas.reconstruction import NoseToolSpec


@lru_cache(maxsize=1)
def load_tool_specs() -> list[NoseToolSpec]:
    path = get_settings().configs_dir / "deformation.yaml"
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return [NoseToolSpec(**item) for item in data.get("tools", [])]


def _sign_x_smooth(x: np.ndarray, mid_x: float) -> np.ndarray:
    rel = x - mid_x
    # Smooth sign over [-1.5, +1.5] mm so midline never folds
    return np.tanh(rel / 1.8).astype(np.float32)


def apply_nose_deformation(
    base_vertices: np.ndarray,
    weights_payload: dict[str, Any],
    changes: dict[str, float],
    faces: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Apply all 12 nose deformations cumulatively on `base_vertices` (immutable baseline, in mm).
    Returns (edited_vertices, warnings).
    """
    v0 = np.asarray(base_vertices, dtype=np.float32)
    weights: dict[str, np.ndarray] = {
        k: np.asarray(arr, dtype=np.float32) for k, arr in weights_payload["weights"].items()
    }
    anchors = weights_payload["anchors"]
    mid_x = float(anchors.get("facial_mid_x", [0.0])[0])
    tip_pivot = np.asarray(anchors["tip_pivot"], dtype=np.float32)
    nose_len_dir = np.asarray(anchors["nose_len_dir"], dtype=np.float32)
    midline_dev_x = np.asarray(weights_payload["midline_deviation_x"], dtype=np.float32)

    specs = {t.id: t for t in load_tool_specs()}
    # Clamp slider values safely to valid tool ranges
    s = {
        tid: float(np.clip(changes.get(tid, spec.default), spec.min, spec.max))
        for tid, spec in specs.items()
    }

    delta = np.zeros_like(v0, dtype=np.float32)
    sign_x = _sign_x_smooth(v0[:, 0], mid_x)

    # 1. Dorsal hump (mm along outward dorsal normal perpendicular to nasion->tip [0, +0.55, +0.835])
    if abs(s["dorsal_hump"]) > 1e-5:
        w = weights["dorsal_hump"][:, None]
        d_dir = np.array([0.0, 0.55, 0.835], dtype=np.float32)
        delta += w * (s["dorsal_hump"] * d_dir[None, :])

    # 2. Tip projection (mm along +Z anterior axis)
    if abs(s["tip_projection"]) > 1e-5:
        w = weights["tip_projection"]
        delta[:, 2] += w * s["tip_projection"]

    # 4. Tip width (symmetric mm total width change -> 0.5*s per side)
    if abs(s["tip_width"]) > 1e-5:
        w = weights["tip_width"]
        delta[:, 0] += w * sign_x * (0.5 * s["tip_width"])

    # 5. Alar base width (symmetric mm total width change -> 0.5*s per side)
    if abs(s["alar_base_width"]) > 1e-5:
        w = weights["alar_base_width"]
        delta[:, 0] += w * sign_x * (0.5 * s["alar_base_width"])

    # 6. Bridge width (symmetric mm total width change -> 0.5*s per side)
    if abs(s["bridge_width"]) > 1e-5:
        w = weights["bridge_width"]
        delta[:, 0] += w * sign_x * (0.5 * s["bridge_width"])

    # 7. Radix height (mm along +Z anterior axis)
    if abs(s["radix_height"]) > 1e-5:
        w = weights["radix_height"]
        delta[:, 2] += w * s["radix_height"]

    # 8. Nose length (mm along radix-to-tip axis)
    if abs(s["nose_length"]) > 1e-5:
        w = weights["nose_length"][:, None]
        delta += w * (s["nose_length"] * nose_len_dir[None, :])

    # 9. Columella (mm inferior-anterior show [0, -0.75, +0.66])
    if abs(s["columella"]) > 1e-5:
        w = weights["columella"][:, None]
        c_dir = np.array([0.0, -0.75, 0.6614], dtype=np.float32)
        delta += w * (s["columella"] * c_dir[None, :])

    # 10. Nostril flare (symmetric mm lateral + slight anterior rim flare)
    if abs(s["nostril_flare"]) > 1e-5:
        w = weights["nostril_flare"]
        delta[:, 0] += w * sign_x * (0.5 * s["nostril_flare"])
        delta[:, 2] += w * (0.18 * s["nostril_flare"])

    # 11. Crooked nose correction (±5 mm lateral shift of the nasal pyramid)
    if abs(s["crooked_nose_correction"]) > 1e-5:
        w = weights["crooked_nose_correction"]
        delta[:, 0] += w * s["crooked_nose_correction"]

    # 12. Supratip break (mm along +Z)
    if abs(s["supratip_break"]) > 1e-5:
        w = weights["supratip_break"]
        delta[:, 2] += w * s["supratip_break"]

    v_after_trans = v0 + delta

    # 3. Tip rotation (±15° around lateral X-axis passing through tip_pivot)
    # Positive tip rotation lifts tip upward (+Y) -> negative rotation angle around +X axis
    if abs(s["tip_rotation"]) > 1e-5:
        w_rot = weights["tip_rotation"]
        theta = -np.deg2rad(s["tip_rotation"]) * w_rot  # (N,)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        rel = v_after_trans - tip_pivot[None, :]
        y_rot = rel[:, 1] * cos_t - rel[:, 2] * sin_t
        z_rot = rel[:, 1] * sin_t + rel[:, 2] * cos_t
        v_edited = v_after_trans.copy()
        v_edited[:, 1] = tip_pivot[1] + y_rot
        v_edited[:, 2] = tip_pivot[2] + z_rot
    else:
        v_edited = v_after_trans

    warnings: list[str] = []
    max_disp = float(np.max(np.linalg.norm(v_edited - v0, axis=1))) if len(v0) else 0.0
    if max_disp > 11.5:
        warnings.append(
            f"Combined nasal displacement ({max_disp:.1f} mm) is large; inspect side & bottom views for anatomical realism."
        )

    if faces is not None and len(faces) > 0:
        # Check for inverted triangles / fold-over on nasal region
        tris = np.asarray(faces, dtype=np.int32)
        e1_0 = v0[tris[:, 1]] - v0[tris[:, 0]]
        e2_0 = v0[tris[:, 2]] - v0[tris[:, 0]]
        n_0 = np.cross(e1_0, e2_0)

        e1_1 = v_edited[tris[:, 1]] - v_edited[tris[:, 0]]
        e2_1 = v_edited[tris[:, 2]] - v_edited[tris[:, 0]]
        n_1 = np.cross(e1_1, e2_1)
        flipped = np.sum(np.sum(n_0 * n_1, axis=1) <= 0.0)
        if int(flipped) > 0:
            warnings.append(
                f"Detected {int(flipped)} folded/inverted surface triangles at extreme slider combination."
            )

    return v_edited.astype(np.float32), warnings
