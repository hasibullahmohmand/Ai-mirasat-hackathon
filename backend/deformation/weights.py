"""Generate per-vertex anatomical weight masks for all 12 rhinoplasty tools."""

from __future__ import annotations

from typing import Any

import numpy as np

from backend.deformation.regions import (
    anisotropic_kernel,
    anisotropic_sculpt_kernel,
    capsule_sculpt_kernel,
    plateau_c2,
    smoothstep,
    wendland_c2,
)


def compute_nose_weights_payload(
    vertices: np.ndarray,
    landmarks_3d: dict[str, np.ndarray],
) -> dict[str, Any]:
    """
    Compute normalized per-vertex weight masks w_k in [0, 1] for all 12 rhinoplasty tools,
    plus anatomical pivot/reference anchors and per-vertex nasal midline deviation.
    All surrounding non-nasal vertices (eyes, cheeks, lips, cranium) strictly receive w = 0.0.
    """
    v = np.asarray(vertices, dtype=np.float32)

    def lm(key: str, default: tuple[float, float, float]) -> np.ndarray:
        if key in landmarks_3d:
            return np.asarray(landmarks_3d[key], dtype=np.float32)
        return np.array(default, dtype=np.float32)

    nasion = lm("nasion", (0.0, 23.0, 95.0))
    dorsum_upper = lm("dorsum_upper", (0.0, 12.0, 102.0))
    dorsum_mid = lm("dorsum_mid", (0.0, 2.0, 108.0))
    supratip = lm("supratip", (0.0, -4.0, 111.0))
    tip = lm("nose_tip", (0.0, -11.5, 116.0))
    columella = lm("columella_mid", (0.0, -17.0, 107.0))
    subnasale = lm("subnasale", (0.0, -21.5, 100.0))
    alar_r = lm("alar_right", (-16.0, -15.5, 99.0))
    alar_l = lm("alar_left", (16.0, -15.5, 99.0))
    eye_r_in = lm("eye_right_inner", (-18.0, 22.0, 86.0))
    eye_l_in = lm("eye_left_inner", (18.0, 22.0, 86.0))
    upper_lip = lm("upper_lip", (0.0, -36.5, 95.0))

    # Facial midline X derived from eyes & upper lip
    facial_mid_x = float(0.25 * (eye_r_in[0] + eye_l_in[0]) + 0.5 * upper_lip[0])
    # Center coordinates relative to facial midline for symmetric masks
    v_rel = v.copy()
    v_rel[:, 0] -= facial_mid_x

    # Hard global nose guard mask: strictly zero near eyes, cheeks, and below upper lip border.
    # Anchor front_guard behind both alar insertions and nasion so wings & upper bridge are never damped.
    alar_mid_y = float(0.5 * (alar_r[1] + alar_l[1]))
    alar_mid_z = float(0.5 * (alar_r[2] + alar_l[2]))
    z_back_ref = min(alar_mid_z, float(nasion[2]))
    eye_guard_r = 1.0 - wendland_c2(np.linalg.norm(v - eye_r_in[None, :], axis=1), 13.5)
    eye_guard_l = 1.0 - wendland_c2(np.linalg.norm(v - eye_l_in[None, :], axis=1), 13.5)
    lip_guard = smoothstep(float(subnasale[1]) - 8.5, float(subnasale[1]) - 0.5, v[:, 1])
    front_guard = smoothstep(z_back_ref - 18.0, z_back_ref - 2.0, v[:, 2])
    nose_envelope = (eye_guard_r * eye_guard_l * lip_guard * front_guard).astype(np.float32)

    # 1. Dorsal hump: pure sin(pi*s) arch (zero inflection points -> no upper bump)
    # spanning from just above nasion to nose_tip, with broad lateral C^2 falloff.
    glabella = lm("glabella", (0.0, 34.0, 96.0))
    bridge_p0 = 0.15 * glabella + 0.85 * nasion
    bridge_p1 = tip.copy()
    bridge_p0[0] = 0.0
    bridge_p1[0] = 0.0
    bridge_vec = (bridge_p1 - bridge_p0).astype(np.float32)
    bridge_len_sq = max(1e-6, float(np.dot(bridge_vec, bridge_vec)))
    rel_b = v_rel - bridge_p0[None, :]
    s_bridge = (rel_b @ bridge_vec) / bridge_len_sq
    in_bridge = (s_bridge > 0.0) & (s_bridge < 1.0)
    w_long = np.zeros(len(v_rel), dtype=np.float32)
    w_long[in_bridge] = np.sin(np.pi * s_bridge[in_bridge]).astype(np.float32)
    closest_b = bridge_p0[None, :] + np.clip(s_bridge, 0.0, 1.0)[:, None] * bridge_vec[None, :]
    perp = v_rel - closest_b
    norm_perp = np.sqrt((perp[:, 0] / 22.0) ** 2 + (perp[:, 1] / 20.0) ** 2 + (perp[:, 2] / 24.0) ** 2)
    w_dorsal_hump = (w_long * plateau_c2(norm_perp, plateau=0.15) * nose_envelope).astype(np.float32)

    # 2. Tip projection: broad cohesive distal nose volume fading smoothly up the dorsum
    tip_c = tip.copy()
    tip_c[0] -= facial_mid_x
    proj_c = 0.62 * tip + 0.26 * supratip + 0.12 * columella
    proj_c[0] -= facial_mid_x
    w_tip_proj = (
        anisotropic_sculpt_kernel(v_rel, proj_c, (26.0, 29.0, 32.0), plateau=0.20)
        * nose_envelope
    )

    # 3. Tip rotation: monotonic C^2 falloff from distal tip up to bridge so rotation never kinks the dorsum
    rot_c = 0.62 * tip + 0.22 * columella + 0.16 * supratip
    rot_c[0] -= facial_mid_x
    rot_hinge_guard = smoothstep(float(subnasale[1] - 3.5), float(subnasale[1] + 5.5), v[:, 1])
    w_tip_rot = (
        anisotropic_sculpt_kernel(v_rel, rot_c, (28.0, 36.0, 40.0), plateau=0.0)
        * rot_hinge_guard
        * nose_envelope
    )

    # 4. Tip width: smooth widening/narrowing of the full rounded tip lobule & lateral domes
    tip_w_c = 0.75 * tip + 0.25 * supratip
    tip_w_c[0] -= facial_mid_x
    lateral_ramp_tip = smoothstep(0.8, 9.5, np.abs(v_rel[:, 0]))
    w_tip_width = (
        anisotropic_sculpt_kernel(v_rel, tip_w_c, (24.0, 19.0, 24.0), plateau=0.28)
        * lateral_ramp_tip
        * nose_envelope
    )

    # 5. Alar base width: full left/right alar wings and nostril bases moving cleanly as curved wings
    alar_span = max(12.0, abs(float(alar_l[0] - alar_r[0])) * 0.5)
    alar_l_local = np.array([alar_span, alar_mid_y, alar_mid_z], dtype=np.float32)
    alar_r_local = np.array([-alar_span, alar_mid_y, alar_mid_z], dtype=np.float32)
    w_alar_base = (
        np.maximum(
            anisotropic_sculpt_kernel(v_rel, alar_l_local, (18.0, 17.0, 20.0), plateau=0.28),
            anisotropic_sculpt_kernel(v_rel, alar_r_local, (18.0, 17.0, 20.0), plateau=0.28),
        )
        * smoothstep(2.0, 10.0, np.abs(v_rel[:, 0]))
        * nose_envelope
    )

    # 6. Bridge width: full upper, mid, and lower nasal pyramid sidewalls from below inner canthi down to tip/alar junction
    bridge_p0 = 0.35 * nasion + 0.65 * dorsum_upper
    bridge_p1 = 0.30 * supratip + 0.70 * tip
    bridge_p0[0] = 0.0
    bridge_p1[0] = 0.0
    bridge_p0[2] -= 3.5
    bridge_p1[2] -= 3.5
    w_bridge_width = (
        capsule_sculpt_kernel(v_rel, bridge_p0, bridge_p1, (28.0, 18.0, 30.0), plateau=0.30)
        * smoothstep(1.2, 8.5, np.abs(v_rel[:, 0]))
        * nose_envelope
    )

    # 7. Radix height (nasion between inner eye corners)
    radix_c = nasion.copy()
    radix_c[0] = 0.0
    # Soften eye guard only right at radix center along narrow X strip
    radix_eye_safe = np.maximum(
        eye_guard_r * eye_guard_l,
        np.exp(-0.5 * (v_rel[:, 0] / 5.5) ** 2).astype(np.float32) * 0.85,
    )
    w_radix = anisotropic_kernel(v_rel, radix_c, (11.5, 11.0, 15.0)) * radix_eye_safe * front_guard

    # 8. Nose length (tip/supratip/lower bridge; anchored zero at radix)
    len_c = 0.75 * tip + 0.25 * supratip
    len_c[0] -= facial_mid_x
    # Strictly 1.0 below nasion-14mm (tip/lower bridge), smoothly dropping to 0.0 at nasion
    radix_anchor_guard = 1.0 - smoothstep(float(nasion[1] - 14.0), float(nasion[1] - 1.0), v[:, 1])
    w_nose_len = (
        anisotropic_kernel(v_rel, len_c, (20.0, 22.0, 24.0))
        * radix_anchor_guard
        * lip_guard
        * front_guard
    )

    # 9. Columella: smooth sculptural bridge between nostrils (columella + infratip lobule)
    col_c = 0.65 * columella + 0.25 * subnasale + 0.10 * tip
    col_c[0] -= facial_mid_x
    w_columella = (
        anisotropic_sculpt_kernel(v_rel, col_c, (12.5, 13.5, 16.5), plateau=0.15)
        * nose_envelope
    )

    # 10. Nostril flare (lateral alar rim curvature slightly higher/more anterior than alar base)
    flare_l = np.array([alar_span * 0.88, alar_mid_y + 2.0, alar_mid_z + 3.5], dtype=np.float32)
    flare_r = np.array([-alar_span * 0.88, alar_mid_y + 2.0, alar_mid_z + 3.5], dtype=np.float32)
    w_nostril_flare = (
        np.maximum(
            anisotropic_kernel(v_rel, flare_l, (10.5, 10.0, 13.0)),
            anisotropic_kernel(v_rel, flare_r, (10.5, 10.0, 13.0)),
        )
        * smoothstep(3.5, 8.5, np.abs(v_rel[:, 0]))
        * nose_envelope
    )

    # 11. Crooked nose correction: cohesive whole nasal pyramid (bridge + tip + alar wings)
    pyr_p0 = dorsum_upper.copy()
    pyr_p1 = 0.40 * tip + 0.60 * subnasale
    pyr_p0[0] = 0.0
    pyr_p1[0] = 0.0
    w_crooked = (
        capsule_sculpt_kernel(v_rel, pyr_p0, pyr_p1, (32.0, 24.0, 34.0), plateau=0.30)
        * nose_envelope
    )

    # 12. Supratip break (tight localized saddle right above tip dome)
    st_c = supratip.copy()
    st_c[0] -= facial_mid_x
    w_supratip = anisotropic_kernel(v_rel, st_c, (10.5, 8.5, 14.0)) * nose_envelope

    def _norm(w: np.ndarray) -> np.ndarray:
        m = float(np.max(w))
        if m > 1e-5:
            w = w / m
        # Hard threshold tiny tails < 1e-4 to strictly 0.0
        w = np.where(w < 1e-4, 0.0, w).astype(np.float32)
        return np.clip(w, 0.0, 1.0)

    weights = {
        "dorsal_hump": _norm(w_dorsal_hump),
        "tip_projection": _norm(w_tip_proj),
        "tip_rotation": _norm(w_tip_rot),
        "tip_width": _norm(w_tip_width),
        "alar_base_width": _norm(w_alar_base),
        "bridge_width": _norm(w_bridge_width),
        "radix_height": _norm(w_radix),
        "nose_length": _norm(w_nose_len),
        "columella": _norm(w_columella),
        "nostril_flare": _norm(w_nostril_flare),
        "crooked_nose_correction": _norm(w_crooked),
        "supratip_break": _norm(w_supratip),
    }

    # Estimate subject's per-vertex nasal midline X deviation along dorsal spine
    spine_pts = np.array([nasion, dorsum_upper, dorsum_mid, supratip, tip, subnasale], dtype=np.float32)
    spine_y = spine_pts[:, 1]
    spine_dx = spine_pts[:, 0] - facial_mid_x
    # Sort ascending by Y for np.interp
    order = np.argsort(spine_y)
    midline_dev_x = np.interp(v[:, 1], spine_y[order], spine_dx[order]).astype(np.float32)
    midline_dev_x = np.where(weights["crooked_nose_correction"] > 0.0, midline_dev_x, 0.0).astype(
        np.float32
    )

    # Pivot for tip rotation near anterior nasal spine / subnasale hinge
    tip_pivot = np.array(
        [facial_mid_x, float(subnasale[1] + 2.0), float(subnasale[2] - 4.0)],
        dtype=np.float32,
    )
    dorsal_axis = tip - nasion
    d_len = float(np.linalg.norm(dorsal_axis))
    nose_len_dir = (
        (dorsal_axis / d_len).astype(np.float32)
        if d_len > 1e-4
        else np.array([0.0, -0.82, 0.57], dtype=np.float32)
    )

    anchors = {
        "nasion": nasion.tolist(),
        "dorsum_mid": dorsum_mid.tolist(),
        "supratip": supratip.tolist(),
        "tip": tip.tolist(),
        "columella": columella.tolist(),
        "subnasale": subnasale.tolist(),
        "alar_right": alar_r.tolist(),
        "alar_left": alar_l.tolist(),
        "glabella": lm("glabella", (0.0, 34.0, 96.0)).tolist(),
        "upper_lip": upper_lip.tolist(),
        "tip_pivot": tip_pivot.tolist(),
        "nose_len_dir": nose_len_dir.tolist(),
        "facial_mid_x": [facial_mid_x, 0.0, 0.0],
    }

    return {
        "weights": weights,
        "anchors": anchors,
        "midline_deviation_x": midline_dev_x,
    }
