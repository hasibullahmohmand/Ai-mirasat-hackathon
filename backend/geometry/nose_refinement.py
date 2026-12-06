"""Subject-specific nose refinement using multi-view dorsal profile contours and landmarks."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from backend.geometry.canonical_head import CanonicalHeadTemplate
from backend.geometry.registration import CameraView
from backend.geometry.topology import limit_mesh_deformation, register_arbitrary_mesh_to_canonical


def _extract_dorsal_profile_offsets(
    cam: CameraView,
    template_vertices: np.ndarray,
    template: CanonicalHeadTemplate,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    For oblique/profile cameras (|yaw| >= 55°), inspect image gradients perpendicular to the
    projected dorsal line (nasion -> dorsum_upper -> dorsum_mid -> supratip -> nose_tip)
    to detect the true nasal bridge silhouette edge (e.g. dorsal hump vs straight/concave bridge)
    and return 3D correction targets along the nasal dorsum.
    """
    if abs(cam.yaw) < 55.0 or cam.reproj_error_px > max(cam.width, cam.height) * 0.02:
        return []

    dorsal_keys = ["nasion", "dorsum_upper", "dorsum_mid", "supratip", "nose_tip"]
    h, w = cam.rgb.shape[:2]
    gray = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(grad_x, grad_y)

    # Project current 3D dorsal curve to 2D and search small normal corridor (+/- 10 px)
    pts_3d = np.array(
        [template_vertices[template.landmark_indices[k]] for k in dorsal_keys], dtype=np.float64
    )
    cam_pts = (cam.R @ pts_3d.T).T + cam.t[None, :]
    uv = (cam.K @ cam_pts.T).T
    uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)

    # Outward profile normal direction in 2D image plane (pointing away from cheek toward nose silhouette)
    cheek_3d = template_vertices[template.landmark_indices["glabella"]].astype(np.float64)
    cheek_3d[2] -= 25.0
    c_cam = cam.R @ cheek_3d + cam.t
    c_uv = (cam.K @ c_cam)[:2] / max(c_cam[2], 1e-6)

    corrections: list[tuple[np.ndarray, np.ndarray]] = []
    # Interpolate 7 points along dorsal curve
    ts = np.linspace(0.0, 1.0, 7)
    for t in ts:
        # Piecewise linear interpolation along dorsal_keys
        seg_f = t * (len(dorsal_keys) - 1)
        idx0 = min(len(dorsal_keys) - 2, int(np.floor(seg_f)))
        alpha = seg_f - idx0
        p3 = (1.0 - alpha) * pts_3d[idx0] + alpha * pts_3d[idx0 + 1]
        p2 = (1.0 - alpha) * uv[idx0] + alpha * uv[idx0 + 1]

        out_dir = p2 - c_uv
        norm_len = float(np.linalg.norm(out_dir))
        if norm_len < 1e-3:
            continue
        out_dir /= norm_len

        # Sample gradient magnitude along [-8 px .. +8 px] around projected dorsal curve
        best_offset_px = 0.0
        best_score = -1.0
        max_px_search = int(max(4, min(14, 0.018 * max(w, h))))
        for off in range(-max_px_search, max_px_search + 1):
            sx = int(round(p2[0] + off * out_dir[0]))
            sy = int(round(p2[1] + off * out_dir[1]))
            if 1 <= sx < w - 1 and 1 <= sy < h - 1:
                # Favor strong silhouette edge with slight prior toward landmark projection
                g = float(grad_mag[sy, sx]) * (1.0 - 0.03 * abs(off))
                if g > best_score:
                    best_score = g
                    best_offset_px = float(off)

        if best_score > 18.0 and abs(best_offset_px) > 0.5:
            # Convert pixel silhouette offset to millimeter shift along +Z / outward dorsal direction
            depth_mm = float(np.linalg.norm(cam.R @ p3 + cam.t))
            mm_per_px = depth_mm / max(1.0, float(cam.K[0, 0]))
            delta_mm = np.clip(best_offset_px * mm_per_px, -3.5, 3.5)
            # Only move along anterior (+Z) / slightly vertical direction
            target = p3.copy()
            target[2] += delta_mm
            corrections.append((p3.astype(np.float32), target.astype(np.float32)))

    return corrections


def refine_nose_from_multiview(
    vertices: np.ndarray,
    landmarks_3d: dict[str, np.ndarray],
    template: CanonicalHeadTemplate,
    cameras: list[CameraView],
    dense_points_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Fine-tune the nasal region using:
    1) Optional dense AI point clouds (from VGGT / DVLT / MapAnything / DA3 / Pixel3DMM)
    2) Multi-view dorsal silhouette contour constraints from profile/diagonal photos
    3) Smooth boundary-blended Laplacian/RBF sculpting preserving skin continuity.
    """
    verts = vertices.astype(np.float64, copy=True)
    lms = {k: np.asarray(v, dtype=np.float32).copy() for k, v in landmarks_3d.items()}

    nose_anchor = lms.get("supratip", lms.get("nose_tip", np.array([0.0, 0.0, 105.0], dtype=np.float32)))
    dists_to_nose = np.linalg.norm(verts - nose_anchor[None, :].astype(np.float64), axis=1)
    # Local nasal neighborhood (~42 mm radius around supratip, fading smoothly to 0 at boundary)
    nose_mask = np.clip(1.0 - (dists_to_nose / 42.0), 0.0, 1.0)
    nose_mask = nose_mask * nose_mask * (3.0 - 2.0 * nose_mask)

    if dense_points_3d is not None and len(dense_points_3d) > 200:
        verts = register_arbitrary_mesh_to_canonical(
            dense_points_3d, template, 8.5, fitted_vertices=verts,
            region_weight=0.65 * nose_mask,
        ).astype(np.float64)

    # 2. Apply silhouette contour refinements from profile / 45° views
    contour_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for cam in cameras:
        contour_pairs.extend(_extract_dorsal_profile_offsets(cam, verts.astype(np.float32), template))

    if contour_pairs:
        src = np.array([p[0] for p in contour_pairs], dtype=np.float64)
        tgt = np.array([p[1] for p in contour_pairs], dtype=np.float64)
        disp = tgt - src
        # Apply smooth local kernel per vertex inside nasal bridge corridor
        active_idx = np.where(nose_mask > 0.02)[0]
        if len(active_idx) > 0:
            D_c = cdist(verts[active_idx], src)
            W_c = np.exp(-0.5 * (D_c / 8.5) ** 2)
            w_sum = np.maximum(np.sum(W_c, axis=1, keepdims=True), 1.0)
            avg_disp = (W_c @ disp) / w_sum
            # Weight gently so multi-view landmark triangulation + silhouette cooperate smoothly
            verts[active_idx] += 0.45 * nose_mask[active_idx, None] * avg_disp

    verts_f32 = limit_mesh_deformation(vertices, verts, template.faces)
    for name, idx in template.landmark_indices.items():
        if 0 <= idx < len(verts_f32):
            lms[name] = verts_f32[idx].copy()

    return verts_f32, lms
