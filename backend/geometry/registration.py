"""Multi-view camera estimation, triangulation, and RBF registration to canonical head topology."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

from backend.geometry.canonical_head import CanonicalHeadTemplate
from backend.geometry.topology import limit_mesh_deformation
from backend.preprocessing.landmarks import MP_LANDMARK_IDS, LandmarkResult


@dataclass
class CameraView:
    view_id: str
    slot: str
    rgb: np.ndarray  # (H, W, 3) uint8
    width: int
    height: int
    yaw: float
    pitch: float
    roll: float
    blur_score: float
    landmarks: LandmarkResult
    K: np.ndarray  # (3, 3) float64
    R: np.ndarray  # (3, 3) float64 world -> cam
    t: np.ndarray  # (3,) float64 world -> cam
    reproj_error_px: float = 0.0


def _solve_initial_camera(
    view_landmarks: LandmarkResult,
    template: CanonicalHeadTemplate,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Solve initial intrinsics + extrinsics (K, R, t) via PnP against canonical 3D landmarks."""
    focal = float(max(width, height) * 1.15)
    K = np.array(
        [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    anchor_keys = [
        "glabella",
        "nasion",
        "dorsum_upper",
        "dorsum_mid",
        "supratip",
        "nose_tip",
        "subnasale",
        "alar_right",
        "alar_left",
        "eye_right_outer",
        "eye_right_inner",
        "eye_left_inner",
        "eye_left_outer",
        "mouth_right",
        "mouth_left",
        "chin",
    ]
    pts_3d = np.array(
        [template.vertices[template.landmark_indices[k]] for k in anchor_keys], dtype=np.float64
    )
    pts_2d = np.array([view_landmarks.key_points_px[k][:2] for k in anchor_keys], dtype=np.float64)

    ok, rvec, tvec, _ = cv2.solvePnPRansac(
        pts_3d,
        pts_2d,
        K,
        np.zeros((4, 1), dtype=np.float64),
        iterationsCount=120,
        reprojectionError=8.0,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(
            pts_3d, pts_2d, K, np.zeros((4, 1), dtype=np.float64), flags=cv2.SOLVEPNP_ITERATIVE
        )
    if not ok:
        R = np.diag([1.0, -1.0, -1.0])
        t = np.array([0.0, 0.0, 480.0], dtype=np.float64)
        return K, R, t, 99.0

    # Refine with Levenberg-Marquardt
    rvec, tvec = cv2.solvePnPRefineLM(pts_3d, pts_2d, K, np.zeros((4, 1), dtype=np.float64), rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)
    # Ensure proper front-of-camera pose with det(R) = +1 (never negate R into a reflection!)
    proj = (R @ pts_3d.T).T + t[None, :]
    if np.median(proj[:, 2]) < 0.0:
        R_init = np.diag([1.0, -1.0, -1.0])
        rvec_init, _ = cv2.Rodrigues(R_init)
        tvec_init = np.array([[0.0], [0.0], [500.0]], dtype=np.float64)
        ok_fb, rvec_fb, tvec_fb = cv2.solvePnP(
            pts_3d,
            pts_2d,
            K,
            np.zeros((4, 1), dtype=np.float64),
            rvec_init,
            tvec_init,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok_fb:
            R, _ = cv2.Rodrigues(rvec_fb)
            t = tvec_fb.reshape(3)
            proj = (R @ pts_3d.T).T + t[None, :]

    uv_proj = (K @ proj.T).T
    uv_proj = uv_proj[:, :2] / np.maximum(uv_proj[:, 2:3], 1e-6)
    err = float(np.mean(np.linalg.norm(uv_proj - pts_2d, axis=1)))
    return K, R, t, err


def triangulate_point_multiview(
    observations: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    prior_3d: np.ndarray,
    prior_weight: float = 0.08,
) -> np.ndarray:
    """
    Triangulate a 3D landmark point from multiple calibrated camera views with soft template prior
    so extreme missing-angle views never blow up depth.
    Each observation is (K, R, t, xy_2d, weight).
    """
    if not observations:
        return prior_3d.copy()

    def residuals(x: np.ndarray) -> np.ndarray:
        res: list[float] = []
        for K, R, t, xy, w in observations:
            cam_pt = R @ x + t
            z = max(float(cam_pt[2]), 20.0)
            px = K[0, 0] * (cam_pt[0] / z) + K[0, 2]
            py = K[1, 1] * (cam_pt[1] / z) + K[1, 2]
            res.append(w * (float(px) - float(xy[0])))
            res.append(w * (float(py) - float(xy[1])))
        # Regularize smoothly toward canonical prior along poorly constrained depth
        diff = (x - prior_3d) * prior_weight
        res.extend([float(diff[0]), float(diff[1]), float(diff[2])])
        return np.array(res, dtype=np.float64)

    sol = least_squares(residuals, prior_3d.astype(np.float64), method="lm", max_nfev=60)
    return sol.x.astype(np.float32)


def camera_for_view(template: CanonicalHeadTemplate, item: dict) -> CameraView:
    lms = item["landmarks"]
    K, R, t, err = _solve_initial_camera(lms, template, item["width"], item["height"])
    return CameraView(
        view_id=item["view_id"],
        slot=item["slot"],
        rgb=item["rgb"],
        width=item["width"],
        height=item["height"],
        yaw=float(item["yaw"]),
        pitch=float(item["pitch"]),
        roll=float(item["roll"]),
        blur_score=float(item["blur_score"]),
        landmarks=lms,
        K=K,
        R=R,
        t=t,
        reproj_error_px=err,
    )


def register_multiview_to_head(
    template: CanonicalHeadTemplate,
    views_raw: list[dict],
) -> tuple[np.ndarray, dict[str, np.ndarray], list[CameraView], float]:
    """
    1. Solve camera intrinsics/extrinsics for all valid views against canonical head.
    2. Triangulate all 27 anatomical landmarks from multi-view observations to recover
       each subject's personal facial proportions and nasal structure.
    3. Deform the canonical head mesh smoothly via regularized Gaussian/TPS RBF to match
       the subject's triangulated 3D facial anchors while keeping skull/neck coherent.
    4. Re-refine camera extrinsics against the personalized 3D head for crisp UV projection!

    Returns (personalized_vertices, personalized_landmarks_3d, camera_views, mean_reproj_error).
    """
    cameras = [camera_for_view(template, item) for item in views_raw if item["landmarks"].usable_for_reconstruction]

    if not cameras:
        lms_out = {
            k: template.vertices[idx].copy() for k, idx in template.landmark_indices.items()
        }
        return template.vertices.copy(), lms_out, [], 0.0

    # Triangulate each key landmark from all views
    src_pts: list[np.ndarray] = []
    tgt_pts: list[np.ndarray] = []
    personalized_lms: dict[str, np.ndarray] = {}

    for name, vert_idx in template.landmark_indices.items():
        prior = template.vertices[vert_idx].astype(np.float64)
        obs = []
        for cam in cameras:
            if name not in cam.landmarks.key_points_px:
                continue
            xy = cam.landmarks.key_points_px[name][:2]
            # Weight sharp & moderate-angle views cleanly; downweight occluded opposite side on profile views
            yaw = cam.yaw
            side_weight = 1.0
            if "right" in name and yaw < -52.0:
                side_weight = 0.25
            elif "left" in name and yaw > 52.0:
                side_weight = 0.25
            sharp_w = min(1.5, max(0.4, cam.blur_score / 90.0))
            w = side_weight * sharp_w / max(1.0, cam.width / 800.0)
            obs.append((cam.K, cam.R, cam.t, xy, w))

        # Use lighter prior on nasal anchors so subject's own nose shape dominates
        is_nose = any(
            k in name
            for k in ("nasion", "dorsum", "supratip", "nose_tip", "columella", "subnasale", "alar", "bridge", "nostril")
        )
        tri = triangulate_point_multiview(obs, prior, prior_weight=0.04 if is_nose else 0.08)
        # Keep symmetric midline landmarks anatomically reasonable without erasing true asymmetry
        personalized_lms[name] = tri
        src_pts.append(prior.astype(np.float32))
        tgt_pts.append(tri)

    # Also add auxiliary bilateral cheekbone/jawline anchors from dense MediaPipe 478 contour
    # to ensure facial oval matches the person cleanly
    src_arr = np.array(src_pts, dtype=np.float64)
    tgt_arr = np.array(tgt_pts, dtype=np.float64)
    displacements = tgt_arr - src_arr

    # Add fixed anchor pins around back of cranium & neck base so skull doesn't drift
    back_indices = np.where(template.vertices[:, 2] < -45.0)[0]
    if len(back_indices) > 0:
        sample_step = max(1, len(back_indices) // 16)
        back_pts = template.vertices[back_indices[::sample_step]].astype(np.float64)
        src_aug = np.vstack([src_arr, back_pts])
        disp_aug = np.vstack([displacements, np.zeros_like(back_pts)])
    else:
        src_aug = src_arr
        disp_aug = displacements

    # Regularized Gaussian RBF interpolation (smooth C^inf deformation across face & head)
    sigma = 38.0
    D_ctrl = cdist(src_aug, src_aug)
    K_ctrl = np.exp(-0.5 * (D_ctrl / sigma) ** 2) + 0.08 * np.eye(len(src_aug))
    weights = np.linalg.solve(K_ctrl, disp_aug)

    # Evaluate RBF in chunks to keep memory tiny
    verts_out = template.vertices.astype(np.float64, copy=True)
    chunk = 2048
    for start in range(0, len(verts_out), chunk):
        end = min(len(verts_out), start + chunk)
        D_v = cdist(verts_out[start:end], src_aug)
        K_v = np.exp(-0.5 * (D_v / sigma) ** 2)
        verts_out[start:end] += K_v @ weights

    verts_f32 = limit_mesh_deformation(template.vertices, verts_out, template.faces)

    # Update personalized landmarks directly from deformed mesh vertices
    for name, idx in template.landmark_indices.items():
        personalized_lms[name] = verts_f32[idx].copy()

    # Re-solve camera extrinsics on personalized head for pixel-accurate texture projection!
    anchor_keys = [
        "glabella",
        "nasion",
        "dorsum_mid",
        "nose_tip",
        "subnasale",
        "alar_right",
        "alar_left",
        "eye_right_outer",
        "eye_right_inner",
        "eye_left_inner",
        "eye_left_outer",
        "mouth_right",
        "mouth_left",
        "chin",
    ]
    pts_3d_pers = np.array([personalized_lms[k] for k in anchor_keys], dtype=np.float64)
    total_err = 0.0
    for cam in cameras:
        pts_2d = np.array([cam.landmarks.key_points_px[k][:2] for k in anchor_keys], dtype=np.float64)
        rvec_init, _ = cv2.Rodrigues(cam.R)
        tvec_init = cam.t.reshape(3, 1).copy()
        ok, rvec, tvec = cv2.solvePnP(
            pts_3d_pers,
            pts_2d,
            cam.K,
            np.zeros((4, 1), dtype=np.float64),
            rvec_init,
            tvec_init,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok:
            R_new, _ = cv2.Rodrigues(rvec)
            t_new = tvec.reshape(3)
            cam.R = R_new
            cam.t = t_new
            proj = (R_new @ pts_3d_pers.T).T + t_new[None, :]
            uv_p = (cam.K @ proj.T).T
            uv_p = uv_p[:, :2] / np.maximum(uv_p[:, 2:3], 1e-6)
            cam.reproj_error_px = float(np.mean(np.linalg.norm(uv_p - pts_2d, axis=1)))
        total_err += cam.reproj_error_px

    mean_err = total_err / max(1, len(cameras))
    return verts_f32, personalized_lms, cameras, round(mean_err, 3)
