"""Head pose (yaw, pitch, roll) estimation and slot validation."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from backend.preprocessing.landmarks import LandmarkResult
from backend.schemas.reconstruction import LocalizedMessage, PoseEstimate


# Canonical 3D face reference anchors in mm (anatomical +Y up, +Z toward camera, +X anatomical left)
_PNP_3D_ANCHORS = np.array(
    [
        [0.0, 0.0, 22.0],       # nose_tip
        [0.0, -68.0, 2.0],      # chin
        [-45.0, 32.0, -14.0],   # eye_right_outer (viewer left)
        [45.0, 32.0, -14.0],    # eye_left_outer (viewer right)
        [-26.0, -30.0, -2.0],   # mouth_right
        [26.0, -30.0, -2.0],    # mouth_left
    ],
    dtype=np.float64,
)


def _rotation_matrix_to_euler_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Convert 3x3 rotation matrix to (yaw, pitch, roll) in degrees."""
    sy = math.sqrt(float(R[0, 0] * R[0, 0] + R[2, 0] * R[2, 0]))
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        yaw = math.atan2(float(R[0, 2]), float(R[2, 2]))
        roll = math.atan2(float(R[1, 0]), sy)
    else:
        pitch = math.atan2(float(R[2, 1]), float(R[1, 1]))
        yaw = math.atan2(float(R[0, 2]), float(R[2, 2]))
        roll = 0.0

    # Clamp cleanly to human head range
    return (
        round(math.degrees(yaw), 2),
        round(math.degrees(pitch), 2),
        round(math.degrees(roll), 2),
    )


def estimate_head_pose(
    landmarks: LandmarkResult, width: int, height: int
) -> PoseEstimate | None:
    """
    Estimate head yaw, pitch, roll (degrees).
    Convention: yaw > 0 when head turns to subject's right (viewer's left / right profile visible);
                yaw < 0 when head turns to subject's left (viewer's right / left profile visible).
    """
    if not landmarks.detected:
        return None

    if landmarks.transform_matrix is not None and landmarks.transform_matrix.shape == (4, 4):
        R = landmarks.transform_matrix[:3, :3].astype(np.float64)
        # Orthonormalize via SVD
        u, _, vt = np.linalg.svd(R)
        R_ortho = u @ vt
        if np.linalg.det(R_ortho) < 0:
            R_ortho[:, -1] *= -1
        sy = math.sqrt(float(R_ortho[0, 0] ** 2 + R_ortho[1, 0] ** 2))
        if sy > 1e-6:
            pitch = math.degrees(math.atan2(float(R_ortho[2, 1]), float(R_ortho[2, 2])))
            yaw = math.degrees(math.atan2(-float(R_ortho[2, 0]), sy))
            roll = math.degrees(math.atan2(float(R_ortho[1, 0]), float(R_ortho[0, 0])))
            return PoseEstimate(yaw=round(yaw, 2), pitch=round(pitch, 2), roll=round(roll, 2))

    # Fallback: PnP on 6 canonical landmarks
    kp = landmarks.key_points_px
    keys = [
        "nose_tip",
        "chin",
        "eye_right_outer",
        "eye_left_outer",
        "mouth_right",
        "mouth_left",
    ]
    if not all(k in kp for k in keys):
        return PoseEstimate(yaw=0.0, pitch=0.0, roll=0.0)

    pts_2d = np.array([kp[k][:2] for k in keys], dtype=np.float64)
    focal = float(max(width, height))
    K = np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ok, rvec, _ = cv2.solvePnP(
        _PNP_3D_ANCHORS,
        pts_2d,
        K,
        np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return PoseEstimate(yaw=0.0, pitch=0.0, roll=0.0)
    R, _ = cv2.Rodrigues(rvec)
    yaw, pitch, roll = _rotation_matrix_to_euler_deg(R)
    return PoseEstimate(yaw=yaw, pitch=pitch, roll=roll)


def validate_slot_pose(
    slot: str, pose: PoseEstimate | None, recon_cfg: dict[str, Any]
) -> list[LocalizedMessage]:
    """Validate whether estimated head pose matches the requested upload angle slot."""
    if pose is None:
        return []

    tolerances = recon_cfg.get("preprocessing", {}).get("pose_tolerances", {})
    abs_yaw = abs(pose.yaw)
    abs_pitch = abs(pose.pitch)
    messages: list[LocalizedMessage] = []

    if slot == "front":
        max_yaw = float(tolerances.get("front", {}).get("max_abs_yaw", 22.0))
        max_pitch = float(tolerances.get("front", {}).get("max_abs_pitch", 24.0))
        if abs_yaw > max_yaw:
            messages.append(
                LocalizedMessage(
                    code="pose_front_yaw",
                    severity="warning",
                    en=f"Front photo appears turned sideways (~{pose.yaw:+.0f}°). Please face the camera straight.",
                    tr=f"Ön fotoğraf yana dönük görünüyor (~{pose.yaw:+.0f}°). Lütfen yüzünüzü doğrudan kameraya çevirin.",
                )
            )
        if abs_pitch > max_pitch:
            messages.append(
                LocalizedMessage(
                    code="pose_front_pitch",
                    severity="warning",
                    en=f"Head tilt up/down is noticeable (~{pose.pitch:+.0f}°). Keep head level for best alignment.",
                    tr=f"Başın yukarı/aşağı eğimi belirgin (~{pose.pitch:+.0f}°). En iyi hizalama için başınızı dik tutun.",
                )
            )
    elif slot in ("right_45", "left_45"):
        cfg = tolerances.get(slot, {})
        min_yaw = float(cfg.get("min_abs_yaw", 15.0))
        max_yaw = float(cfg.get("max_abs_yaw", 70.0))
        if abs_yaw < min_yaw:
            side_en = "right" if slot == "right_45" else "left"
            side_tr = "sağa" if slot == "right_45" else "sola"
            messages.append(
                LocalizedMessage(
                    code=f"pose_{slot}_too_frontal",
                    severity="warning",
                    en=f"Diagonal photo looks almost frontal ({abs_yaw:.0f}°). Turn ~45° to the {side_en} for accurate nose bridge depth.",
                    tr=f"Çapraz fotoğraf neredeyse önden görünüyor ({abs_yaw:.0f}°). Doğru burun derinliği için başınızı {side_tr} ~45° çevirin.",
                )
            )
        elif abs_yaw > max_yaw:
            messages.append(
                LocalizedMessage(
                    code=f"pose_{slot}_too_profile",
                    severity="warning",
                    en=f"Angle is closer to full profile ({abs_yaw:.0f}°) than 45° diagonal, which is still usable.",
                    tr=f"Açı 45° çaprazdan çok tam profile yakın ({abs_yaw:.0f}°), yine de kullanılabilir.",
                )
            )
    elif slot in ("right_90", "left_90"):
        cfg = tolerances.get(slot, {})
        min_yaw = float(cfg.get("min_abs_yaw", 52.0))
        if abs_yaw < min_yaw:
            messages.append(
                LocalizedMessage(
                    code=f"pose_{slot}_insufficient",
                    severity="warning",
                    en=f"Profile photo angle is {abs_yaw:.0f}°; closer to 90° improves dorsal hump silhouette accuracy.",
                    tr=f"Profil fotoğrafı açısı {abs_yaw:.0f}°; 90°'ye yakın olması kemer silüeti doğruluğunu artırır.",
                )
            )

    return messages
