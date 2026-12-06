"""MediaPipe FaceLandmarker (478 3D landmarks) with auto-download and OpenCV fallback."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from backend.config import get_settings
from backend.model_manager.downloader import ModelDownloader
from backend.model_manager.validator import ModelValidator
from backend.preprocessing.face_detection import (
    compute_face_bbox_from_landmarks,
    detect_face_bbox_opencv_fallback,
)

logger = logging.getLogger(__name__)

# Canonical MediaPipe 478 landmark indices used across pose, alignment, and nose refinement
MP_LANDMARK_IDS: dict[str, int] = {
    "glabella": 9,
    "nasion": 168,
    "dorsum_upper": 6,
    "dorsum_mid": 197,
    "supratip": 195,
    "nose_tip": 4,
    "subnasale": 2,
    "columella_mid": 94,
    "alar_right": 129,
    "alar_left": 358,
    "nostril_right": 240,
    "nostril_left": 460,
    "bridge_right": 193,
    "bridge_left": 417,
    "eye_right_outer": 33,
    "eye_right_inner": 133,
    "eye_left_inner": 362,
    "eye_left_outer": 263,
    "cheek_right": 234,
    "cheek_left": 454,
    "mouth_right": 61,
    "mouth_left": 291,
    "upper_lip": 0,
    "lower_lip": 17,
    "chin": 152,
    "forehead_top": 10,
}


@dataclass
class LandmarkResult:
    detected: bool
    source: str  # "mediapipe_478" | "opencv_fallback" | "none"
    landmarks_norm: np.ndarray  # (478, 3) normalized [0..1] x, y and relative z
    landmarks_px: np.ndarray  # (478, 3) pixel x, y and scaled z
    transform_matrix: np.ndarray | None  # (4, 4) facial transform if available
    bbox: tuple[int, int, int, int]
    face_coverage: float
    key_points_px: dict[str, np.ndarray]

    @property
    def usable_for_reconstruction(self) -> bool:
        return self.detected and self.source == "mediapipe_478"


_landmarker_lock = threading.Lock()
_landmarker_instance: mp.tasks.vision.FaceLandmarker | None = None
_landmarker_model_path: str | None = None


def _get_face_landmarker() -> mp.tasks.vision.FaceLandmarker | None:
    """Lazily initialize MediaPipe Tasks FaceLandmarker, auto-downloading 3.6 MB task asset if needed."""
    global _landmarker_instance, _landmarker_model_path
    with _landmarker_lock:
        validator = ModelValidator()
        status = validator.validate_model("mediapipe_face_landmarker")
        if not status.available:
            ModelDownloader(validator=validator).ensure_auto_downloadable("mediapipe_face_landmarker")
            status = validator.validate_model("mediapipe_face_landmarker")

        if not status.available or not status.checkpoints:
            return None

        model_path = status.checkpoints[0].resolved_path
        if _landmarker_instance is not None and _landmarker_model_path == model_path:
            return _landmarker_instance

        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            min_tracking_confidence=0.35,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        _landmarker_instance = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        _landmarker_model_path = model_path
        return _landmarker_instance


def _synthesize_fallback_landmarks(
    bbox: tuple[int, int, int, int], width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build approximate 478 landmarks inside a detected bbox when offline without task file."""
    x1, y1, x2, y2 = bbox
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    norm = np.zeros((478, 3), dtype=np.float32)
    px = np.zeros((478, 3), dtype=np.float32)

    # Rough anatomical offsets in normalized bbox fractions
    rel_map: dict[int, tuple[float, float, float]] = {
        MP_LANDMARK_IDS["forehead_top"]: (0.0, -0.42, 0.02),
        MP_LANDMARK_IDS["glabella"]: (0.0, -0.18, -0.04),
        MP_LANDMARK_IDS["nasion"]: (0.0, -0.12, -0.04),
        MP_LANDMARK_IDS["dorsum_upper"]: (0.0, -0.04, -0.06),
        MP_LANDMARK_IDS["dorsum_mid"]: (0.0, 0.03, -0.08),
        MP_LANDMARK_IDS["supratip"]: (0.0, 0.08, -0.10),
        MP_LANDMARK_IDS["nose_tip"]: (0.0, 0.13, -0.13),
        MP_LANDMARK_IDS["columella_mid"]: (0.0, 0.16, -0.10),
        MP_LANDMARK_IDS["subnasale"]: (0.0, 0.19, -0.07),
        MP_LANDMARK_IDS["alar_right"]: (-0.11, 0.16, -0.05),
        MP_LANDMARK_IDS["alar_left"]: (0.11, 0.16, -0.05),
        MP_LANDMARK_IDS["nostril_right"]: (-0.06, 0.17, -0.07),
        MP_LANDMARK_IDS["nostril_left"]: (0.06, 0.17, -0.07),
        MP_LANDMARK_IDS["bridge_right"]: (-0.05, -0.04, -0.04),
        MP_LANDMARK_IDS["bridge_left"]: (0.05, -0.04, -0.04),
        MP_LANDMARK_IDS["eye_right_outer"]: (-0.28, -0.12, 0.01),
        MP_LANDMARK_IDS["eye_right_inner"]: (-0.12, -0.12, -0.02),
        MP_LANDMARK_IDS["eye_left_inner"]: (0.12, -0.12, -0.02),
        MP_LANDMARK_IDS["eye_left_outer"]: (0.28, -0.12, 0.01),
        MP_LANDMARK_IDS["cheek_right"]: (-0.42, 0.08, 0.10),
        MP_LANDMARK_IDS["cheek_left"]: (0.42, 0.08, 0.10),
        MP_LANDMARK_IDS["mouth_right"]: (-0.16, 0.28, -0.03),
        MP_LANDMARK_IDS["mouth_left"]: (0.16, 0.28, -0.03),
        MP_LANDMARK_IDS["upper_lip"]: (0.0, 0.25, -0.06),
        MP_LANDMARK_IDS["lower_lip"]: (0.0, 0.32, -0.05),
        MP_LANDMARK_IDS["chin"]: (0.0, 0.48, -0.02),
    }

    # Fill base grid across face bbox so min/max bbox matches cleanly
    px[:, 0] = cx
    px[:, 1] = cy
    px[0] = [x1, y1, 0.0]
    px[1] = [x2, y2, 0.0]
    for idx, (rx, ry, rz) in rel_map.items():
        px[idx, 0] = cx + rx * bw
        px[idx, 1] = cy + ry * bh
        px[idx, 2] = rz * bw

    norm[:, 0] = px[:, 0] / max(1, width)
    norm[:, 1] = px[:, 1] / max(1, height)
    norm[:, 2] = px[:, 2] / max(1, width)
    return norm, px


def extract_landmarks(rgb: np.ndarray) -> LandmarkResult:
    """Detect face and extract 478 3D landmarks using MediaPipe FaceLandmarker."""
    h, w = rgb.shape[:2]
    landmarker = None
    try:
        landmarker = _get_face_landmarker()
    except Exception as exc:
        logger.warning("MediaPipe FaceLandmarker init failed: %s", exc)

    if landmarker is not None:
        with _landmarker_lock:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            detection = landmarker.detect(mp_img)

        if detection.face_landmarks:
            lms = detection.face_landmarks[0]
            n_lms = len(lms)
            norm = np.zeros((478, 3), dtype=np.float32)
            for i in range(min(478, n_lms)):
                norm[i] = [lms[i].x, lms[i].y, lms[i].z]
            px = np.stack(
                [norm[:, 0] * w, norm[:, 1] * h, norm[:, 2] * w], axis=-1
            ).astype(np.float32)

            x1, y1, x2, y2, cov = compute_face_bbox_from_landmarks(px, w, h)
            xform = None
            if detection.facial_transformation_matrixes:
                xform = np.array(detection.facial_transformation_matrixes[0], dtype=np.float32)

            key_points = {k: px[idx].copy() for k, idx in MP_LANDMARK_IDS.items()}
            return LandmarkResult(
                detected=True,
                source="mediapipe_478",
                landmarks_norm=norm,
                landmarks_px=px,
                transform_matrix=xform,
                bbox=(x1, y1, x2, y2),
                face_coverage=cov,
                key_points_px=key_points,
            )

    # OpenCV fallback if MediaPipe task file wasn't available or couldn't detect extreme profile
    bbox = detect_face_bbox_opencv_fallback(rgb)
    if bbox is not None:
        norm, px = _synthesize_fallback_landmarks(bbox, w, h)
        x1, y1, x2, y2 = bbox
        cov = float(max(0, x2 - x1) * max(0, y2 - y1)) / float(max(1, w * h))
        key_points = {k: px[idx].copy() for k, idx in MP_LANDMARK_IDS.items()}
        return LandmarkResult(
            detected=True,
            source="opencv_fallback",
            landmarks_norm=norm,
            landmarks_px=px,
            transform_matrix=None,
            bbox=bbox,
            face_coverage=cov,
            key_points_px=key_points,
        )

    return LandmarkResult(
        detected=False,
        source="none",
        landmarks_norm=np.zeros((478, 3), dtype=np.float32),
        landmarks_px=np.zeros((478, 3), dtype=np.float32),
        transform_matrix=None,
        bbox=(0, 0, 0, 0),
        face_coverage=0.0,
        key_points_px={},
    )
