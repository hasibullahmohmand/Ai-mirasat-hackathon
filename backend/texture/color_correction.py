"""Exposure and CIE LAB color normalization across multi-view photographs."""

from __future__ import annotations

import cv2
import numpy as np

from backend.geometry.registration import CameraView


def _extract_face_lab_stats(rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    # Focus on central 60% of face bbox to capture skin rather than background/hair
    bw = max(8, x2 - x1)
    bh = max(8, y2 - y1)
    cx1 = max(0, int(x1 + 0.2 * bw))
    cy1 = max(0, int(y1 + 0.2 * bh))
    cx2 = min(w, int(x2 - 0.2 * bw))
    cy2 = min(h, int(y2 - 0.2 * bh))
    crop = rgb[cy1:cy2, cx1:cx2]
    if crop.size < 16:
        crop = rgb
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    mean = np.mean(lab, axis=(0, 1))
    std = np.maximum(np.std(lab, axis=(0, 1)), 4.0)
    return mean, std


def normalize_views_to_anchor(cameras: list[CameraView]) -> list[np.ndarray]:
    """
    Color-normalize every view in CIE LAB space toward the sharp frontal anchor camera
    (soft 65% strength to eliminate exposure steps while preserving local shading).
    """
    if not cameras:
        return []

    # Pick anchor with smallest |yaw| and good sharpness
    anchor_idx = min(
        range(len(cameras)),
        key=lambda i: abs(cameras[i].yaw) - 0.05 * min(cameras[i].blur_score, 200.0),
    )
    anchor = cameras[anchor_idx]
    anchor_mean, anchor_std = _extract_face_lab_stats(anchor.rgb, anchor.landmarks.bbox)

    corrected_images: list[np.ndarray] = []
    strength = 0.65

    for idx, cam in enumerate(cameras):
        if idx == anchor_idx:
            corrected_images.append(cam.rgb.astype(np.float32))
            continue
        src_mean, src_std = _extract_face_lab_stats(cam.rgb, cam.landmarks.bbox)
        lab = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        # Gentle transfer on L, a, b channels
        ratio = np.clip(anchor_std / src_std, 0.72, 1.38)
        lab_adj = (lab - src_mean[None, None, :]) * ratio[None, None, :] + anchor_mean[None, None, :]
        lab_mix = (1.0 - strength) * lab + strength * lab_adj
        lab_u8 = np.clip(lab_mix, 0, 255).astype(np.uint8)
        rgb_corr = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB).astype(np.float32)
        corrected_images.append(rgb_corr)

    return corrected_images
