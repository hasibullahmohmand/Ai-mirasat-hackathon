"""Image quality assessment (sharpness, exposure, lighting balance, resolution, coverage)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backend.preprocessing.landmarks import LandmarkResult
from backend.schemas.reconstruction import ImageValidationResult, LocalizedMessage, PoseEstimate


def compute_sharpness_laplacian(rgb: np.ndarray, bbox: tuple[int, int, int, int] | None = None) -> float:
    """Compute Variance of Laplacian inside the face crop (or full image if no bbox)."""
    h, w = rgb.shape[:2]
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        if x2 > x1 + 20 and y2 > y1 + 20:
            crop = rgb[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        else:
            crop = rgb
    else:
        crop = rgb

    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    # Normalize crop size before Laplacian so resolution differences stay fair
    if max(gray.shape) > 512:
        scale = 512.0 / float(max(gray.shape))
        gray = cv2.resize(
            gray, (max(32, int(gray.shape[1] * scale)), max(32, int(gray.shape[0] * scale)))
        )
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return round(float(lap.var()), 2)


def assess_image_quality(
    slot: str,
    filename: str,
    rgb: np.ndarray,
    landmarks: LandmarkResult,
    pose: PoseEstimate | None,
    pose_messages: list[LocalizedMessage],
    recon_cfg: dict[str, Any],
    preview_url: str | None = None,
) -> ImageValidationResult:
    """Evaluate image sharpness, illumination, resolution, and face coverage."""
    cfg = recon_cfg.get("preprocessing", {})
    min_w = int(cfg.get("min_image_width", 320))
    min_h = int(cfg.get("min_image_height", 320))
    blur_thresh = float(cfg.get("blur_laplacian_threshold", 42.0))
    min_cov = float(cfg.get("min_face_coverage_ratio", 0.08))
    min_bright = float(cfg.get("min_brightness", 38.0))
    max_bright = float(cfg.get("max_brightness", 235.0))

    h, w = rgb.shape[:2]
    messages: list[LocalizedMessage] = list(pose_messages)

    if w < min_w or h < min_h:
        messages.append(
            LocalizedMessage(
                code="low_resolution",
                severity="warning",
                en=f"Image resolution ({w}x{h}) is low. Higher resolution photos preserve finer nose and skin details.",
                tr=f"Görüntü çözünürlüğü ({w}x{h}) düşük. Daha yüksek çözünürlük burun ve ten ayrıntılarını iyileştirir.",
            )
        )

    if not landmarks.detected:
        messages.append(
            LocalizedMessage(
                code="no_face_detected",
                severity="error",
                en="No face could be detected clearly in this photo. Please retake in good lighting with your forehead visible and no glasses.",
                tr="Bu fotoğrafta yüz net olarak algılanamadı. Lütfen iyi ışıkta, alnınız açık ve gözlüksüz tekrar çekin.",
            )
        )
        blur_score = compute_sharpness_laplacian(rgb)
        brightness = round(float(np.mean(rgb)), 1)
        return ImageValidationResult(
            slot=slot,
            filename=filename,
            valid=False,
            face_detected=False,
            landmark_source=landmarks.source,
            width=w,
            height=h,
            blur_score=blur_score,
            brightness=brightness,
            face_coverage=0.0,
            pose=pose,
            messages=messages,
            preview_url=preview_url,
        )

    blur_score = compute_sharpness_laplacian(rgb, landmarks.bbox)
    x1, y1, x2, y2 = landmarks.bbox
    face_crop = rgb[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
    brightness = round(float(np.mean(face_crop)) if face_crop.size else float(np.mean(rgb)), 1)

    if blur_score < blur_thresh * 0.45:
        messages.append(
            LocalizedMessage(
                code="severe_blur",
                severity="warning",
                en="Photo looks blurry. Steady the camera for sharper facial texture.",
                tr="Fotoğraf bulanık görünüyor. Daha net bir ten dokusu için kamerayı sabit tutun.",
            )
        )
    elif blur_score < blur_thresh:
        messages.append(
            LocalizedMessage(
                code="mild_blur",
                severity="warning",
                en="Slight motion blur detected; sharper lighting will improve texture crispness.",
                tr="Hafif bulanıklık algılandı; daha iyi ışık dokuyu netleştirecektir.",
            )
        )

    if brightness < min_bright:
        messages.append(
            LocalizedMessage(
                code="underexposed",
                severity="warning",
                en="Photo is dark. Even, bright front lighting gives much better skin tones.",
                tr="Fotoğraf karanlık. Eşit ve aydınlık ön ışık daha doğru ten rengi sağlar.",
            )
        )
    elif brightness > max_bright:
        messages.append(
            LocalizedMessage(
                code="overexposed",
                severity="warning",
                en="Photo is overexposed; facial highlights may look washed out.",
                tr="Fotoğraf aşırı parlak; yüz ayrıntıları patlamış görünebilir.",
            )
        )

    if landmarks.face_coverage < min_cov:
        messages.append(
            LocalizedMessage(
                code="face_too_small",
                severity="warning",
                en="Face occupies a small portion of the frame. Move closer so the face fills most of the image.",
                tr="Yüz karede küçük bir alan kaplıyor. Yüz kadrajın büyük kısmını dolduracak şekilde yaklaşın.",
            )
        )

    if not landmarks.usable_for_reconstruction:
        messages.append(
            LocalizedMessage(
                code="approximate_landmarks",
                severity="warning",
                en="A face was detected, but its features could not be measured reliably. Try another photo or angle.",
                tr="Yüz bulundu ancak yüz noktaları güvenilir biçimde ölçülemedi. Başka bir fotoğraf veya açı deneyin.",
            )
        )
    return ImageValidationResult(
        slot=slot,
        filename=filename,
        valid=landmarks.usable_for_reconstruction,
        face_detected=True,
        landmark_source=landmarks.source,
        width=w,
        height=h,
        blur_score=blur_score,
        brightness=brightness,
        face_coverage=round(landmarks.face_coverage, 3),
        pose=pose,
        messages=messages,
        preview_url=preview_url,
    )
