"""Image loading, EXIF orientation normalization, and basic face bounding detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class LoadedImage:
    path: Path
    rgb: np.ndarray  # uint8 (H, W, 3)
    width: int
    height: int
    valid_format: bool
    error_en: str | None = None
    error_tr: str | None = None


def load_and_check_image(image_path: Path) -> LoadedImage:
    """Load an image with EXIF transpose and return an RGB uint8 numpy array."""
    try:
        with Image.open(image_path) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        return LoadedImage(
            path=image_path,
            rgb=rgb,
            width=w,
            height=h,
            valid_format=True,
        )
    except Exception as exc:
        return LoadedImage(
            path=image_path,
            rgb=np.zeros((1, 1, 3), dtype=np.uint8),
            width=0,
            height=0,
            valid_format=False,
            error_en=f"Could not read image file ({exc}). Please upload a valid JPG, PNG, or WEBP photo.",
            error_tr=f"Görüntü dosyası okunamadı ({exc}). Lütfen geçerli bir JPG, PNG veya WEBP fotoğraf yükleyin.",
        )


def compute_face_bbox_from_landmarks(
    pixel_landmarks: np.ndarray, width: int, height: int
) -> tuple[int, int, int, int, float]:
    """Compute clamped (x1, y1, x2, y2, coverage_ratio) from (N, 2+) pixel landmarks."""
    xs = pixel_landmarks[:, 0]
    ys = pixel_landmarks[:, 1]
    x1 = int(max(0, np.floor(np.min(xs))))
    y1 = int(max(0, np.floor(np.min(ys))))
    x2 = int(min(width, np.ceil(np.max(xs))))
    y2 = int(min(height, np.ceil(np.max(ys))))
    box_area = max(0, x2 - x1) * max(0, y2 - y1)
    img_area = max(1, width * height)
    return x1, y1, x2, y2, float(box_area / img_area)


def detect_face_bbox_opencv_fallback(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Fallback Haar face detector when MediaPipe model file is unavailable offline."""
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.exists():
        return None
    clf = cv2.CascadeClassifier(str(cascade_path))
    faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
    if len(faces) == 0:
        return None
    # Largest face
    x, y, w, h = max(faces, key=lambda r: int(r[2]) * int(r[3]))
    return int(x), int(y), int(x + w), int(y + h)
