"""FaRL (CelebAMask-HQ) semantic face parsing used to gate texture samples and fit contours."""

from __future__ import annotations

import logging
import threading
from typing import Any

import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from backend.config import get_settings

logger = logging.getLogger(__name__)

# facer `farl/celebm/448` label order.
LABELS = [
    "background", "neck", "face", "cloth", "r_ear", "l_ear", "r_brow", "l_brow",
    "r_eye", "l_eye", "nose", "inner_mouth", "lower_lip", "upper_lip", "hair",
    "eyeglasses", "hat", "earring", "necklace",
]
L = {name: i for i, name in enumerate(LABELS)}
SKIN_LABELS = [L[k] for k in ("face", "r_brow", "l_brow", "r_eye", "l_eye", "nose",
                               "inner_mouth", "lower_lip", "upper_lip")]
EAR_LABELS = [L["r_ear"], L["l_ear"], L["earring"]]

_lock = threading.Lock()
_model: Any = None
INPUT = 448


def _get_model(device: Any) -> Any:
    global _model
    with _lock:
        if _model is None:
            path = get_settings().model_root / "facer" / "face_parsing.farl.celebm.main_ema_181500_jit.pt"
            _model = torch.jit.load(str(path), map_location=device).eval()
        return _model


def release_parser() -> None:
    global _model
    with _lock:
        _model = None


def _head_crop(view: dict[str, Any]) -> tuple[np.ndarray, float, float, float]:
    """Square crop centred on the face that keeps hair, ears and jaw (x0, y0, size)."""
    lms = view["landmarks"].landmarks_px[:, :2]
    x1, y1 = lms.min(axis=0)
    x2, y2 = lms.max(axis=0)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2) - 0.08 * (y2 - y1)
    size = 1.9 * max(x2 - x1, y2 - y1)
    return np.array([cx - size / 2, cy - size / 2]), size, cx, cy


def parse_views(views: list[dict[str, Any]], device: Any = None) -> list[np.ndarray]:
    """Return a full-resolution uint8 label map per view (see LABELS)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for face parsing.")
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model = _get_model(device)
    out: list[np.ndarray] = []
    for view in views:
        rgb = np.asarray(view["rgb"])
        h, w = rgb.shape[:2]
        origin, size, _, _ = _head_crop(view)
        s = INPUT / size
        M = np.array([[s, 0, -origin[0] * s], [0, s, -origin[1] * s]], dtype=np.float32)
        crop = cv2.warpAffine(rgb, M, (INPUT, INPUT), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT)
        x = torch.from_numpy(crop).permute(2, 0, 1)[None].float().div(255.0).to(device)
        with torch.inference_mode():
            logits = model(x)
            logits = logits[0] if isinstance(logits, (tuple, list)) else logits
            probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()  # (C, 448, 448)
        # Logits may come out at a different resolution than the input crop.
        out_s = probs.shape[-1] / INPUT
        Minv = cv2.invertAffineTransform(M * out_s)
        full = np.zeros((h, w), dtype=np.uint8)
        best = np.full((h, w), -1.0, dtype=np.float32)
        for c in range(probs.shape[0]):
            p = cv2.warpAffine(probs[c], Minv, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=1.0 if c == 0 else 0.0)
            better = p > best
            full[better] = c
            best[better] = p[better]
        out.append(full)
    return out
