"""Thin wrappers around NVIDIA nvdiffrast (differentiable rasterizer) with graceful fallback."""

from __future__ import annotations

import logging
import threading
from typing import Any

import torch

logger = logging.getLogger(__name__)
_ctx: Any = None
_lock = threading.Lock()
_failed = False


def available() -> bool:
    return context() is not None


def context() -> Any:
    global _ctx, _failed
    if _failed or not torch.cuda.is_available():
        return None
    with _lock:
        if _ctx is None:
            try:
                import nvdiffrast.torch as dr

                _ctx = dr.RasterizeCudaContext()
            except Exception as exc:  # pragma: no cover - depends on local build
                logger.warning("nvdiffrast unavailable (%s); using software fallbacks.", exc)
                _failed = True
                return None
    return _ctx


def to_clip(x_cam: torch.Tensor, K: torch.Tensor, width: float, height: float,
            near: float = 10.0, far: float = 5000.0) -> torch.Tensor:
    """OpenCV camera-space points -> clip space such that output row index == image v."""
    z = x_cam[:, 2]
    u = K[0, 0] * x_cam[:, 0] / z.clamp(min=1e-3) + K[0, 2]
    v = K[1, 1] * x_cam[:, 1] / z.clamp(min=1e-3) + K[1, 2]
    xn = 2.0 * u / width - 1.0
    yn = 2.0 * v / height - 1.0
    zn = (z * (far + near) / (far - near) - 2 * far * near / (far - near)) / z.clamp(min=1e-3)
    return torch.stack([xn * z, yn * z, zn * z, z], dim=1)


def render_attr(x_cam: torch.Tensor, faces: torch.Tensor, K: torch.Tensor, width: int, height: int,
                attr: torch.Tensor, res: tuple[int, int], antialias: bool = True):
    """Rasterize camera-space vertices into an (H, W) window and interpolate `attr` (N, C).

    Returns (image (H, W, C), triangle-id map (H, W) with -1 background, depth (H, W)).
    `res` is the output resolution; K/width/height define the window being rendered.
    """
    import nvdiffrast.torch as dr

    ctx = context()
    clip = to_clip(x_cam, K, float(width), float(height))[None]
    rast, _ = dr.rasterize(ctx, clip.contiguous(), faces, resolution=list(res))
    img, _ = dr.interpolate(attr[None].contiguous(), rast, faces)
    if antialias:
        img = dr.antialias(img, rast, clip, faces)
    depth, _ = dr.interpolate(x_cam[None, :, 2:3].contiguous(), rast, faces)
    tri = rast[0, ..., 3].long() - 1
    return img[0], tri, depth[0, ..., 0]
