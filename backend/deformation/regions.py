"""Anatomical nasal sub-region weight kernels with smooth C^2 boundary falloff."""

from __future__ import annotations

import numpy as np


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    if edge1 < edge0:
        t = np.clip((x - edge1) / max(1e-6, edge0 - edge1), 0.0, 1.0)
        return 1.0 - (t * t * (3.0 - 2.0 * t))
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def wendland_c2(dist: np.ndarray, radius: float) -> np.ndarray:
    """Compactly supported C^2 Wendland radial kernel (strictly 0 for dist >= radius)."""
    r = np.clip(dist / max(1e-6, radius), 0.0, 1.0)
    return ((1.0 - r) ** 4) * (4.0 * r + 1.0)


def anisotropic_kernel(
    vertices: np.ndarray,
    center: np.ndarray,
    radii: tuple[float, float, float],
) -> np.ndarray:
    """Ellipsoidal Wendland C^2 kernel centered at `center` with semi-axes `(rx, ry, rz)` in mm."""
    rx, ry, rz = radii
    dx = (vertices[:, 0] - center[0]) / max(1e-3, rx)
    dy = (vertices[:, 1] - center[1]) / max(1e-3, ry)
    dz = (vertices[:, 2] - center[2]) / max(1e-3, rz)
    norm_d = np.sqrt(dx * dx + dy * dy + dz * dz)
    return wendland_c2(norm_d, 1.0).astype(np.float32)


def smootherstep_c2(t: np.ndarray) -> np.ndarray:
    """Quintic C^2 smootherstep in [0, 1] with zero 1st and 2nd derivatives at endpoints."""
    tc = np.clip(t, 0.0, 1.0)
    return (tc * tc * tc * (tc * (tc * 6.0 - 15.0) + 10.0)).astype(np.float32)


def plateau_c2(norm_dist: np.ndarray, plateau: float = 0.28) -> np.ndarray:
    """Flat-topped compactly supported C^2 radial kernel (1 inside plateau, 0 for r >= 1)."""
    p = float(np.clip(plateau, 0.0, 0.85))
    t = (norm_dist - p) / max(1e-6, 1.0 - p)
    return (1.0 - smootherstep_c2(t)).astype(np.float32)


def anisotropic_sculpt_kernel(
    vertices: np.ndarray,
    center: np.ndarray,
    radii: tuple[float, float, float],
    plateau: float = 0.28,
) -> np.ndarray:
    """Broad flat-topped C^2 ellipsoidal kernel for organic non-pointy nasal sculpting."""
    rx, ry, rz = radii
    dx = (vertices[:, 0] - center[0]) / max(1e-3, rx)
    dy = (vertices[:, 1] - center[1]) / max(1e-3, ry)
    dz = (vertices[:, 2] - center[2]) / max(1e-3, rz)
    norm_d = np.sqrt(dx * dx + dy * dy + dz * dz)
    return plateau_c2(norm_d, plateau=plateau)


def capsule_sculpt_kernel(
    vertices: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    radii: tuple[float, float, float],
    plateau: float = 0.25,
) -> np.ndarray:
    """Broad flat-topped C^2 kernel around the 3D segment p0->p1 (for dorsal bridge & sidewalls)."""
    seg = (p1 - p0).astype(np.float32)
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq < 1e-6:
        return anisotropic_sculpt_kernel(vertices, p0, radii, plateau=plateau)
    rel = vertices - p0[None, :]
    t = np.clip((rel @ seg) / seg_len_sq, 0.0, 1.0)
    closest = p0[None, :] + t[:, None] * seg[None, :]
    rx, ry, rz = radii
    dx = (vertices[:, 0] - closest[:, 0]) / max(1e-3, rx)
    dy = (vertices[:, 1] - closest[:, 1]) / max(1e-3, ry)
    dz = (vertices[:, 2] - closest[:, 2]) / max(1e-3, rz)
    norm_d = np.sqrt(dx * dx + dy * dy + dz * dz)
    return plateau_c2(norm_d, plateau=plateau)


def bilateral_signed_ramp(x: np.ndarray, inner_deadzone_mm: float = 2.5, full_mm: float = 10.0) -> np.ndarray:
    """Smooth zero-crossing lateral ramp in [-1, 1] ensuring midline X=0 never tears."""
    mag = smoothstep(inner_deadzone_mm, full_mm, np.abs(x))
    return (np.sign(x) * mag).astype(np.float32)
