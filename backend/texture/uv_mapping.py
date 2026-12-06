"""UV coordinate validation and cylindrical-frontal fallback unwrapping."""

from __future__ import annotations

import numpy as np


def ensure_uv_coordinates(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None,
) -> np.ndarray:
    """Validate existing UVs or generate a clean frontal-weighted cylindrical UV map."""
    if uvs is not None and len(uvs) == len(vertices) and np.all(np.isfinite(uvs)):
        return np.clip(uvs.astype(np.float32), 0.005, 0.995)

    v = np.asarray(vertices, dtype=np.float32)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    theta = np.arctan2(x, z)
    u = 0.5 + 0.48 * (theta / np.pi)
    y_min = float(np.min(y))
    y_max = float(np.max(y))
    v_coord = 0.04 + 0.92 * ((y - y_min) / max(1e-4, y_max - y_min))
    return np.clip(np.stack([u, v_coord], axis=-1).astype(np.float32), 0.005, 0.995)
