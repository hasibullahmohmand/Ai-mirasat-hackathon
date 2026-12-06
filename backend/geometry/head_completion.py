"""Full-head template completion for unobserved cranial/neck/ear regions."""

from __future__ import annotations

import numpy as np


def complete_missing_head_regions(
    observed_vertices: np.ndarray,
    template_vertices: np.ndarray,
    observed_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Smoothly blend partially reconstructed facial/frontal meshes with a full-head template
    (FLAME or NoseLab Canonical Head) so back of head, ears, and neck remain watertight.
    """
    if observed_mask is None:
        return observed_vertices.astype(np.float32, copy=True)

    mask = np.asarray(observed_mask, dtype=np.float32).reshape(-1, 1)
    mask = np.clip(mask, 0.0, 1.0)
    blended = mask * observed_vertices.astype(np.float32) + (1.0 - mask) * template_vertices.astype(
        np.float32
    )
    return blended.astype(np.float32)
