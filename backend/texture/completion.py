"""Extend photographed surface colors into unobserved parts of the head."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from backend.texture.projection import rasterize_uv_surface_maps


def complete_surface_texture(
    texture_rgb: np.ndarray,
    observed_mask: np.ndarray,
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
) -> np.ndarray:
    """Fill by head position so separate UV islands can share skin and scalp colors.

    Work on a bounded atlas, preserve every directly observed texel, and keep the
    observation mask separate so extrapolated colors never count as photo coverage.
    """
    height, width = texture_rgb.shape[:2]
    size = min(512, height, width)
    valid, positions, _ = rasterize_uv_surface_maps(vertices, normals, faces, uvs, size)
    mask = (observed_mask > 0).astype(np.float32)
    support = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
    weighted = cv2.resize(
        texture_rgb.astype(np.float32) * mask[..., None],
        (size, size), interpolation=cv2.INTER_AREA,
    )
    colors = weighted / np.maximum(support[..., None], 1e-6)
    observed = valid & (support > 0.5)
    missing = valid & ~observed

    if not observed.any():
        return texture_rgb.copy()

    points = positions[observed]
    samples = colors[observed]
    # Deterministically bound the nearest-neighbor search and avoid allocating
    # full-resolution 3D arrays for 2048/4096 textures.
    step = max(1, int(np.ceil(len(points) / 40000)))
    points, samples = points[::step], samples[::step]
    query = positions[missing]

    # Pair sides symmetrically and emphasize height. Behind the ears, use side
    # and back samples so eyebrows, eyes and lips cannot be extended onto scalp.
    features = points.copy()
    features[:, 0] = np.abs(features[:, 0])
    features[:, 1] *= 2.5
    targets = query.copy()
    targets[:, 0] = np.abs(targets[:, 0])
    targets[:, 1] *= 2.5

    head_center_z = float(np.median(vertices[:, 2]))
    side_samples = points[:, 2] <= head_center_z + 15.0
    rear = query[:, 2] < head_center_z
    completed = np.empty((len(query), 3), dtype=np.float32)
    for selection, donors in ((~rear, np.ones(len(points), dtype=bool)), (rear, side_samples)):
        if not selection.any():
            continue
        if donors.sum() < 8:
            donors = np.ones(len(points), dtype=bool)
        donor_colors = samples[donors]
        distances, neighbors = cKDTree(features[donors]).query(
            targets[selection], k=min(8, len(donor_colors)),
        )
        if distances.ndim == 1:
            completed[selection] = donor_colors[neighbors]
        else:
            weights = 1.0 / np.maximum(distances, 0.5) ** 2
            completed[selection] = (
                donor_colors[neighbors] * weights[..., None]
            ).sum(axis=1) / weights.sum(axis=1, keepdims=True)

    # Ears include red creases and bright background contamination. Their
    # colors should not be propagated across the entire back of the skull.
    top_y = float(np.percentile(vertices[:, 1], 98))
    scalp_start = top_y * 0.35
    scalp = (points[:, 1] > scalp_start) & (points[:, 2] < head_center_z + 55)
    if scalp.sum() > 20 and rear.any():
        scalp_colors = samples[scalp]
        luminance = scalp_colors @ np.array([0.2126, 0.7152, 0.0722])
        # Use the central dark range to extend visible hair, retaining a
        # skin-colored result for a scalp whose photographed samples are bare.
        lower, upper = np.percentile(luminance, (15, 55))
        scalp_color = np.median(scalp_colors[(luminance >= lower) & (luminance <= upper)], axis=0)
        neck = (points[:, 1] < -20) & (points[:, 1] > -65) & (np.abs(points[:, 0]) < 50)
        skin_color = np.median(samples[neck], axis=0) if neck.sum() > 20 else np.median(samples, axis=0)
        hair_weight = np.clip((query[rear, 1] + 30) / max(25.0, scalp_start + 10), 0, 1)
        hair_weight = hair_weight * hair_weight * (3 - 2 * hair_weight)
        rear_fill = skin_color * (1 - hair_weight[:, None]) + scalp_color * hair_weight[:, None]
        # Keep the local extension at the photographed boundary, then blend
        # toward region-specific scalp/neck colors deeper into the unseen back.
        depth_weight = np.clip((head_center_z - query[rear, 2]) / 20, 0, 1)[:, None]
        completed[rear] = completed[rear] * (1 - depth_weight) + rear_fill * depth_weight

    colors[missing] = completed
    # Fill UV gutters from the closest surface texel. Dilation of RGB channels
    # independently can create false bright/color fringes at UV island edges.
    _, labels = cv2.distanceTransformWithLabels(
        (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    palette = np.zeros((int(labels.max()) + 1, 3), dtype=np.float32)
    palette[labels[valid]] = colors[valid]
    colors[~valid] = palette[labels[~valid]]

    fill = cv2.resize(colors, (width, height), interpolation=cv2.INTER_LINEAR)
    # Feather just outside photographed areas using normalized local photo
    # colors. The old expression blended the fill with itself and had no effect.
    sigma = max(1.0, min(height, width) / 256.0)
    local_support = cv2.GaussianBlur(mask, (0, 0), sigma)
    local_color = cv2.GaussianBlur(
        texture_rgb.astype(np.float32) * mask[..., None], (0, 0), sigma,
    ) / np.maximum(local_support[..., None], 1e-6)
    blend = np.clip(local_support * 2, 0, 1)[..., None]
    fill = fill * (1 - blend) + local_color * blend
    result = np.clip(fill, 0, 255).astype(np.uint8)
    result[mask > 0] = texture_rgb[mask > 0]
    return result
