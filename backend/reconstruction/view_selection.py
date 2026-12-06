"""Choose sharp, angularly diverse views with a stable frontal reference."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np


def select_view_indices(views: list[dict[str, Any]], limit: int) -> list[int]:
    """Use measured pose and image content so upload order does not select keyframes."""
    if not views or limit <= 0:
        return []

    def finite(value: Any) -> float:
        value = float(value)
        return value if math.isfinite(value) else 0.0

    poses = [(finite(v.get("yaw", 0)), finite(v.get("pitch", 0))) for v in views]
    sharpness = [finite(v.get("blur_score", 0)) for v in views]
    fingerprints = [
        hashlib.sha256(np.ascontiguousarray(v["rgb"]).tobytes()).hexdigest()
        for v in views
    ]

    # A clear frontal view anchors the coordinate frame. Group close angles so
    # a one-degree pose fluctuation does not override a much sharper photo.
    first = min(range(len(views)), key=lambda i: (
        round(abs(poses[i][0]) / 10), round(abs(poses[i][1]) / 10),
        -sharpness[i], fingerprints[i],
    ))
    chosen = [first]
    remaining = set(range(len(views))) - {first}
    while remaining and len(chosen) < limit:
        def priority(index: int):
            separation = min(
                math.hypot(poses[index][0] - poses[j][0], poses[index][1] - poses[j][1])
                for j in chosen
            )
            return (-round(separation / 10), -sharpness[index], fingerprints[index])
        selected = min(remaining, key=priority)
        chosen.append(selected)
        remaining.remove(selected)
    return chosen
