"""A continuous UV chart for the photographed nose on the shared head template."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class NoseAtlas:
    faces: np.ndarray
    uvs: np.ndarray
    source_vertices: np.ndarray
    nose_faces: np.ndarray


def _disk_uv(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Map a disk to a convex boundary and solve the interior with positive edge weights."""
    edges, counts = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
                              axis=0, return_counts=True)
    boundary_edges = edges[counts == 1]
    neighbours: dict[int, list[int]] = {}
    for a, b in boundary_edges.tolist():
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    if (not neighbours or any(len(adj) != 2 for adj in neighbours.values())
            or counts.max() > 2 or len(vertices) - len(edges) + len(faces) != 1):
        raise ValueError("The nose atlas requires a disk-shaped template patch")
    start = max(neighbours, key=lambda index: vertices[index, 0])
    ring = [start]
    previous, current = start, neighbours[start][0]
    while current != start:
        ring.append(current)
        a, b = neighbours[current]
        previous, current = current, b if a == previous else a
    if len(ring) != len(neighbours):
        raise ValueError("The nose atlas requires a single boundary")
    ring = np.asarray(ring)
    boundary = vertices[ring]
    lengths = np.linalg.norm(np.roll(boundary, -1, axis=0) - boundary, axis=1)
    angles = np.r_[0, np.cumsum(lengths[:-1])] * (2 * np.pi / lengths.sum())
    uv = np.zeros((len(vertices), 2), dtype=np.float64)
    uv[ring] = np.column_stack([np.cos(angles), np.sin(angles)])
    inner = np.setdiff1d(np.arange(len(vertices)), ring)
    a, b = edges.T
    size = (len(vertices), len(vertices))
    adjacency = coo_matrix((np.ones(2 * len(edges)), (np.r_[a, b], np.r_[b, a])), shape=size).tocsr()
    laplacian = diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency
    uv[inner] = spsolve(laplacian[inner][:, inner], adjacency[inner][:, ring] @ uv[ring])
    ab = uv[faces[:, 1]] - uv[faces[:, 0]]
    ac = uv[faces[:, 2]] - uv[faces[:, 0]]
    signed_area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    if not (np.all(signed_area > 0) or np.all(signed_area < 0)):
        raise ValueError("The nose chart contains a flipped or collapsed triangle")
    if signed_area[0] < 0:
        uv[:, 1] *= -1
    return uv


def build_nose_atlas(mean: np.ndarray, faces: np.ndarray, uvs: np.ndarray,
                     split_to_orig: np.ndarray, keypoints68: np.ndarray) -> NoseAtlas:
    """Place the same welded template patch in free atlas space for every fitted subject."""
    welded = split_to_orig[faces]
    centers = mean[welded].mean(axis=1)
    landmarks = mean[keypoints68]
    alar_width = np.linalg.norm(landmarks[35] - landmarks[31])
    center = (landmarks[28] + landmarks[33]) * 0.5
    x = (centers[:, 0] - center[0]) / (0.88 * alar_width)
    y = (centers[:, 1] - center[1]) / (0.93 * alar_width)
    nose_faces = (x**2 + y**2 < 1) & (centers[:, 2] > center[2] - 2 * alar_width)
    if not nose_faces.any():
        raise ValueError("The nose atlas found no template faces")
    vertices, local_faces = np.unique(welded[nose_faces], return_inverse=True)
    local_faces = local_faces.reshape(-1, 3)
    chart = _disk_uv(mean[vertices], local_faces)

    # Search in normalized atlas space so resolution and subject shape never move the chart.
    size, diameter, padding = 1024, 128, 8
    occupied = np.zeros((size, size), dtype=np.uint8)
    pixels = np.rint((uvs * [size, -size] + [-0.5, size - 0.5]) * 4).astype(np.int32)
    for face in faces:
        cv2.fillConvexPoly(occupied, pixels[face], 1, shift=2)
    free = cv2.erode(1 - occupied, np.ones((diameter + 2 * padding + 1,) * 2, np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if not free.any():
        raise ValueError("The head texture atlas has no room for the nose chart")
    clearance = cv2.distanceTransform(1 - occupied, cv2.DIST_L2, 5) * free
    cy, cx = np.unravel_index(np.argmax(clearance), clearance.shape)
    chart = chart * (diameter / (2 * size)) + np.array([cx + 0.5, size - cy - 0.5]) / size

    new_faces = faces.copy()
    new_faces[nose_faces] = len(uvs) + local_faces
    original_ids, representatives = np.unique(split_to_orig, return_index=True)
    source_vertices = np.r_[np.arange(len(uvs)), representatives[np.searchsorted(original_ids, vertices)]]
    return NoseAtlas(new_faces, np.concatenate([uvs, chart.astype(uvs.dtype)]), source_vertices, nose_faces)
