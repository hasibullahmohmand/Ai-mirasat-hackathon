"""Refine the cheek and jaw contour from reliable photo silhouettes."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from backend.geometry import nvdr
from backend.geometry.hrn_head_model import HRNHeadModel
from backend.geometry.topology import limit_mesh_deformation
from backend.preprocessing.face_parsing import L, SKIN_LABELS

if TYPE_CHECKING:
    from backend.geometry.head_fitting import FittedView

logger = logging.getLogger(__name__)

# The lower halves of the MediaPipe face oval, in image-left and image-right order.
JAW_OUTLINE = (
    (234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152),
    (454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152),
)


@dataclass
class LowerFaceFit:
    displacement: np.ndarray
    error_before: float  # measured in fractions of the outer-eye distance
    error_after: float
    view_count: int


@dataclass
class _ContourTarget:
    rows: np.ndarray
    center: np.ndarray
    widths: np.ndarray
    reliable: np.ndarray
    against_background: np.ndarray
    chin_rows: np.ndarray
    chin_reliable: np.ndarray
    eye_width: float
    chin_y: float | None


@dataclass
class _ViewContour:
    camera_vertices: torch.Tensor
    to_camera: torch.Tensor
    intrinsics: torch.Tensor
    rows: torch.Tensor
    halves: torch.Tensor
    widths: torch.Tensor
    background: torch.Tensor
    cheek_jaw_mask: torch.Tensor
    chin_mask: torch.Tensor
    has_cheek_jaw: bool
    chin_sides: tuple[bool, bool]
    eye_width: float
    chin_y: float | None
    weight: float


def _chin_width_support(points: np.ndarray, rows: np.ndarray, center: np.ndarray, widths: np.ndarray,
                        reliable: np.ndarray, eye_width: float) -> tuple[np.ndarray, np.ndarray]:
    """Require the lower silhouette and the independently detected jaw outline to agree."""
    chin_y = float(points[152, 1])
    lip_y = float(points[17, 1])
    eye_y = float(points[[33, 263], 1].mean())
    chin_start = max(eye_y + 0.72 * (chin_y - eye_y), lip_y + 0.23 * (chin_y - lip_y))
    chin_rows = rows >= chin_start
    support = np.zeros_like(reliable)
    if not eye_y < lip_y < chin_y:
        return chin_rows, support
    left, right = center - widths[:, 0], center + widths[:, 1]
    for side, (outline, edges) in enumerate(zip(JAW_OUTLINE, (left, right))):
        xy = points[list(outline), :2]
        order = np.argsort(xy[:, 1])
        y, first = np.unique(xy[order, 1], return_index=True)
        projected = np.interp(rows, y, xy[order[first], 0], left=np.nan, right=np.nan)
        tolerance = max(2.0, 0.075 * eye_width)
        support[:, side] = chin_rows & reliable[:, side] & (np.abs(edges - projected) <= tolerance)
    # A short run of landmark matches is too little to infer the shape of the whole chin.
    minimum_rows = max(5, int(np.ceil(0.25 * chin_rows.sum())))
    support[:, support.sum(axis=0) < minimum_rows] = False
    return chin_rows, support


def _scanline_target(labels: np.ndarray, points: np.ndarray) -> _ContourTarget | None:
    """Measure each side of the skin contour only where its boundary is visible."""
    eyes = points[[33, 263], :2]
    eye_center = eyes.mean(axis=0)
    eye_width = float(np.linalg.norm(eyes[0] - eyes[1]))
    chin = points[152, :2]
    height = chin[1] - eye_center[1]
    if eye_width < 28 or height < 30:
        return None
    h, w = labels.shape
    rows = np.arange(max(3, int(eye_center[1] + 0.16 * height)), min(h - 3, int(chin[1] - 2)))
    center = np.rint(np.interp(rows, [eye_center[1], chin[1]], [eye_center[0], chin[0]])).astype(np.int32)
    skin = cv2.morphologyEx(np.isin(labels, SKIN_LABELS).astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((1, 5), dtype=np.uint8)).astype(bool)
    exterior = np.isin(labels, [L["background"], L["neck"], L["cloth"]])
    widths = np.zeros((len(rows), 2), dtype=np.float32)
    reliable = np.zeros_like(widths, dtype=bool)
    against_background = np.zeros_like(widths, dtype=bool)
    for i, (row, x) in enumerate(zip(rows, center)):
        if not (3 <= x < w - 3 and skin[row, x]):
            continue
        left_out = np.flatnonzero(~skin[row, :x])
        right_out = np.flatnonzero(~skin[row, x:])
        left = int(left_out[-1] + 1) if len(left_out) else 0
        right = int(x + right_out[0]) if len(right_out) else w
        widths[i] = [x - left, right - x]
        reliable[i, 0] = left >= 3 and exterior[row, left - 3:left].all()
        reliable[i, 1] = right <= w - 3 and exterior[row, right:right + 3].all()
        against_background[i, 0] = reliable[i, 0] and (labels[row, left - 3:left] == L["background"]).all()
        against_background[i, 1] = reliable[i, 1] and (labels[row, right:right + 3] == L["background"]).all()
    reliable &= widths > 0.11 * eye_width
    reliable[:, reliable.sum(axis=0) < 8] = False
    if not reliable.any():
        return None
    keep = reliable.any(axis=1)
    chin_rows, chin_reliable = _chin_width_support(points, rows, center, widths, reliable, eye_width)
    # Require a visible chin-to-neck transition before using the vertical position of the landmark.
    chin_x, chin_row = np.rint(chin).astype(int)
    radius = max(2, round(0.065 * height))
    support = 0
    if radius <= chin_row < h - radius - 2 and radius <= chin_x < w - radius:
        cols = slice(chin_x - radius, chin_x + radius + 1)
        sample = slice(chin_row - radius, chin_row + radius)
        edges = skin[sample, cols] & exterior[chin_row - radius + 1:chin_row + radius + 1, cols]
        support = int(edges.any(axis=0).sum())
    chin_y = float(chin[1]) if support >= radius else None
    return _ContourTarget(rows[keep], center[keep], widths[keep], reliable[keep], against_background[keep],
                          chin_rows[keep], chin_reliable[keep], eye_width, chin_y)


def _smooth_step(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, 0, 1)
    return value**2 * (3 - 2 * value)


def _width_basis(mean: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Smooth lateral controls per side and height, with zero weight at the central features."""
    eye_y = float(landmarks[[36, 45], 1].mean())
    half_eye_width = float(abs(landmarks[45, 0] - landmarks[36, 0]) / 2)
    height = eye_y - float(landmarks[8, 1])
    x = mean[:, 0] - landmarks[8, 0]
    y = (eye_y - mean[:, 1]) / height
    side = _smooth_step((abs(x) / half_eye_width - 0.69) / 0.33)
    vertical = _smooth_step((y - 0.025) / 0.2) * _smooth_step((1.10 - y) / 0.18)
    depth = _smooth_step((mean[:, 2] - landmarks[[2, 14], 2].mean() + 13) / 16)
    bands = np.exp(-0.5 * ((y[:, None] - np.array([0.27, 0.51, 0.74, 0.92])) / 0.16)**2)
    bands /= np.maximum(bands.sum(axis=1, keepdims=True), 1e-8)
    bands *= (side * vertical * depth)[:, None]
    return np.concatenate([-bands * (x[:, None] < 0), bands * (x[:, None] > 0)], axis=1).astype(np.float32)


def _chin_basis(mean: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    chin = landmarks[8]
    lip_y = float(landmarks[57, 1])
    y, z = mean[:, 1], mean[:, 2]
    below_lip = _smooth_step((lip_y - y - 3) / (lip_y - chin[1] - 3))
    above_neck = _smooth_step((y - chin[1] + 23) / 23)
    front_jaw = _smooth_step((z - chin[2] + 58) / 39)
    return (below_lip * above_neck * front_jaw).astype(np.float32)


def _chin_width_basis(mean: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    half_eye_width = float(abs(landmarks[45, 0] - landmarks[36, 0]) / 2)
    x = (mean[:, 0] - landmarks[8, 0]) / half_eye_width
    support = _chin_basis(mean, landmarks) * _smooth_step((np.abs(x) - 0.10) / 0.36)
    return np.column_stack((-support * (x < 0), support * (x > 0))).astype(np.float32)


def narrow_cheeks_and_jaw(model: HRNHeadModel, neutral: np.ndarray, percentage: float) -> np.ndarray:
    """Return the lateral displacement for an optional taper after the photo fit."""
    template_landmarks = model.mean[model.keypoints68]
    weight = np.abs(_width_basis(model.mean, template_landmarks).sum(axis=1))
    center = neutral[model.keypoints68[[36, 45]], 0].mean()
    proposed = neutral.copy()
    proposed[:, 0] += (center - neutral[:, 0]) * (percentage / 100) * weight
    return limit_mesh_deformation(neutral, proposed, model.split_to_orig[model.faces]) - neutral


def fit_lower_face_contour(model: HRNHeadModel, neutral: np.ndarray, fitted: list[FittedView],
                           views: list[dict[str, Any]], parsings: list[np.ndarray]) -> LowerFaceFit | None:
    """Fit the lower-face outline with pose, depth, and the central facial features fixed."""
    if not nvdr.available():
        return None
    size = 320
    device = torch.device("cuda")
    candidates = []
    for fit, view, parsing in zip(fitted, views, parsings):
        yaw = abs(float(view.get("yaw", 0)))
        pitch = abs(float(view.get("pitch", 0)))
        roll = abs(float(view.get("roll", 0)))
        # The frontal view resolves lateral width. Oblique views still help constrain
        # the visible jaw, with gradually less influence as depth dominates the outline.
        weight = float(np.clip((58 - yaw) / 48, 0, 1)**2 * np.clip((35 - pitch) / 20, 0, 1))
        if weight < 0.15 or roll > 30:
            continue
        points = np.asarray(view["landmarks"].landmarks_px[:468, :2])
        lo, hi = points.min(axis=0), points.max(axis=0)
        scale = size / (1.55 * float((hi - lo).max()))
        offset = size / 2 - scale * (lo + hi) / 2
        affine = np.column_stack([np.eye(2) * scale, offset])
        crop = cv2.warpAffine(parsing, affine, (size, size), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=L["hat"])
        target = _scanline_target(crop, points * scale + offset)
        if target is None:
            continue
        left = np.arange(size)[None, :] < target.center[:, None]
        selected = np.stack([left, ~left], axis=1).astype(np.float32)
        K = np.vstack([affine @ fit.K, fit.K[2]])
        chin_visible = yaw <= 35 and pitch <= 22 and roll <= 20
        chin_mask = target.chin_reliable & chin_visible
        cheek_jaw_mask = target.reliable & ~target.chin_rows[:, None]
        chin_sides = (bool(chin_mask[:, 0].any()), bool(chin_mask[:, 1].any()))
        chin_y = target.chin_y if chin_visible else None
        tensors = [fit.vertices @ fit.R.T + fit.t, fit.R.T, K, target.rows,
                   selected, target.widths, target.against_background, cheek_jaw_mask, chin_mask]
        xcam, rotation, Kc, rows, halves, widths, background, cheek_jaw, chin = [
            torch.as_tensor(val, device=device) for val in tensors
        ]
        candidates.append(_ViewContour(xcam.float(), rotation.float(), Kc.float(), rows, halves, widths,
                                       background, cheek_jaw, chin, bool(cheek_jaw_mask.any()), chin_sides,
                                       target.eye_width, chin_y, weight))
    if not candidates:
        return None

    faces = model.split_to_orig[model.faces]
    triangles = torch.as_tensor(faces, dtype=torch.int32, device=device)
    # The skin-to-neck edge is internal. The skin-to-background boundary must match the
    # visible outline of the head, including any template vertices outside the face region.
    attrs = np.column_stack((model.face_region, np.ones_like(model.face_region)))
    face_attr = torch.as_tensor(attrs, dtype=torch.float32, device=device)
    template_landmarks = model.mean[model.keypoints68]
    chin_zone = _chin_basis(model.mean, template_landmarks)
    width_fields = _width_basis(model.mean, template_landmarks) * (1 - chin_zone[:, None])
    basis = torch.as_tensor(width_fields, device=device)
    supported = np.any([view.chin_sides for view in candidates], axis=0)
    chin_width = torch.as_tensor(_chin_width_basis(model.mean, template_landmarks) * supported, device=device)
    chin_height = torch.as_tensor(chin_zone, device=device) * any(v.chin_y is not None for v in candidates)
    chin_idx = int(model.keypoints68[8])
    cheeks = torch.zeros(basis.shape[1], device=device, requires_grad=True)
    chin = torch.zeros(3, device=device)
    cheek_weight = sum(view.weight for view in candidates if view.has_cheek_jaw) or 1.0
    chin_weight = sum(view.weight for view in candidates if any(view.chin_sides)) or 1.0
    height_weight = sum(view.weight for view in candidates if view.chin_y is not None) or 1.0

    def displacement() -> torch.Tensor:
        lateral = basis @ cheeks + chin_width @ chin[:2]
        return torch.stack([lateral, chin_height * chin[2], torch.zeros_like(chin_height)], 1)

    def measure(displacement: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        contour_loss = torch.zeros((), device=device)
        chin_loss = torch.zeros((), device=device)
        width_error = torch.zeros((), device=device)
        chin_error = torch.zeros((), device=device)
        height_error = torch.zeros((), device=device)
        for view in candidates:
            camera = view.camera_vertices + displacement @ view.to_camera
            mask, _, _ = nvdr.render_attr(camera.contiguous(), triangles, view.intrinsics, size, size,
                                           face_attr, (size, size))
            scanlines = mask[view.rows].clamp(0, 1)
            skin = (scanlines[:, None, :, 0] * view.halves).sum(dim=-1)
            head = (scanlines[:, None, :, 1] * view.halves).sum(dim=-1)
            extent = torch.where(view.background, head, skin)
            if view.has_cheek_jaw:
                residual = ((extent - view.widths) / view.eye_width)[view.cheek_jaw_mask]
                weight = view.weight / cheek_weight
                contour_loss = contour_loss + weight * F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=0.025)
                width_error = width_error + weight * residual.abs().mean()
            if any(view.chin_sides):
                residual = ((extent - view.widths) / view.eye_width)[view.chin_mask]
                weight = 0.65 * view.weight / chin_weight
                chin_loss = chin_loss + weight * F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=0.025)
                chin_error = chin_error + weight * residual.abs().mean()
            if view.chin_y is not None:
                point = camera[chin_idx]
                vertical = ((point @ view.intrinsics[1]) / point[2].clamp(min=1) - view.chin_y) / view.eye_width
                weight = 0.4 * view.weight / height_weight
                chin_loss = chin_loss + weight * F.smooth_l1_loss(vertical, torch.zeros_like(vertical), beta=0.025)
                height_error = height_error + weight * vertical.abs()
        return torch.stack((contour_loss, chin_loss)), torch.stack((width_error, chin_error, height_error))

    def accept(base: np.ndarray, change: np.ndarray, reference: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
        """Back off a step if it would degrade another observed part of the outline."""
        baseline = float(reference.sum())
        best, best_error = base, reference
        with torch.no_grad():
            for scale in (1.0, 0.65, 0.4, 0.2):
                proposed = neutral + base + scale * change
                safe = limit_mesh_deformation(neutral, proposed, faces) - neutral
                _, error = measure(torch.as_tensor(safe, device=device))
                score = float(error.sum())
                if (np.isfinite(score) and bool((error <= reference + 0.003).all())
                        and baseline - score >= max(0.0007, 0.03 * baseline)
                        and score < float(best_error.sum())):
                    best, best_error = safe, error
        return best, best_error

    with torch.no_grad():
        _, initial = measure(displacement())
    before = float(initial.sum())
    if before < 0.012:
        logger.debug("Lower-face contour already close (%.4f eye widths)", before)
        return None
    optimizer = torch.optim.Adam([cheeks], lr=0.55)
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        losses, _ = measure(displacement())
        controls = cheeks.reshape(2, -1) / 12
        loss = losses[0] + 0.0015 * controls.square().mean() + 0.002 * controls.diff(dim=1).square().mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            cheeks.clamp_(-18, 18)
    fitted = displacement().detach().cpu().numpy()
    accepted, error = accept(np.zeros_like(neutral), fitted, initial)

    if bool(supported.any()) or any(view.chin_y is not None for view in candidates):
        base = torch.as_tensor(accepted, device=device)
        chin.requires_grad_(True)
        optimizer = torch.optim.Adam([chin], lr=0.45)
        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            delta = torch.stack((chin_width @ chin[:2], chin_height * chin[2], torch.zeros_like(chin_height)), 1)
            losses, _ = measure(base + delta)
            loss = losses[1] + 0.002 * (chin / 6).square().mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                chin.clamp_(-10, 10)
        delta = torch.stack((chin_width @ chin[:2], chin_height * chin[2], torch.zeros_like(chin_height)), 1)
        accepted, error = accept(accepted, delta.detach().cpu().numpy(), error)

    after = float(error.sum())
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("Lower-face errors (cheek/jaw, chin width, chin height) %s → %s",
                     initial.cpu().numpy().round(4), error.cpu().numpy().round(4))
    return LowerFaceFit(accepted, before, after, len(candidates)) if after < before else None
