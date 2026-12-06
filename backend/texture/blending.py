"""Multi-view weighted texture blending, unobserved skin completion, and UV seam dilation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from backend.geometry.registration import CameraView
from backend.texture.color_correction import normalize_views_to_anchor
from backend.texture.completion import complete_surface_texture
from backend.texture.projection import rasterize_uv_surface_maps
from backend.texture.uv_mapping import ensure_uv_coordinates
from backend.texture.visibility import render_camera_depth_buffer


@dataclass
class TextureGenerationResult:
    texture_rgb: np.ndarray  # (H, W, 3) uint8
    observed_mask: np.ndarray  # (H, W) uint8 (255=directly photographed, 0=interpolated/unobserved)
    uvs: np.ndarray  # (N, 2) float32
    coverage_ratio: float


def build_multiview_texture(
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None,
    cameras: list[CameraView],
    resolution: int = 2048,
    cos_power: float = 3.0,
) -> TextureGenerationResult:
    """
    Generate a crisp photographic texture atlas from multiple calibrated camera views:
    1. Rasterize UV surface position & normal maps.
    2. Normalize side/video view exposures toward the frontal anchor in LAB space.
    3. For each camera view, render a depth Z-buffer and project visible surface texels,
       weighting by cos(angle)^cos_power * sharpness * interior_feather.
    4. Blend observed skin/facial texels while keeping an internal `observed_mask`.
    5. Extend photographed scalp/skin colors by 3D surface position and blend UV island borders.
    """
    uv_clean = ensure_uv_coordinates(vertices, faces, uvs)
    H = W = int(resolution)

    valid_mask, pos_map, norm_map = rasterize_uv_surface_maps(
        vertices, normals, faces, uv_clean, resolution=H
    )

    if not cameras:
        # Procedural neutral clinical skin tone fallback if no cameras provided
        tex = np.full((H, W, 3), np.array([214, 180, 162], dtype=np.uint8), dtype=np.uint8)
        obs = np.zeros((H, W), dtype=np.uint8)
        return TextureGenerationResult(texture_rgb=tex, observed_mask=obs, uvs=uv_clean, coverage_ratio=0.0)

    ys, xs = np.where(valid_mask)
    pts_w = pos_map[ys, xs]  # (M, 3)
    nrms_w = norm_map[ys, xs]  # (M, 3)

    corrected_imgs = normalize_views_to_anchor(cameras)

    accum_rgb = np.zeros((len(ys), 3), dtype=np.float32)
    accum_w = np.zeros((len(ys),), dtype=np.float32)

    for cam, img_rgb in zip(cameras, corrected_imgs):
        z_buf, w_z, h_z, sx = render_camera_depth_buffer(vertices, faces, cam, scale_factor=0.45)

        # World -> camera coordinates
        pts_c = pts_w @ cam.R.T + cam.t[None, :]
        zs = pts_c[:, 2]
        front_z = zs > 25.0

        # View vector from surface toward camera center in world coordinates
        cam_center_w = -(cam.R.T @ cam.t)
        view_dir = cam_center_w[None, :] - pts_w
        view_norm = np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-6)
        view_dir /= view_norm
        cos_theta = np.sum(nrms_w * view_dir, axis=1)

        # Project to camera pixels
        safe_z = np.where(front_z, zs, 1.0)
        u_px = cam.K[0, 0] * (pts_c[:, 0] / safe_z) + cam.K[0, 2]
        v_px = cam.K[1, 1] * (pts_c[:, 1] / safe_z) + cam.K[1, 2]

        in_bounds = (
            front_z
            & (cos_theta > 0.14)
            & (u_px >= 1.0)
            & (u_px < cam.width - 2.0)
            & (v_px >= 1.0)
            & (v_px < cam.height - 2.0)
        )

        # Restrict sampling to a generous facial bounding box around detected landmarks
        bx1, by1, bx2, by2 = cam.landmarks.bbox
        bw = max(1, bx2 - bx1)
        bh = max(1, by2 - by1)
        pad_x = 0.25 * bw
        pad_top = 0.38 * bh  # include forehead & hairline
        pad_bot = 0.25 * bh  # include chin/upper neck
        in_face_region = (
            (u_px >= bx1 - pad_x)
            & (u_px <= bx2 + pad_x)
            & (v_px >= by1 - pad_top)
            & (v_px <= by2 + pad_bot)
        )
        active = in_bounds & in_face_region
        if not np.any(active):
            continue

        idx_a = np.where(active)[0]
        ua = u_px[idx_a]
        va = v_px[idx_a]
        za = zs[idx_a]

        # Z-buffer occlusion check (allow 6.5 mm slack for smooth grazing surfaces)
        zx = np.clip(np.round(ua * sx).astype(np.int32), 0, w_z - 1)
        zy = np.clip(np.round(va * (h_z / float(cam.height))).astype(np.int32), 0, h_z - 1)
        z_ref = z_buf[zy, zx]
        visible = za <= (z_ref + 6.5)
        if not np.any(visible):
            continue

        idx_vis = idx_a[visible]
        uv_x = ua[visible].astype(np.float32)
        uv_y = va[visible].astype(np.float32)

        # Bilinear sample from color-corrected view image in chunks < SHRT_MAX (32767)
        n_vis = len(uv_x)
        sampled = np.empty((n_vis, 3), dtype=np.float32)
        chunk_sz = 16384
        for c0 in range(0, n_vis, chunk_sz):
            c1 = min(n_vis, c0 + chunk_sz)
            sampled[c0:c1] = cv2.remap(
                img_rgb,
                uv_x[c0:c1].reshape(-1, 1),
                uv_y[c0:c1].reshape(-1, 1),
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            ).reshape(-1, 3)

        # Smooth feathering near face bbox margins so background/hair borders never stamp onto cheeks
        margin_x = np.minimum(uv_x - (bx1 - pad_x), (bx2 + pad_x) - uv_x) / max(12.0, 0.18 * bw)
        margin_y = np.minimum(uv_y - (by1 - pad_top), (by2 + pad_bot) - uv_y) / max(12.0, 0.18 * bh)
        feather = np.clip(np.minimum(margin_x, margin_y), 0.0, 1.0)

        # Frontal bonus for center-face sharpness; sharpness bonus; cos^p view-angle affinity
        sharp_w = min(1.8, max(0.5, cam.blur_score / 85.0))
        frontal_bonus = 1.35 if abs(cam.yaw) < 16.0 else 1.0
        w_view = (np.power(cos_theta[idx_vis], cos_power)) * sharp_w * frontal_bonus * feather

        accum_rgb[idx_vis] += sampled * w_view[:, None]
        accum_w[idx_vis] += w_view

    tex_float = np.zeros((H, W, 3), dtype=np.float32)
    observed_mask = np.zeros((H, W), dtype=np.uint8)

    obs_idx = accum_w > 1e-4
    if np.any(obs_idx):
        obs_colors = np.clip(accum_rgb[obs_idx] / accum_w[obs_idx, None], 0.0, 255.0)
        tex_float[ys[obs_idx], xs[obs_idx]] = obs_colors
        observed_mask[ys[obs_idx], xs[obs_idx]] = 255

    tex_u8 = complete_surface_texture(
        np.clip(tex_float, 0, 255).astype(np.uint8), observed_mask,
        vertices, normals, faces, uv_clean,
    )

    coverage = float(np.sum(observed_mask > 0)) / max(1.0, float(np.sum(valid_mask)))
    return TextureGenerationResult(
        texture_rgb=tex_u8,
        observed_mask=observed_mask,
        uvs=uv_clean,
        coverage_ratio=round(coverage, 4),
    )
