"""Pixel3DMM (TUM) dense UV and surface normal facial correspondence adapter."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from backend.geometry.canonical_head import load_canonical_head
from backend.geometry.nose_refinement import refine_nose_from_multiview
from backend.geometry.registration import register_multiview_to_head
from backend.reconstruction.adapters._gpu_utils import (
    finalize_mesh_result,
    load_module_from_file,
    run_pixel3dmm_uv,
)
from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase
from backend.reconstruction.base import ReconstructionResult


def splat_uv_pointmap_views(
    point_maps: np.ndarray,
    uv_maps: np.ndarray,
    masks: np.ndarray | None = None,
    conf_maps: np.ndarray | None = None,
    uv_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Splat multi-view aligned 3D point maps (S, H, W, 3) into canonical UV space (uv_size, uv_size, 3)
    using Pixel3DMM dense UV correspondences (S, H_uv, W_uv, 2) in PyTorch.
    """
    S, H_uv, W_uv, _ = uv_maps.shape
    acc_pts = np.zeros((uv_size * uv_size, 3), dtype=np.float64)
    acc_w = np.zeros((uv_size * uv_size,), dtype=np.float64)

    for i in range(min(S, len(point_maps))):
        pm = point_maps[i]
        if pm.shape[0] != H_uv or pm.shape[1] != W_uv:
            pm = cv2.resize(pm, (W_uv, H_uv), interpolation=cv2.INTER_LINEAR)
        uv = uv_maps[i]
        valid = np.isfinite(pm).all(axis=-1) & np.isfinite(uv).all(axis=-1)
        valid &= (uv[..., 0] > 0.02) & (uv[..., 0] < 0.98) & (uv[..., 1] > 0.02) & (uv[..., 1] < 0.98)

        w = np.ones((H_uv, W_uv), dtype=np.float32)
        if masks is not None and i < len(masks):
            mk = masks[i]
            if mk.shape != (H_uv, W_uv):
                mk = cv2.resize(mk, (W_uv, H_uv), interpolation=cv2.INTER_LINEAR)
            valid &= mk > 0.35
            w *= mk.astype(np.float32)
        if conf_maps is not None and i < len(conf_maps):
            cf = conf_maps[i]
            if cf.shape != (H_uv, W_uv):
                cf = cv2.resize(cf, (W_uv, H_uv), interpolation=cv2.INTER_LINEAR)
            w *= np.clip(cf, 0.05, 10.0)

        if not np.any(valid):
            continue
        pts_v = pm[valid].astype(np.float64)
        uv_v = uv[valid]
        w_v = w[valid].astype(np.float64)

        ix = np.clip(np.round(uv_v[:, 0] * (uv_size - 1)).astype(np.int64), 0, uv_size - 1)
        iy = np.clip(np.round(uv_v[:, 1] * (uv_size - 1)).astype(np.int64), 0, uv_size - 1)
        lin = iy * uv_size + ix

        np.add.at(acc_w, lin, w_v)
        for c in range(3):
            np.add.at(acc_pts[:, c], lin, w_v * pts_v[:, c])

    valid_texel = acc_w > 1e-4
    uv_pmap = np.zeros((uv_size * uv_size, 3), dtype=np.float32)
    uv_pmap[valid_texel] = (acc_pts[valid_texel] / acc_w[valid_texel, None]).astype(np.float32)
    return uv_pmap.reshape(uv_size, uv_size, 3), valid_texel.reshape(uv_size, uv_size)


def views_for_point_maps(views, view_ids, map_count):
    """Resolve backbone maps to photos in map order, including sampled subsets."""
    by_id = {view["view_id"]: view for view in views}
    if (
        len(view_ids) != map_count or len(set(view_ids)) != map_count
        or any(view_id not in by_id for view_id in view_ids)
    ):
        raise ValueError("Point maps must identify the source photo for every view.")
    return [by_id[view_id] for view_id in view_ids]


class Pixel3DMMAdapter(ExternalModelAdapterBase):
    model_id = "pixel3dmm_uv"
    display_name = "Pixel3DMM + FLAME (TUM)"
    third_party_folder = "pixel3dmm"
    entrypoint_module = "pixel3dmm.lightning.p3dmm_network"
    default_topology_id = "flame_5023"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        t0 = time.perf_counter()
        opts = options or {}
        pmap_grid = opts.get("point_maps_grid")
        conf_grid = opts.get("confidence_maps")
        template = load_canonical_head(prefer_flame=True)
        verts_reg, lms_3d, cameras, _ = register_multiview_to_head(template, views)
        peak_vram = float(opts.get("backbone_peak_vram_mb") or 0.0)
        model_name = "FLAME Landmark & Profile Fit"

        if pmap_grid is not None and np.ndim(pmap_grid) == 4:
            if torch is None:
                raise RuntimeError("PyTorch is required for Pixel3DMM inference.")
            self.ensure_ready()
            view_ids = opts.get("point_map_view_ids", ())
            uv_views = views_for_point_maps(views, view_ids, len(pmap_grid))
            if conf_grid is not None and len(conf_grid) != len(pmap_grid):
                raise ValueError("Confidence maps do not match the point-map views.")
            uv_ckpt = Path(self.validator.validate_model(self.model_id).checkpoints[0].resolved_path)
            uv_maps = run_pixel3dmm_uv(uv_views, uv_ckpt, self.settings.third_party_dir, self.gpu_manager, size=512)
            peak_vram = max(peak_vram, self.gpu_manager.last_peak_vram_mb)
            model_name = "FLAME Landmark & Profile Fit (insufficient UV coverage)"
            # Lift aligned multi-view backbone point maps into canonical UV surface and register cleanly
            uv_pmap, uv_mask = splat_uv_pointmap_views(
                np.asarray(pmap_grid, dtype=np.float32),
                uv_maps,
                masks=None,
                conf_maps=np.asarray(conf_grid, dtype=np.float32) if conf_grid is not None else None,
                uv_size=256,
            )

            # Use canonical FLAME template UV layout if cloned under uvfacefusion/assets
            uvf_dir = self.settings.third_party_dir / "uvfacefusion"
            uvf_assets = uvf_dir / "assets"
            uv_npy = uvf_assets / "canonical_mesh_flame_uvs.npy"
            if uv_npy.exists():
                uvf_utils = load_module_from_file(
                    "uvf_reconstruct_mesh_utils", uvf_dir / "reconstruct_mesh_utils.py"
                )
                sample_uv_pointmap_local_masked = uvf_utils.sample_uv_pointmap_local_masked

                v_uvs = torch.from_numpy(np.load(str(uv_npy)).astype(np.float32))
                sampled_v, v_valid, _ = sample_uv_pointmap_local_masked(
                    torch.from_numpy(uv_pmap),
                    torch.from_numpy(uv_mask.astype(np.float32)),
                    v_uvs,
                    radius=3,
                    sigma=1.2,
                    min_valid_neighbors=1,
                )
                good_pts = sampled_v[v_valid > 1e-4].numpy()
                if len(good_pts) >= 200:
                    dt = time.perf_counter() - t0
                    return finalize_mesh_result(
                        src_verts=good_pts,
                        src_lm_pts=None,
                        dst_lm_pts=None,
                        verts_reg=verts_reg,
                        lms_3d=lms_3d,
                        cameras=cameras,
                        template=template,
                        display_name=self.display_name,
                        workflow_name=workflow_name,
                        inference_time=dt,
                        peak_gpu_memory_mb=peak_vram,
                        point_maps=np.asarray(pmap_grid, dtype=np.float32),
                        confidence_maps=np.asarray(conf_grid, dtype=np.float32) if conf_grid is not None else None,
                        already_aligned=True,
                    )

            # Direct UV surface point cloud registration fallback if template UVs weren't matched
            src_pts = uv_pmap[uv_mask]
            if len(src_pts) >= 200:
                dt = time.perf_counter() - t0
                return finalize_mesh_result(
                    src_verts=src_pts,
                    src_lm_pts=None,
                    dst_lm_pts=None,
                    verts_reg=verts_reg,
                    lms_3d=lms_3d,
                    cameras=cameras,
                    template=template,
                    display_name=self.display_name,
                    workflow_name=workflow_name,
                    inference_time=dt,
                    peak_gpu_memory_mb=peak_vram,
                    point_maps=np.asarray(pmap_grid, dtype=np.float32),
                    confidence_maps=np.asarray(conf_grid, dtype=np.float32) if conf_grid is not None else None,
                    already_aligned=True,
                )

        # Fallback if invoked standalone without dense point maps
        dense_pts = opts.get("dense_points_3d")
        verts_final, lms_final = refine_nose_from_multiview(
            verts_reg, lms_3d, template, cameras, dense_points_3d=dense_pts
        )
        dt = time.perf_counter() - t0
        return ReconstructionResult(
            vertices=verts_final,
            faces=template.faces.copy(),
            uv_coordinates=template.uvs.copy(),
            uv_faces=template.uv_faces.copy(),
            texture=None,
            point_maps=None,
            confidence_maps=None,
            camera_intrinsics=[c.K.tolist() for c in cameras],
            camera_extrinsics=[{"R": c.R.tolist(), "t": c.t.tolist()} for c in cameras],
            landmarks_3d={k: v.tolist() for k, v in lms_final.items()},
            topology_id=template.topology_id,
            coordinate_system="noselab_right_handed_y_up_z_front",
            units="mm",
            scale_to_mm=1.0,
            model_name=model_name,
            workflow_name=workflow_name,
            inference_time=round(dt, 3),
            total_processing_time=round(dt, 3),
            peak_gpu_memory_mb=round(peak_vram, 2),
            camera_views=cameras,
            landmark_indices=dict(template.landmark_indices),
        )
