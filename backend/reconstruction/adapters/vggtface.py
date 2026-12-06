"""VGGTFace (Tsinghua) multi-view topology-aware facial reconstruction adapter."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from backend.geometry.canonical_head import load_canonical_head
from backend.geometry.registration import register_multiview_to_head
from backend.reconstruction.adapters._gpu_utils import (
    align_point_maps_to_head_mm,
    finalize_mesh_result,
    run_farl_face_parsing,
    run_pixel3dmm_uv,
)
from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase
from backend.reconstruction.adapters.vggt import run_vggt_backbone
from backend.reconstruction.base import ReconstructionResult


class VGGTFaceAdapter(ExternalModelAdapterBase):
    model_id = "vggtface"
    display_name = "VGGTFace (Tsinghua)"
    third_party_folder = "vggtface"
    entrypoint_module = "vggtface_infer"
    default_topology_id = "flame_5023"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        self.ensure_ready()
        t0 = time.perf_counter()
        vis_pct = float((options or {}).get("vggtface_visibility_percentile", 70.0))

        vggt_ckpt = Path(self.validator.validate_model("vggt").checkpoints[0].resolved_path)
        facer_ckpt = Path(self.validator.validate_model("facer").checkpoints[0].resolved_path)
        uv_ckpt = Path(self.validator.validate_model("pixel3dmm_uv").checkpoints[0].resolved_path)

        # Stage 1: VGGT multi-view point maps (VRAM freed afterward)
        vggt_out = run_vggt_backbone(views, vggt_ckpt, self.settings.third_party_dir, self.gpu_manager)
        sel_views = vggt_out["selected_views"]
        vggt_pmaps = vggt_out["point_maps"]
        vggt_conf = vggt_out["confidence_maps"]
        peak_vram = float(vggt_out["peak_vram_mb"])

        # Stage 2: FaRL face masks
        masks = run_farl_face_parsing(sel_views, facer_ckpt, self.gpu_manager, size=512)
        peak_vram = max(peak_vram, float(self.gpu_manager.last_peak_vram_mb))

        # Stage 3: Pixel3DMM UV maps
        uv_maps = run_pixel3dmm_uv(sel_views, uv_ckpt, self.settings.third_party_dir, self.gpu_manager, size=512)
        peak_vram = max(peak_vram, float(self.gpu_manager.last_peak_vram_mb))

        # Align VGGT point maps to NoseLab canonical head mm space
        template = load_canonical_head(prefer_flame=True)
        verts_reg, lms_3d, cameras, _ = register_multiview_to_head(template, sel_views)
        _, aligned_pmaps, _ = align_point_maps_to_head_mm(
            vggt_pmaps, vggt_conf, sel_views, verts_reg, lms_3d,
            conf_percentile=float((options or {}).get("pointmap_conf_percentile", 20.0)),
        )

        # Stage 4: VGGTFace UV-KNN lifting across views onto FLAME template vertices
        vf_assets = self.settings.third_party_dir / "vggtface" / "assets"
        uvs_array = np.load(str(vf_assets / "flame_template_uvs.npy")).astype(np.float32)  # (V, 2)
        if uvs_array.shape[0] == 0:
            tpl_mesh = trimesh.load(str(vf_assets / "flame_template.ply"), process=False)
            uvs_array = np.asarray(tpl_mesh.vertices, dtype=np.float32)[:, :2]

        n_verts = len(uvs_array)
        acc_verts = np.zeros((n_verts, 3), dtype=np.float64)
        acc_weights = np.zeros((n_verts,), dtype=np.float64)
        knn_k = 5

        for i in range(len(sel_views)):
            pm_512 = cv2.resize(aligned_pmaps[i], (512, 512), interpolation=cv2.INTER_LINEAR)
            cf_512 = cv2.resize(vggt_conf[i], (512, 512), interpolation=cv2.INTER_LINEAR)
            valid = (masks[i] > 0.45) & np.isfinite(pm_512).all(axis=-1)
            pts_v = pm_512[valid]
            uv_v = uv_maps[i][valid]
            conf_v = np.clip(cf_512[valid], 0.05, 10.0)
            if len(pts_v) < knn_k:
                continue

            distances, indices = cKDTree(uv_v).query(uvs_array, k=knn_k)
            inv_d = 1.0 / (distances + 1e-6)
            inv_d /= np.sum(inv_d, axis=1, keepdims=True)
            v_pts_view = np.sum(inv_d[..., None] * pts_v[indices], axis=1)  # (V, 3)

            max_d = distances.max(axis=1)
            d_thresh = float(np.percentile(max_d, vis_pct))
            vis_mask = max_d <= d_thresh
            mean_conf = np.mean(conf_v[indices], axis=1)
            w_view = np.where(vis_mask, mean_conf / np.maximum(max_d, 1e-3), 0.0)

            acc_verts += v_pts_view * w_view[:, None]
            acc_weights += w_view

        good_v = acc_weights > 1e-6
        fused_verts = acc_verts[good_v] / acc_weights[good_v, None]

        dt = time.perf_counter() - t0
        return finalize_mesh_result(
            src_verts=fused_verts.astype(np.float32),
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
            point_maps=aligned_pmaps,
            confidence_maps=vggt_conf,
            already_aligned=True,
        )
