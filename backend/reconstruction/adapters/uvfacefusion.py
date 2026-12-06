"""UVFaceFusion (Tsinghua) primary multi-view facial reconstruction adapter."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from backend.geometry.canonical_head import load_canonical_head
from backend.geometry.registration import register_multiview_to_head
from backend.geometry.topology import limit_mesh_deformation
from backend.reconstruction.adapters._gpu_utils import (
    load_module_from_file,
    run_farl_face_parsing,
    run_pixel3dmm_uv,
    umeyama_similarity,
)
from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase
from backend.reconstruction.adapters.pixel3dmm import splat_uv_pointmap_views
from backend.reconstruction.adapters.vggt import run_vggt_backbone
from backend.reconstruction.base import ReconstructionResult
from backend.reconstruction.view_selection import select_view_indices


def _fit_fused_face(template, registered, canonical_uv, fused, valid):
    """Transfer a partial face onto its corresponding full-head FLAME vertices."""
    # UVFaceFusion's image-space V is inverted relative to OBJ texture V.
    # Its reference atlas also shifts U by 0.0075 (the midline is at 0.5039).
    model_uv = np.column_stack((template.uvs[:, 0] + 0.0075, 1 - template.uvs[:, 1]))
    distance, index = cKDTree(canonical_uv).query(model_uv)
    matched = (distance < 1e-5) & valid[index] & np.isfinite(fused[index]).all(axis=1)
    if np.count_nonzero(matched) < 20:
        raise ValueError("Insufficient FLAME vertex correspondences for UVFaceFusion.")

    source = fused[index[matched]]
    target = registered[matched]
    scale, rotation, shift = umeyama_similarity(source, target)
    residual = (source @ rotation.T) * scale + shift - target
    # Large prediction errors around occlusions must not collapse the lips or
    # pull the skull into the partial scan. Extend smooth local offsets to the
    # edge of the observed face; distant scalp, shoulders and neck stay fitted.
    length = np.linalg.norm(residual, axis=1)
    residual *= np.minimum(1.0, 10.0 / np.maximum(length, 1e-6))[:, None]
    distances, neighbors = cKDTree(target).query(registered, k=8)
    weights = np.exp(-0.5 * (distances / 5.0) ** 2)
    offset = (weights[..., None] * residual[neighbors]).sum(axis=1)
    offset /= np.maximum(1.0, weights.sum(axis=1))[:, None]
    return limit_mesh_deformation(registered, registered + offset, template.faces)


class UVFaceFusionAdapter(ExternalModelAdapterBase):
    model_id = "uvfacefusion"
    display_name = "UVFaceFusion (Tsinghua)"
    third_party_folder = "uvfacefusion"
    entrypoint_module = "models"
    default_topology_id = "flame_5023"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        if torch is None:
            raise RuntimeError("PyTorch is required for UVFaceFusion inference.")

        self.ensure_ready()
        t0 = time.perf_counter()

        vggt_ckpt = Path(self.validator.validate_model("vggt").checkpoints[0].resolved_path)
        facer_ckpt = Path(self.validator.validate_model("facer").checkpoints[0].resolved_path)
        uv_ckpt = Path(self.validator.validate_model("pixel3dmm_uv").checkpoints[0].resolved_path)
        fusion_ckpt = Path(self.validator.validate_model(self.model_id).checkpoints[0].resolved_path)

        # Stage 1: VGGT multi-view dense geometry + cameras (VRAM freed afterward)
        vggt_out = run_vggt_backbone(views, vggt_ckpt, self.settings.third_party_dir, self.gpu_manager)
        sel_views = vggt_out["selected_views"]
        vggt_pmaps = vggt_out["point_maps"]  # (S, 518, 518, 3)
        vggt_conf = vggt_out["confidence_maps"]
        peak_vram = float(vggt_out["peak_vram_mb"])

        # Stage 2: FaRL face parsing masks (VRAM freed afterward)
        masks = run_farl_face_parsing(sel_views, facer_ckpt, self.gpu_manager, size=512)
        peak_vram = max(peak_vram, float(self.gpu_manager.last_peak_vram_mb))

        # Stage 3: Pixel3DMM dense UV maps (VRAM freed afterward)
        uv_maps = run_pixel3dmm_uv(sel_views, uv_ckpt, self.settings.third_party_dir, self.gpu_manager, size=512)
        peak_vram = max(peak_vram, float(self.gpu_manager.last_peak_vram_mb))

        # Stage 4: MultiViewFusionCompletionNet in canonical FLAME UV space (without open3d)
        uvf_dir = self.settings.third_party_dir / "uvfacefusion"
        uvf_models = load_module_from_file("uvf_models", uvf_dir / "models.py")
        uvf_utils = load_module_from_file("uvf_reconstruct_mesh_utils", uvf_dir / "reconstruct_mesh_utils.py")
        MultiViewFusionCompletionNet = uvf_models.MultiViewFusionCompletionNet
        sample_uv_pointmap_local_masked = uvf_utils.sample_uv_pointmap_local_masked

        canon_mesh = trimesh.load(str(uvf_dir / "assets" / "canonical_mesh_flame.ply"), process=False)
        canon_verts = np.asarray(canon_mesh.vertices, dtype=np.float32)
        canon_uvs = np.load(str(uvf_dir / "assets" / "canonical_mesh_flame_uvs.npy")).astype(np.float32)
        canon_uvs_t = torch.from_numpy(canon_uvs)

        uv_size = 256
        fuse_idx = select_view_indices(sel_views, 4)

        pred_uv_list: list[Any] = []
        valid_mask_list: list[Any] = []

        for vid in fuse_idx:
            pm_512 = cv2.resize(vggt_pmaps[vid], (512, 512), interpolation=cv2.INTER_LINEAR)
            cf_512 = cv2.resize(vggt_conf[vid], (512, 512), interpolation=cv2.INTER_LINEAR)
            uv_pm_single, uv_valid_single = splat_uv_pointmap_views(
                pm_512[None, ...],
                uv_maps[vid : vid + 1],
                masks=masks[vid : vid + 1],
                conf_maps=cf_512[None, ...],
                uv_size=uv_size,
            )

            v_obs, v_val, _ = sample_uv_pointmap_local_masked(
                torch.from_numpy(uv_pm_single),
                torch.from_numpy(uv_valid_single.astype(np.float32)),
                canon_uvs_t,
                radius=2,
                sigma=1.0,
                min_valid_neighbors=1,
            )
            good_v = (v_val > 1e-4).numpy()
            pts_src = v_obs.numpy()[good_v]
            pts_dst = canon_verts[good_v]
            if len(pts_src) >= 12:
                try:
                    s, R, t = umeyama_similarity(pts_src, pts_dst)
                    pts_flat = uv_pm_single.reshape(-1, 3)
                    m_flat = uv_valid_single.reshape(-1)
                    pts_flat[m_flat] = (s * (R @ pts_flat[m_flat].T).T + t[None, :]).astype(np.float32)
                    uv_pm_single = pts_flat.reshape(uv_size, uv_size, 3)
                except Exception:
                    pass

            pred_uv_list.append(torch.from_numpy(uv_pm_single))
            valid_mask_list.append(torch.from_numpy(uv_valid_single.astype(np.float32)))

        pred_t = torch.stack(pred_uv_list, dim=0).permute(0, 3, 1, 2).unsqueeze(0)  # (1, K, 3, S, S)
        mask_t = torch.stack(valid_mask_list, dim=0).unsqueeze(1).unsqueeze(0)  # (1, K, 1, S, S)

        def _load_fusion(device: Any, dtype: Any) -> Any:
            net = MultiViewFusionCompletionNet(
                in_channels=3,
                out_channels=3,
                base_channels=48,
                use_mask=False,
                norm_type="gn",
                num_groups=8,
                use_output_residual=True,
            )
            ckpt = torch.load(str(fusion_ckpt), map_location="cpu", weights_only=False)
            sd = ckpt.get("model", ckpt)
            net.load_state_dict(sd, strict=True)
            del ckpt, sd
            net.to(device=device)
            net.eval()
            return net

        def _infer(fusion_net: Any):
            device = self.gpu_manager.device
            with torch.inference_mode():
                out_t = fusion_net(pred_t.to(device=device, dtype=torch.float32), mask_t.to(device=device, dtype=torch.float32))
                pred_uv_full = out_t[0].permute(1, 2, 0).detach().float().cpu()  # (S, S, 3)
                full_mask = torch.ones((uv_size, uv_size), dtype=torch.float32)
                fused_verts_t, fused_valid_t, _ = sample_uv_pointmap_local_masked(
                    pred_uv_full, full_mask, canon_uvs_t, radius=2, sigma=1.0, min_valid_neighbors=1
                )
            return fused_verts_t, fused_valid_t

        fused_verts_t, fused_valid_t = self.gpu_manager.run_model(self.model_id, _load_fusion, _infer)

        peak_vram = max(peak_vram, float(self.gpu_manager.last_peak_vram_mb))

        fused_verts = fused_verts_t.numpy().astype(np.float32)
        template = load_canonical_head(prefer_flame=True)
        if template.topology_id != "flame_full_uv":
            raise RuntimeError("UVFaceFusion needs the full FLAME head_template.obj in third_party/pixel3dmm/assets.")
        registered, _, cameras, _ = register_multiview_to_head(template, views)
        vertices = _fit_fused_face(template, registered, canon_uvs, fused_verts, (fused_valid_t > 1e-4).numpy())
        return ReconstructionResult(
            vertices=vertices, faces=template.faces, uv_coordinates=template.uvs,
            uv_faces=template.uv_faces, texture=None, point_maps=None, confidence_maps=None,
            camera_intrinsics=[c.K.tolist() for c in cameras],
            camera_extrinsics=[{"R": c.R.tolist(), "t": c.t.tolist()} for c in cameras],
            landmarks_3d={k: vertices[i].tolist() for k, i in template.landmark_indices.items()},
            topology_id=template.topology_id, coordinate_system="noselab_right_handed_y_up_z_front",
            units="mm", scale_to_mm=1.0, model_name=self.display_name, workflow_name=workflow_name,
            inference_time=time.perf_counter() - t0, total_processing_time=time.perf_counter() - t0,
            peak_gpu_memory_mb=peak_vram, camera_views=cameras, landmark_indices=template.landmark_indices,
        )
