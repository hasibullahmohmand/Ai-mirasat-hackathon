"""VGGT-Omega (Meta) high-efficiency feed-forward 3D backbone adapter."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from backend.reconstruction.adapters._gpu_utils import (
    ensure_repo_on_path,
    finalize_backbone_result,
    prepare_square_views,
)
from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase
from backend.reconstruction.base import ReconstructionResult
from backend.reconstruction.view_selection import select_view_indices


def _unproject_omega_depth(
    depth_map: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
) -> np.ndarray:
    """Unproject (S, H, W, 1) VGGT-Omega depth via w2c extrinsic (S, 3, 4) and intrinsic (S, 3, 3)."""
    depth = depth_map[..., 0] if depth_map.ndim == 4 else depth_map
    num_frames, height, width = depth.shape
    y, x = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    x = np.broadcast_to(x[None], (num_frames, height, width))
    y = np.broadcast_to(y[None], (num_frames, height, width))

    fx = intrinsic[:, 0, 0][:, None, None]
    fy = intrinsic[:, 1, 1][:, None, None]
    cx = intrinsic[:, 0, 2][:, None, None]
    cy = intrinsic[:, 1, 2][:, None, None]

    camera_points = np.stack(
        [
            (x - cx) / np.maximum(fx, 1e-6) * depth,
            (y - cy) / np.maximum(fy, 1e-6) * depth,
            depth,
        ],
        axis=-1,
    )
    rotation = extrinsic[:, :3, :3]
    translation = extrinsic[:, :3, 3]
    return np.einsum(
        "sij,shwj->shwi",
        np.transpose(rotation, (0, 2, 1)),
        camera_points - translation[:, None, None, :],
    ).astype(np.float32)


class VGGTOmegaAdapter(ExternalModelAdapterBase):
    model_id = "vggt_omega"
    display_name = "VGGT-Omega (Meta)"
    third_party_folder = "vggt_omega"
    entrypoint_module = "vggt_omega.models.vggt_omega"
    default_topology_id = "noselab_canonical_v1"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        if torch is None:
            raise RuntimeError("PyTorch is required for VGGT-Omega inference.")

        self.ensure_ready()
        t0 = time.perf_counter()
        ensure_repo_on_path(self.settings.third_party_dir / "vggt_omega")

        from vggt_omega.models.vggt_omega import VGGTOmega  # type: ignore
        from vggt_omega.utils.pose_enc import encoding_to_camera  # type: ignore

        sel_views = [views[i] for i in select_view_indices(views, 8)]
        ckpt_path = Path(self.validator.validate_model(self.model_id).checkpoints[0].resolved_path)

        def _load(device: Any, dtype: Any) -> Any:
            model = VGGTOmega(
                patch_size=16,
                embed_dim=1024,
                enable_camera=True,
                enable_depth=True,
                enable_alignment=False,
                use_checkpoint=False,
                autocast=False,
            )
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
            model.load_state_dict(sd, strict=False)
            del ckpt, sd
            if self.gpu_manager.cuda_available:
                model.aggregator.to(dtype=dtype)
            model.to(device=device)
            model.eval()
            return model

        imgs_np, _ = prepare_square_views(sel_views, 512)
        images_t = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0)  # (1, S, 3, 512, 512)

        def _infer(model: Any) -> tuple[np.ndarray, np.ndarray]:
            device = self.gpu_manager.device
            agg_dtype = self.gpu_manager.dtype if self.gpu_manager.cuda_available else torch.float32
            images_dev = images_t.to(device=device, dtype=agg_dtype)
            with torch.autocast(
                device_type=device.type,
                dtype=self.gpu_manager.dtype,
                enabled=self.gpu_manager.cuda_available,
            ):
                tokens_list, ps_idx = model.aggregator(images_dev)
            tokens_fp32 = [t.float() if t is not None else None for t in tokens_list]
            del tokens_list
            with torch.autocast(device_type=device.type, enabled=False):
                pose_enc = model.camera_head(tokens_fp32, patch_token_start=ps_idx)
                extrinsic, intrinsic = encoding_to_camera(pose_enc.float(), images_dev.shape[-2:])
                depth_map, depth_conf = model.dense_head(
                    tokens_fp32, images=images_dev.float(), patch_token_start=ps_idx
                )
            pmaps = _unproject_omega_depth(
                depth_map.squeeze(0).float().cpu().numpy(),
                extrinsic.squeeze(0).float().cpu().numpy(),
                intrinsic.squeeze(0).float().cpu().numpy(),
            )
            conf_np = depth_conf.squeeze(0).float().cpu().numpy()
            return pmaps, conf_np

        point_maps, conf_np = self.gpu_manager.run_model(self.model_id, _load, _infer)
        peak_vram = float(self.gpu_manager.last_peak_vram_mb)
        dt = time.perf_counter() - t0
        return finalize_backbone_result(
            point_maps=point_maps,
            confidence_maps=conf_np.astype(np.float32),
            views=sel_views,
            display_name=self.display_name,
            workflow_name=workflow_name,
            inference_time=dt,
            peak_gpu_memory_mb=peak_vram,
            topology_id=self.default_topology_id,
            conf_percentile=float((options or {}).get("pointmap_conf_percentile", 20.0)),
        )
