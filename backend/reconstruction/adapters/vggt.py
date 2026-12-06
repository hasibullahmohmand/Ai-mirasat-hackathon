"""VGGT-1B (Meta) multi-view geometry backbone adapter."""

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


def run_vggt_backbone(
    views: list[dict[str, Any]],
    ckpt_path: Path,
    third_party_root: Path,
    gpu_manager: Any,
    max_views: int = 8,
) -> dict[str, Any]:
    """
    Execute VGGT-1B on CUDA (bfloat16) for up to `max_views` keyframes.
    Returns dict with point_maps (S, 518, 518, 3), confidence_maps (S, 518, 518),
    extrinsics (S, 3, 4), intrinsics (S, 3, 3), peak_vram_mb, and selected_indices.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for VGGT inference.")

    ensure_repo_on_path(third_party_root / "vggt")
    from vggt.models.vggt import VGGT  # type: ignore
    from vggt.utils.geometry import unproject_depth_map_to_point_map  # type: ignore
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # type: ignore

    sel_idx = select_view_indices(views, max_views)
    sel_views = [views[i] for i in sel_idx]

    def _load(device: Any, dtype: Any) -> Any:
        # Disable unused point/track heads (~1.2 GB saved) and cast aggregator BEFORE moving to GPU to stay < 3 GB VRAM
        model = VGGT(enable_camera=True, enable_point=False, enable_depth=True, enable_track=False)
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        model.load_state_dict(sd, strict=False)
        del sd
        if gpu_manager.cuda_available:
            model.aggregator.to(dtype=dtype)
        model.to(device=device)
        model.eval()
        return model

    imgs_np, _ = prepare_square_views(sel_views, 518)
    images_t = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0)  # (1, S, 3, 518, 518)

    def _infer(model: Any):
        device = gpu_manager.device
        agg_dtype = gpu_manager.dtype if gpu_manager.cuda_available else torch.float32
        images_dev = images_t.to(device=device, dtype=agg_dtype)
        with torch.inference_mode():
            with torch.autocast(device_type=device.type, dtype=gpu_manager.dtype, enabled=gpu_manager.cuda_available):
                tokens_list, ps_idx = model.aggregator(images_dev)
            tokens_fp32 = [t.float() if t is not None else None for t in tokens_list]
            with torch.autocast(device_type=device.type, enabled=False):
                pose_enc = model.camera_head(tokens_fp32)[-1]
                extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc.float(), images_dev.shape[-2:])
                depth_map, depth_conf = model.depth_head(
                    tokens_fp32, images=images_dev.float(), patch_start_idx=ps_idx
                )
            point_maps = unproject_depth_map_to_point_map(
                depth_map.squeeze(0).float().cpu(),
                extrinsic.squeeze(0).float().cpu(),
                intrinsic.squeeze(0).float().cpu(),
            )
            conf_np = depth_conf.squeeze(0).float().cpu().numpy()
            ext_np = extrinsic.squeeze(0).float().cpu().numpy()
            int_np = intrinsic.squeeze(0).float().cpu().numpy()
        return point_maps, conf_np, ext_np, int_np

    point_maps, conf_np, ext_np, int_np = gpu_manager.run_model("vggt", _load, _infer)

    peak_vram = float(gpu_manager.last_peak_vram_mb)
    return {
        "point_maps": point_maps.astype(np.float32),
        "confidence_maps": conf_np.astype(np.float32),
        "extrinsics": ext_np.astype(np.float32),
        "intrinsics": int_np.astype(np.float32),
        "selected_indices": sel_idx,
        "selected_views": sel_views,
        "peak_vram_mb": peak_vram,
    }


class VGGTAdapter(ExternalModelAdapterBase):
    model_id = "vggt"
    display_name = "VGGT-1B (Meta)"
    third_party_folder = "vggt"
    entrypoint_module = "vggt.models.vggt"
    default_topology_id = "noselab_canonical_v1"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        self.ensure_ready()
        t0 = time.perf_counter()
        ckpt = Path(self.validator.validate_model(self.model_id).checkpoints[0].resolved_path)
        out = run_vggt_backbone(views, ckpt, self.settings.third_party_dir, self.gpu_manager)
        dt = time.perf_counter() - t0
        return finalize_backbone_result(
            point_maps=out["point_maps"],
            confidence_maps=out["confidence_maps"],
            views=out["selected_views"],
            display_name=self.display_name,
            workflow_name=workflow_name,
            inference_time=dt,
            peak_gpu_memory_mb=out["peak_vram_mb"],
            topology_id=self.default_topology_id,
            conf_percentile=float((options or {}).get("pointmap_conf_percentile", 20.0)),
        )
