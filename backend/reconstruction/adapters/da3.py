"""Depth Anything 3 (ByteDance) multi-view metric depth & geometry adapter."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from backend.reconstruction.adapters._gpu_utils import (
    ensure_module_shim,
    ensure_repo_on_path,
    finalize_backbone_result,
)
from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase
from backend.reconstruction.base import ReconstructionResult


def _unproject_da3_depth(
    depth: np.ndarray,
    intrinsics: np.ndarray | None,
    extrinsics: np.ndarray | None,
) -> np.ndarray:
    """Unproject (S, H, W) depth maps via w2c extrinsics and intrinsics to (S, H, W, 3)."""
    S, H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    ones = np.ones_like(u)
    pix_h = np.stack([u, v, ones], axis=-1).reshape(-1, 3)  # (H*W, 3)

    point_maps = np.zeros((S, H, W, 3), dtype=np.float32)
    for i in range(S):
        z = depth[i].reshape(-1, 1).astype(np.float32)
        if intrinsics is not None and i < len(intrinsics):
            K = np.asarray(intrinsics[i], dtype=np.float32)
        else:
            f = float(max(H, W))
            K = np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        K_inv = np.linalg.inv(K)
        p_cam = (pix_h @ K_inv.T) * z

        if extrinsics is not None and i < len(extrinsics):
            ext = np.asarray(extrinsics[i], dtype=np.float32)
            R = ext[:3, :3]
            t = ext[:3, 3]
            # extrinsics is world-to-camera (p_cam = R @ p_world + t)
            p_world = (p_cam - t[None, :]) @ R
        else:
            p_world = p_cam
        point_maps[i] = p_world.reshape(H, W, 3)
    return point_maps


class DA3Adapter(ExternalModelAdapterBase):
    model_id = "da3"
    display_name = "Depth Anything 3 (ByteDance)"
    third_party_folder = "depth_anything_3"
    entrypoint_module = "depth_anything_3.api"
    is_metric_scale = True
    default_topology_id = "noselab_canonical_v1"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        if torch is None:
            raise RuntimeError("PyTorch is required for Depth Anything 3 inference.")

        self.ensure_ready()
        t0 = time.perf_counter()
        ensure_repo_on_path(self.settings.third_party_dir / "depth_anything_3", ("src",))
        ensure_module_shim("pycolmap", "evo.core.trajectory")
        if not hasattr(sys.modules["evo.core.trajectory"], "PosePath3D"):
            sys.modules["evo.core.trajectory"].PosePath3D = object

        from safetensors.torch import load_file  # type: ignore
        from depth_anything_3.api import DepthAnything3  # type: ignore

        ckpt_path = Path(self.validator.validate_model(self.model_id).checkpoints[0].resolved_path)

        def _load(device: Any, dtype: Any) -> Any:
            model = DepthAnything3(model_name="da3-base")
            sd = load_file(str(ckpt_path), device="cpu")
            model.load_state_dict(sd, strict=False)
            del sd
            model.to(device=device)
            model.eval()
            model.device = device
            return model

        pil_images = [Image.fromarray(np.asarray(v["rgb"], dtype=np.uint8)) for v in views]

        def _infer(model: Any):
            pred = model.inference(
                image=pil_images,
                process_res=504,
                export_dir=None,
            )
            depth = np.asarray(pred.depth, dtype=np.float32)
            conf = np.asarray(pred.conf, dtype=np.float32) if pred.conf is not None else None
            intr = np.asarray(pred.intrinsics, dtype=np.float32) if pred.intrinsics is not None else None
            extr = np.asarray(pred.extrinsics, dtype=np.float32) if pred.extrinsics is not None else None
            return depth, conf, intr, extr

        depth, conf, intr, extr = self.gpu_manager.run_model(self.model_id, _load, _infer)

        point_maps = _unproject_da3_depth(depth, intr, extr)
        peak_vram = float(self.gpu_manager.last_peak_vram_mb)
        dt = time.perf_counter() - t0
        return finalize_backbone_result(
            point_maps=point_maps,
            confidence_maps=conf,
            views=views,
            display_name=self.display_name,
            workflow_name=workflow_name,
            inference_time=dt,
            peak_gpu_memory_mb=peak_vram,
            topology_id=self.default_topology_id,
            conf_percentile=float((options or {}).get("pointmap_conf_percentile", 20.0)),
        )
