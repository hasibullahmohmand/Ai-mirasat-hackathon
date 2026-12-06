"""DVLT (NVIDIA Deja View Looped Transformer) lightweight multi-view geometry adapter."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from backend.reconstruction.adapters._gpu_utils import (
    ensure_open3d_shim,
    ensure_repo_on_path,
    finalize_backbone_result,
    prepare_square_views,
)
from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase
from backend.reconstruction.base import ReconstructionResult


class DVLTAdapter(ExternalModelAdapterBase):
    model_id = "dvlt"
    display_name = "DVLT (NVIDIA)"
    third_party_folder = "dvlt"
    entrypoint_module = "dvlt.model.dvlt.model"
    default_topology_id = "noselab_canonical_v1"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        if torch is None:
            raise RuntimeError("PyTorch is required for DVLT inference.")

        self.ensure_ready()
        t0 = time.perf_counter()
        ensure_repo_on_path(self.settings.third_party_dir / "dvlt", ("src",))
        ensure_open3d_shim()

        from safetensors.torch import load_file  # type: ignore
        from dvlt.model.dvlt.model import DVLTModel  # type: ignore

        cps = {cp.filename: Path(cp.resolved_path) for cp in self.validator.validate_model(self.model_id).checkpoints}
        weights_path = cps["model.safetensors"]
        cfg_path = cps["config.json"]
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["load_patch_embed_weights"] = False
        img_size = int(cfg.get("img_size", 504))

        def _load(device: Any, dtype: Any) -> Any:
            model = DVLTModel(**cfg)
            sd = load_file(str(weights_path), device="cpu")
            model.load_state_dict(sd, strict=False)
            del sd
            model.to(device=device)
            model.eval()
            return model

        imgs_np, _ = prepare_square_views(views, img_size)
        imgs_t = torch.from_numpy(imgs_np).permute(0, 3, 1, 2).unsqueeze(0)  # (1, S, 3, H, W)

        def _infer(model: Any):
            device = self.gpu_manager.device
            imgs_dev = imgs_t.to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                with torch.autocast(
                    device_type=device.type,
                    dtype=self.gpu_manager.dtype,
                    enabled=self.gpu_manager.cuda_available,
                ):
                    preds = model.forward_inference(imgs_dev)
                wpts = preds["world_points"][0].float().cpu().numpy()  # (S, H, W, 3)
                conf = preds["world_points_conf"][0].float().cpu().numpy()  # (S, H, W)
            return wpts, conf

        wpts, conf = self.gpu_manager.run_model(self.model_id, _load, _infer)

        peak_vram = float(self.gpu_manager.last_peak_vram_mb)
        dt = time.perf_counter() - t0
        return finalize_backbone_result(
            point_maps=wpts.astype(np.float32),
            confidence_maps=conf.astype(np.float32),
            views=views,
            display_name=self.display_name,
            workflow_name=workflow_name,
            inference_time=dt,
            peak_gpu_memory_mb=peak_vram,
            topology_id=self.default_topology_id,
            conf_percentile=float((options or {}).get("pointmap_conf_percentile", 20.0)),
        )
