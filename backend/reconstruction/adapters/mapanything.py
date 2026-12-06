"""MapAnything (Meta) metric-scale multi-view 3D geometry backbone adapter."""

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


class MapAnythingAdapter(ExternalModelAdapterBase):
    model_id = "mapanything"
    display_name = "MapAnything (Meta)"
    third_party_folder = "mapanything"
    entrypoint_module = "mapanything.models.mapanything.model"
    is_metric_scale = True
    default_topology_id = "noselab_canonical_v1"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        if torch is None:
            raise RuntimeError("PyTorch is required for MapAnything inference.")

        self.ensure_ready()
        t0 = time.perf_counter()
        repo_dir = self.settings.third_party_dir / "mapanything"
        ensure_repo_on_path(repo_dir)

        import hydra  # type: ignore
        from omegaconf import OmegaConf  # type: ignore
        from safetensors.torch import load_file  # type: ignore
        from mapanything.models.mapanything.model import MapAnything  # type: ignore
        from mapanything.utils.inference import (  # type: ignore
            postprocess_model_outputs_for_inference,
            preprocess_input_views_for_inference,
        )

        class MixedPrecisionMapAnything(MapAnything):
            # Upstream disables autocast for geometry encoders and prediction
            # heads. Their inputs must match their float32 weights explicitly.
            def _encode_and_fuse_optional_geometric_inputs(self, views, features):
                return super()._encode_and_fuse_optional_geometric_inputs(
                    views, [feature.float() for feature in features],
                )

            def downstream_head(self, dense_head_inputs, scale_head_inputs, **kwargs):
                dense = (
                    [feature.float() for feature in dense_head_inputs]
                    if isinstance(dense_head_inputs, list) else dense_head_inputs.float()
                )
                return super().downstream_head(
                    dense_head_inputs=dense,
                    scale_head_inputs=scale_head_inputs.float(),
                    **kwargs,
                )

        sel_views = [views[i] for i in select_view_indices(views, 6)]

        ckpt_path = Path(self.validator.validate_model(self.model_id).checkpoints[0].resolved_path)

        hydra.core.global_hydra.GlobalHydra.instance().clear()
        with hydra.initialize_config_dir(version_base=None, config_dir=str(repo_dir / "configs")):
            cfg = hydra.compose(config_name="train", overrides=["model=mapanything"])
        if not OmegaConf.has_resolver("special_float"):
            OmegaConf.register_new_resolver("special_float", lambda val: float(val))
        model_cfg = OmegaConf.to_container(cfg.model.model_config, resolve=True)
        model_cfg["pretrained_checkpoint_path"] = None
        if isinstance(model_cfg.get("encoder_config"), dict):
            model_cfg["encoder_config"]["torch_hub_pretrained"] = False

        def _load(device: Any, dtype: Any) -> Any:
            model = MixedPrecisionMapAnything(**model_cfg)
            sd = load_file(str(ckpt_path), device="cpu")
            model.load_state_dict(sd, strict=False)
            del sd
            # Cast heavy ViT-Giant backbone to bf16 on CPU BEFORE moving to GPU so it fits in 8 GB VRAM
            if self.gpu_manager.cuda_available:
                model.encoder.to(dtype=dtype)
                model.info_sharing.to(dtype=dtype)
            model.to(device=device)
            model.eval()
            return model

        imgs_np, _ = prepare_square_views(sel_views, 518)
        # Standard DINOv2 normalization for MapAnything
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)
        imgs_norm = (imgs_np - mean) / std

        def _infer(model: Any):
            device = self.gpu_manager.device
            norm_type = getattr(model.encoder, "data_norm_type", "dinov2")
            raw_views_in = []
            for idx in range(len(imgs_norm)):
                t_chw = torch.from_numpy(imgs_norm[idx]).permute(2, 0, 1).unsqueeze(0).to(device)
                raw_views_in.append(
                    {
                        "img": t_chw,
                        "data_norm_type": [norm_type],
                    }
                )
            proc_views = preprocess_input_views_for_inference(raw_views_in)
            with torch.inference_mode():
                with torch.autocast(
                    device_type=device.type,
                    dtype=self.gpu_manager.dtype,
                    enabled=self.gpu_manager.cuda_available,
                ):
                    raw_outs = model.forward(
                        proc_views,
                        memory_efficient_inference=True,
                        minibatch_size=1,
                    )
                post = postprocess_model_outputs_for_inference(
                    raw_outs,
                    proc_views,
                    apply_mask=False,
                    apply_confidence_mask=False,
                    mask_edges=False,
                )
                pts3d_list = [p["pts3d"][0].float().cpu().numpy() for p in post]
                conf_list = [p["conf"][0].float().cpu().numpy() for p in post]
            return pts3d_list, conf_list

        pts3d_list, conf_list = self.gpu_manager.run_model(self.model_id, _load, _infer)

        point_maps = np.stack(pts3d_list, axis=0).astype(np.float32)  # (S, H, W, 3) meters
        conf_maps = np.stack(conf_list, axis=0).astype(np.float32)
        peak_vram = float(self.gpu_manager.last_peak_vram_mb)
        dt = time.perf_counter() - t0
        return finalize_backbone_result(
            point_maps=point_maps,
            confidence_maps=conf_maps,
            views=sel_views,
            display_name=self.display_name,
            workflow_name=workflow_name,
            inference_time=dt,
            peak_gpu_memory_mb=peak_vram,
            topology_id=self.default_topology_id,
            conf_percentile=float((options or {}).get("pointmap_conf_percentile", 20.0)),
        )
