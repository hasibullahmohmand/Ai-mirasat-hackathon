"""TOPOS (Alibaba) flow-matching DiT + hierarchical VAE 3D head reconstruction adapter."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from backend.geometry.canonical_head import load_canonical_head
from backend.geometry.registration import register_multiview_to_head
from backend.reconstruction.adapters._gpu_utils import ensure_repo_on_path, finalize_mesh_result
from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase
from backend.reconstruction.base import ReconstructionResult
from backend.reconstruction.view_selection import select_view_indices


def _strip_orig_mod(state: dict[str, Any]) -> dict[str, Any]:
    prefix = "_orig_mod."
    if state and next(iter(state.keys()), "").startswith(prefix):
        return {k[len(prefix) :]: v for k, v in state.items()}
    return state


class TOPOSAdapter(ExternalModelAdapterBase):
    model_id = "topos"
    display_name = "TOPOS (Alibaba)"
    third_party_folder = "topos"
    entrypoint_module = "encoders.models.vae"
    default_topology_id = "flame_full_uv"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        if torch is None:
            raise RuntimeError("PyTorch is required for TOPOS head reconstruction.")

        self.ensure_ready()
        t0 = time.perf_counter()

        repo_dir = self.settings.third_party_dir / "topos"
        ensure_repo_on_path(repo_dir)
        os.environ.setdefault("ATTN_BACKEND", "sdpa")

        try:
            import torch_geometric  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("TOPOS requires torch_geometric installed in the backend container.") from exc

        from encoders.hgraph import Data, HGraph  # type: ignore
        from encoders.models.vae import TOPOSVAE  # type: ignore
        from flow_matching.models.flow import TOPOSDiT  # type: ignore
        from flow_matching.samplers import FlowEulerCfgSampler  # type: ignore

        ckpt_map = {
            cp.filename: Path(cp.resolved_path)
            for cp in self.validator.validate_model(self.model_id).checkpoints
        }
        dino_ckpt = ckpt_map["dinov2_vitl14_reg4_pretrain.pth"]
        vae_ckpt = ckpt_map["TOPOS-VAE.model.pth"]
        dit_ckpt = ckpt_map["TOPOS-DiT.model.pth"]
        dino_repo = repo_dir / "facebookresearch_dinov2"
        if not dino_repo.is_dir():
            raise RuntimeError(f"Missing DINOv2 repository at {dino_repo} for TOPOS conditioning.")

        cfg = yaml.safe_load((repo_dir / "configs" / "dit.yaml").read_text(encoding="utf-8"))
        mcfg = cfg["MODEL"]
        dcfg = cfg["DATA"]["test"]

        # Select primary frontal/sharpest view for single-image DiT conditioning
        best_idx = select_view_indices(views, 1)[0]
        pil = Image.fromarray(np.asarray(views[best_idx]["rgb"], dtype=np.uint8)).convert("RGB")
        pil = pil.resize((518, 518), Image.LANCZOS)
        img_np = np.asarray(pil, dtype=np.float32) / 255.0

        def _load_topos(device: Any, dtype: Any) -> dict[str, Any]:
            vae = TOPOSVAE(
                out_channels=int(mcfg["vae_out_channel"]),
                code_channels=int(mcfg["code_channel"]),
                decoder_blocks=list(mcfg["decoder_blocks"]),
                decoder_channel=list(mcfg["decoder_channel"]),
                num_latents=int(mcfg["num_latents"]),
                width=int(mcfg["width"]),
                num_encoder_layers=int(mcfg["num_encoder_layers"]),
                point_feats=int(mcfg["point_feats"]),
                num_freqs=int(mcfg["num_freqs"]),
                include_pi=bool(mcfg["include_pi"]),
            )
            vae_sd = torch.load(str(vae_ckpt), map_location="cpu", weights_only=False)
            vae.load_state_dict(_strip_orig_mod(vae_sd))
            del vae_sd
            vae.requires_grad_(False).to(device).eval()

            dinov2 = torch.hub.load(
                repo_or_dir=str(dino_repo),
                model=str(mcfg.get("image_cond_model_name", "dinov2_vitl14_reg")),
                pretrained=False,
                source="local",
            )
            dinov2_sd = torch.load(str(dino_ckpt), map_location="cpu", weights_only=False)
            dinov2.load_state_dict(dinov2_sd)
            del dinov2_sd
            dinov2.requires_grad_(False).to(device).eval()

            dit = TOPOSDiT(
                in_channels=int(mcfg["df_in_channels"]),
                model_channels=int(mcfg["model_channels"]),
                num_latents=int(mcfg["num_latents"]),
                cond_channels=int(mcfg["cond_channels"]),
                out_channels=int(mcfg["df_out_channels"]),
                num_blocks=int(mcfg["num_blocks"]),
                num_heads=int(mcfg["num_heads"]),
                num_head_channels=int(mcfg["num_head_channels"]),
                mlp_ratio=float(mcfg["mlp_ratio"]),
                pe_mode=str(mcfg["pe_mode"]),
                use_fp16=bool(mcfg.get("use_fp16", False)),
                use_checkpoint=False,
                qk_rms_norm=bool(mcfg.get("qk_rms_norm", True)),
                qk_rms_norm_cross=bool(mcfg.get("qk_rms_norm_cross", False)),
            )
            dit_raw = torch.load(str(dit_ckpt), map_location="cpu", weights_only=False)
            dit_sd = dit_raw["model_dict"] if isinstance(dit_raw, dict) and "model_dict" in dit_raw else dit_raw
            dit.load_state_dict(_strip_orig_mod(dit_sd))
            del dit_raw, dit_sd
            dit.requires_grad_(False).to(device).eval()

            edge_file = str((repo_dir / str(dcfg["edge_file"]).lstrip("./")).resolve())
            cluster_file = str((repo_dir / str(dcfg["cluster_file"]).lstrip("./")).resolve())
            tmpl_file = str((repo_dir / str(dcfg["template_vertices_path"]).lstrip("./")).resolve())
            depth = int(dcfg["depth"])
            edges = torch.from_numpy(np.load(edge_file)).t().contiguous().long()
            tmpl = np.load(tmpl_file)
            tmpl_verts = torch.from_numpy(tmpl["vertices"].astype(np.float32))
            tmpl_norms = torch.from_numpy(tmpl["normals"].astype(np.float32))
            single_hg = HGraph(depth=depth, batch_size=1, cluster_file=cluster_file)
            single_hg.build_single_hgraph(Data(x=torch.cat([tmpl_verts, tmpl_norms], dim=1), edge_index=edges))
            hgraph = HGraph(depth=depth, batch_size=1)
            hgraph.merge_hgraph([single_hg])
            hgraph = hgraph.to(device)
            return {"vae": vae, "dinov2": dinov2, "dit": dit, "hgraph": hgraph}

        def _infer(bundle: dict[str, Any]) -> np.ndarray:
            device = self.gpu_manager.device
            mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)
            img_t = torch.from_numpy(img_np).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            img_norm = (img_t - mean) / std

            with torch.inference_mode():
                feats = bundle["dinov2"](img_norm, is_training=True)["x_prenorm"]
                cond = F.layer_norm(feats, feats.shape[-1:])
                neg_cond = torch.zeros_like(cond)

                sampler = FlowEulerCfgSampler(1e-5)
                noise = torch.randn(1, int(mcfg["num_latents"]), int(mcfg["code_channel"]), device=device)
                res = sampler.sample(
                    bundle["dit"],
                    noise=noise,
                    cond=cond,
                    neg_cond=neg_cond,
                    steps=int(mcfg.get("sample_steps", 50)),
                    cfg_strength=float(mcfg.get("cfg_strength", 3.0)),
                )
                latent = res.samples.squeeze(0)
                pred_mesh = bundle["vae"].decode_code(latent, bundle["hgraph"], bundle["hgraph"].depth)
                return pred_mesh.detach()[:, :3].float().cpu().numpy().astype(np.float32)

        topos_verts = self.gpu_manager.run_model(self.model_id, _load_topos, _infer)
        peak_vram = float(self.gpu_manager.last_peak_vram_mb)

        template = load_canonical_head(prefer_flame=True)
        if template.topology_id != "flame_full_uv":
            raise RuntimeError("TOPOS head completion requires third_party/pixel3dmm/assets/head_template.obj.")
        verts_reg, lms_3d, cameras, _ = register_multiview_to_head(template, views)

        dt = time.perf_counter() - t0
        return finalize_mesh_result(
            src_verts=topos_verts,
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
            already_aligned=False,
        )
