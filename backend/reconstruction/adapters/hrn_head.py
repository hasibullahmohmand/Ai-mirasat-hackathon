"""HRN (Alibaba DAMO Academy) Hierarchical Representation Network head reconstruction adapter."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.io import loadmat

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from backend.geometry.canonical_head import load_canonical_head
from backend.geometry.registration import register_multiview_to_head
from backend.reconstruction.adapters._gpu_utils import (
    finalize_mesh_result,
    load_module_from_file,
)
from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase
from backend.reconstruction.adapters.gnm import _IBUG68_TO_RHINO
from backend.reconstruction.base import ReconstructionResult


def _pos_5pt_align(xp: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve BFM 5-point perspective/orthographic scale + translation (matches hrn POS)."""
    npts = xp.shape[1]
    A = np.zeros((2 * npts, 8), dtype=np.float64)
    A[0 : 2 * npts : 2, 0:3] = x.T
    A[0 : 2 * npts : 2, 3] = 1.0
    A[1 : 2 * npts : 2, 4:7] = x.T
    A[1 : 2 * npts : 2, 7] = 1.0
    b = xp.T.reshape(2 * npts, 1)
    k, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    R1 = k[0:3, 0]
    R2 = k[4:7, 0]
    s = float((np.linalg.norm(R1) + np.linalg.norm(R2)) * 0.5)
    t = np.array([float(k[3, 0]), float(k[7, 0])], dtype=np.float64)
    return t, s


def _crop_bfm_224(
    rgb: np.ndarray,
    named_2d: dict[str, tuple[float, float]] | dict[str, Any],
    lm3d_5p: np.ndarray,
    target_size: float = 224.0,
    rescale_factor: float = 102.0,
) -> np.ndarray:
    """Align portrait to standard 224x224 BFM input crop cleanly without NumPy 2 deprecations."""
    pil = Image.fromarray(rgb)
    w0, h0 = pil.size
    if all(
        k in named_2d
        for k in (
            "eye_right_outer",
            "eye_right_inner",
            "eye_left_inner",
            "eye_left_outer",
            "nose_tip",
            "mouth_right",
            "mouth_left",
        )
    ):
        reye = 0.5 * (np.asarray(named_2d["eye_right_outer"]) + np.asarray(named_2d["eye_right_inner"]))
        leye = 0.5 * (np.asarray(named_2d["eye_left_inner"]) + np.asarray(named_2d["eye_left_outer"]))
        nose = np.asarray(named_2d["nose_tip"])
        rm = np.asarray(named_2d["mouth_right"])
        lm = np.asarray(named_2d["mouth_left"])
        lm5 = np.stack([reye, leye, nose, rm, lm], axis=0).astype(np.float64)
        lm5[:, 1] = float(h0 - 1) - lm5[:, 1]
        t, s = _pos_5pt_align(lm5.T, lm3d_5p.T)
        if np.isfinite(s) and s > 1e-6:
            s_scaled = rescale_factor / s
            w = max(int(w0 * s_scaled), int(target_size))
            h = max(int(h0 * s_scaled), int(target_size))
            left = int(w / 2.0 - target_size / 2.0 + float((t[0] - w0 / 2.0) * s_scaled))
            up = int(h / 2.0 - target_size / 2.0 + float((h0 / 2.0 - t[1]) * s_scaled))
            img_rs = pil.resize((w, h), resample=Image.BICUBIC)
            crop = img_rs.crop((left, up, left + int(target_size), up + int(target_size)))
            return np.asarray(crop, dtype=np.float32) / 255.0

    crop = pil.resize((int(target_size), int(target_size)), resample=Image.BICUBIC)
    return np.asarray(crop, dtype=np.float32) / 255.0


def extract_hrn_view_coeffs(
    views: list[dict[str, Any]],
    hrn_dir: Path,
    hrn_models_root: Path,
    gpu_manager: Any,
    model_id: str,
) -> tuple[list[np.ndarray], list[np.ndarray], list[float], dict[str, Any], float]:
    """Run HRN ResNet50 3DMM regressor across views and return per-view (id, exp, weight), BFM dict, peak VRAM."""
    ckpt_path = hrn_models_root / "pytorch_model.pt"
    bfm_path = hrn_models_root / "assets" / "3dmm" / "BFM" / "BFM_model_front.mat"
    lm3d_path = hrn_models_root / "assets" / "similarity_Lm3D_all.mat"

    # Load HRN ResNet50 3DMM regressor directly (avoids TF / nvdiffrast / sys.modules["models"])
    hrn_net_mod = load_module_from_file("hrn_networks", hrn_dir / "models" / "networks.py")
    define_net_recon = hrn_net_mod.define_net_recon

    lm3d_all = loadmat(str(lm3d_path))["lm"]
    lm_idx = np.array([31, 37, 40, 43, 46, 49, 55]) - 1
    lm3d_5p = np.stack(
        [
            lm3d_all[lm_idx[0], :],
            np.mean(lm3d_all[lm_idx[[1, 2]], :], axis=0),
            np.mean(lm3d_all[lm_idx[[3, 4]], :], axis=0),
            lm3d_all[lm_idx[5], :],
            lm3d_all[lm_idx[6], :],
        ],
        axis=0,
    )[[1, 2, 0, 3, 4], :].astype(np.float64)

    def _load_hrn(device: Any, dtype: Any) -> Any:
        net_recon = define_net_recon(net_recon="resnet50", use_last_fc=False, init_path=None)
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = ckpt.get("net_recon", ckpt)
        # Strip optional DataParallel 'module.' prefix
        clean_sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        net_recon.load_state_dict(clean_sd, strict=False)
        del ckpt, sd, clean_sd
        net_recon.to(device=device)
        net_recon.eval()
        return net_recon

    id_coeffs: list[np.ndarray] = []
    exp_coeffs: list[np.ndarray] = []
    weights: list[float] = []

    def _infer(net_recon: Any):
        device = gpu_manager.device
        with torch.inference_mode():
            for v in views:
                rgb = np.asarray(v["rgb"], dtype=np.uint8)
                lms_info = v.get("landmarks")
                named_2d = {name: point[:2] for name, point in lms_info.key_points_px.items()}
                crop_np = _crop_bfm_224(rgb, named_2d, lm3d_5p, target_size=224.0)
                img_t = (
                    torch.from_numpy(crop_np)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=device, dtype=torch.float32)
                )
                coeffs = net_recon(img_t)  # (1, 257) -> id:80, exp:64, tex:80, ...
                id_c = coeffs[0, :80].detach().float().cpu().numpy()
                exp_c = coeffs[0, 80:144].detach().float().cpu().numpy()
                yaw = abs(float(v.get("yaw", 0.0)))
                w = max(0.25, 1.0 - yaw / 90.0)
                id_coeffs.append(id_c)
                exp_coeffs.append(exp_c)
                weights.append(w)

    gpu_manager.run_model(model_id, _load_hrn, _infer)
    peak_vram = float(gpu_manager.last_peak_vram_mb)
    bfm = loadmat(str(bfm_path))
    return id_coeffs, exp_coeffs, weights, bfm, peak_vram


class HRNHeadAdapter(ExternalModelAdapterBase):
    model_id = "hrn_head"
    display_name = "HRN Head Reconstruction (Alibaba)"
    third_party_folder = "hrn"
    entrypoint_module = "hrn_networks"
    default_topology_id = "hrn_head"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        if torch is None:
            raise RuntimeError("PyTorch is required for HRN head reconstruction.")

        self.ensure_ready()
        t0 = time.perf_counter()

        id_coeffs, _, weights, bfm, peak_vram = extract_hrn_view_coeffs(
            views=views,
            hrn_dir=self.settings.third_party_dir / "hrn",
            hrn_models_root=self.settings.model_root / "hrn_head",
            gpu_manager=self.gpu_manager,
            model_id=self.model_id,
        )

        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr /= np.sum(w_arr)
        id_fused = np.sum(np.stack(id_coeffs, axis=0) * w_arr[:, None], axis=0).astype(np.float32)

        # Reconstruct neutral-expression BFM 3D face mesh from fused identity coefficients
        mean_shape = np.asarray(bfm["meanshape"], dtype=np.float32).reshape(-1)
        id_base = np.asarray(bfm["idBase"], dtype=np.float32)
        keypoints = np.squeeze(bfm["keypoints"]).astype(np.int64) - 1

        bfm_verts = (mean_shape + id_base @ id_fused).reshape(-1, 3)

        # BFM predicts the observed face. Complete it on the anatomical FLAME
        # head so the jaw, ears, skull and neck retain their own topology.
        template = load_canonical_head(prefer_flame=True)
        if template.topology_id != "flame_full_uv":
            raise RuntimeError("HRN head completion requires third_party/pixel3dmm/assets/head_template.obj.")
        verts_reg, lms_3d, cameras, _ = register_multiview_to_head(template, views)

        src_lms: list[np.ndarray] = []
        dst_lms: list[np.ndarray] = []
        for ib_idx, rname in _IBUG68_TO_RHINO.items():
            if ib_idx < len(keypoints) and rname in lms_3d:
                v_i = int(keypoints[ib_idx])
                if 0 <= v_i < len(bfm_verts):
                    src_lms.append(bfm_verts[v_i])
                    dst_lms.append(np.asarray(lms_3d[rname], dtype=np.float32))

        src_lm_arr = np.asarray(src_lms, dtype=np.float32) if len(src_lms) >= 4 else None
        dst_lm_arr = np.asarray(dst_lms, dtype=np.float32) if len(dst_lms) >= 4 else None

        dt = time.perf_counter() - t0
        return finalize_mesh_result(
            src_verts=bfm_verts,
            src_lm_pts=src_lm_arr,
            dst_lm_pts=dst_lm_arr,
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
