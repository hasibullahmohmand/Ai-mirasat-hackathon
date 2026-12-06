"""MV-HRN (Alibaba DAMO Academy) multi-view joint HRN head reconstruction adapter."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from backend.geometry.canonical_head import load_canonical_head
from backend.geometry.registration import register_multiview_to_head
from backend.reconstruction.adapters._gpu_utils import (
    finalize_mesh_result,
    umeyama_similarity,
)
from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase
from backend.reconstruction.adapters.gnm import _IBUG68_TO_RHINO, _rodrigues_matrix
from backend.reconstruction.adapters.hrn_head import extract_hrn_view_coeffs
from backend.reconstruction.base import ReconstructionResult


class MVHRNAdapter(ExternalModelAdapterBase):
    model_id = "mv_hrn"
    display_name = "MV-HRN (Alibaba)"
    third_party_folder = "hrn"
    entrypoint_module = "hrn_networks"
    default_topology_id = "flame_full_uv"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        if torch is None:
            raise RuntimeError("PyTorch is required for MV-HRN multi-view head reconstruction.")

        self.ensure_ready()
        t0 = time.perf_counter()

        id_coeffs, exp_coeffs, weights, bfm, peak_vram = extract_hrn_view_coeffs(
            views=views,
            hrn_dir=self.settings.third_party_dir / "hrn",
            hrn_models_root=self.settings.model_root / "hrn_head",
            gpu_manager=self.gpu_manager,
            model_id=self.model_id,
        )

        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr /= np.sum(w_arr)
        id_init_np = np.sum(np.stack(id_coeffs, axis=0) * w_arr[:, None], axis=0).astype(np.float32)
        exp_init_np = np.stack(exp_coeffs, axis=0).astype(np.float32)

        mean_shape_np = np.asarray(bfm["meanshape"], dtype=np.float32).reshape(-1)
        id_base_np = np.asarray(bfm["idBase"], dtype=np.float32)
        exp_base_np = np.asarray(bfm["exBase"], dtype=np.float32)
        keypoints = np.squeeze(bfm["keypoints"]).astype(np.int64) - 1

        template = load_canonical_head(prefer_flame=True)
        if template.topology_id != "flame_full_uv":
            raise RuntimeError("MV-HRN head completion requires third_party/pixel3dmm/assets/head_template.obj.")
        verts_reg, lms_3d, cameras, _ = register_multiview_to_head(template, views)

        bfm_init_verts = (mean_shape_np + id_base_np @ id_init_np).reshape(-1, 3)
        pairs: list[tuple[int, str]] = []
        for ib_idx, rname in _IBUG68_TO_RHINO.items():
            if ib_idx < len(keypoints) and rname in lms_3d:
                v_i = int(keypoints[ib_idx])
                if 0 <= v_i < len(bfm_init_verts):
                    pairs.append((v_i, rname))

        def _load_mv_basis(device: Any, dtype: Any) -> dict[str, Any]:
            return {
                "mean_shape": torch.from_numpy(mean_shape_np).to(device=device, dtype=torch.float32),
                "id_base": torch.from_numpy(id_base_np).to(device=device, dtype=torch.float32),
                "exp_base": torch.from_numpy(exp_base_np).to(device=device, dtype=torch.float32),
            }

        def _fit_multiview(basis: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
            device = self.gpu_manager.device
            mean_v = basis["mean_shape"]
            id_b = basis["id_base"]
            exp_b = basis["exp_base"]

            if len(pairs) < 4:
                return bfm_init_verts, None, None

            kp_idx = torch.tensor([p[0] for p in pairs], device=device, dtype=torch.long)
            src_lm0 = bfm_init_verts[[p[0] for p in pairs]]
            dst_lm_np = np.asarray([lms_3d[p[1]] for p in pairs], dtype=np.float32)
            s0, R0, t0_np = umeyama_similarity(src_lm0, dst_lm_np)

            R0_t = torch.from_numpy(R0.astype(np.float32)).to(device)
            t0_t = torch.from_numpy(t0_np.astype(np.float32)).to(device)
            dst_lm_t = torch.from_numpy(dst_lm_np).to(device)

            mean_kp = mean_v.view(-1, 3)[kp_idx]
            id_kp = id_b.view(-1, 3, id_b.shape[1])[kp_idx]  # (L, 3, 80)
            exp_kp = exp_b.view(-1, 3, exp_b.shape[1])[kp_idx]  # (L, 3, 64)

            id_init_t = torch.from_numpy(id_init_np).to(device)
            delta_id = torch.zeros_like(id_init_t, requires_grad=True)
            exp_init_t = torch.from_numpy(exp_init_np).to(device)
            delta_exp = torch.zeros_like(exp_init_t, requires_grad=True)
            log_s = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)
            delta_r = torch.zeros((3,), device=device, dtype=torch.float32, requires_grad=True)
            delta_t = torch.zeros((3,), device=device, dtype=torch.float32, requires_grad=True)

            # Build multi-view 2D reprojection targets aligned to MV-HRN views
            cam_tensors = []
            view_by_id = {v.get("view_id"): idx for idx, v in enumerate(views)}
            for cam in cameras:
                v_idx = view_by_id.get(cam.view_id)
                if v_idx is None or v_idx >= len(exp_init_np):
                    continue
                pts_2d = []
                pts_w = []
                for _, rname in pairs:
                    if rname in cam.landmarks.key_points_px:
                        pts_2d.append(cam.landmarks.key_points_px[rname][:2])
                        sw = 1.0
                        if "right" in rname and cam.yaw < -52.0:
                            sw = 0.25
                        elif "left" in rname and cam.yaw > 52.0:
                            sw = 0.25
                        pts_w.append(sw)
                    else:
                        pts_2d.append([0.0, 0.0])
                        pts_w.append(0.0)
                cam_tensors.append(
                    {
                        "v_idx": v_idx,
                        "K": torch.from_numpy(cam.K.astype(np.float32)).to(device),
                        "R": torch.from_numpy(cam.R.astype(np.float32)).to(device),
                        "t": torch.from_numpy(cam.t.astype(np.float32)).to(device),
                        "xy": torch.from_numpy(np.asarray(pts_2d, dtype=np.float32)).to(device),
                        "w": torch.from_numpy(np.asarray(pts_w, dtype=np.float32)).to(device),
                        "scale_px": float(max(cam.width, cam.height, 1)),
                    }
                )

            optim = torch.optim.Adam([delta_id, delta_exp, log_s, delta_r, delta_t], lr=0.03)
            for _ in range(60):
                optim.zero_grad(set_to_none=True)
                id_cur = id_init_t + delta_id
                R_delta = _rodrigues_matrix(delta_r)
                s_cur = s0 * torch.exp(log_s.clamp(-0.35, 0.35))

                kp_neutral = mean_kp + torch.einsum("lck,k->lc", id_kp, id_cur)
                kp_world = s_cur * ((kp_neutral @ R0_t.T) @ R_delta.T) + t0_t + delta_t

                loss = (
                    F.smooth_l1_loss(kp_world, dst_lm_t, beta=2.0)
                    + 0.025 * torch.mean(delta_id * delta_id)
                    + 0.04 * torch.mean(delta_exp * delta_exp)
                    + 0.02 * torch.sum(delta_r * delta_r)
                )

                if cam_tensors:
                    reproj_sum = torch.tensor(0.0, device=device)
                    for ct in cam_tensors:
                        exp_v = 0.25 * (exp_init_t[ct["v_idx"]] + delta_exp[ct["v_idx"]])
                        kp_j = kp_neutral + torch.einsum("lck,k->lc", exp_kp, exp_v)
                        kp_w_j = s_cur * ((kp_j @ R0_t.T) @ R_delta.T) + t0_t + delta_t
                        cam_pts = (kp_w_j @ ct["R"].T) + ct["t"].unsqueeze(0)
                        z = cam_pts[:, 2:3].clamp(min=40.0)
                        proj = (cam_pts / z) @ ct["K"].T
                        diff_px = (proj[:, :2] - ct["xy"]) / (ct["scale_px"] * 0.02)
                        w_sum = ct["w"].sum().clamp(min=1e-4)
                        reproj_sum = reproj_sum + torch.sum(ct["w"] * torch.sum(diff_px * diff_px, dim=1)) / w_sum
                    loss = loss + 0.65 * (reproj_sum / float(len(cam_tensors)))

                loss.backward()
                optim.step()

            with torch.no_grad():
                id_opt = id_init_t + delta_id
                R_delta = _rodrigues_matrix(delta_r)
                s_cur = s0 * torch.exp(log_s.clamp(-0.35, 0.35))
                verts_local = (mean_v + id_b @ id_opt).view(-1, 3)
                verts_world = s_cur * ((verts_local @ R0_t.T) @ R_delta.T) + t0_t + delta_t
                src_fit_lms = verts_world[kp_idx].detach().cpu().numpy().astype(np.float32)
                return (
                    verts_world.detach().cpu().numpy().astype(np.float32),
                    src_fit_lms,
                    dst_lm_np,
                )

        fitted_verts, src_lm_arr, dst_lm_arr = self.gpu_manager.run_model(
            f"{self.model_id}_fit", _load_mv_basis, _fit_multiview, inference_mode=False
        )
        peak_vram = max(peak_vram, float(self.gpu_manager.last_peak_vram_mb))

        dt = time.perf_counter() - t0
        return finalize_mesh_result(
            src_verts=fitted_verts,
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
            already_aligned=True,
        )
