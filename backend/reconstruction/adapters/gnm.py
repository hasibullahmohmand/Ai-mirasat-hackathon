"""Google GNM (Generative Anthropometric Model) parametric full-head fitting adapter."""

from __future__ import annotations

import time
from pathlib import Path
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
    align_mesh_to_head_mm,
    finalize_mesh_result,
    umeyama_similarity,
)
from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase
from backend.reconstruction.base import ReconstructionResult

# Standard iBUG 68-landmark index -> NoseLab canonical anatomical landmark key
_IBUG68_TO_RHINO: dict[int, str] = {
    8: "chin",
    27: "nasion",
    28: "dorsum_upper",
    29: "supratip",
    30: "nose_tip",
    31: "alar_right",
    33: "subnasale",
    35: "alar_left",
    36: "eye_right_outer",
    39: "eye_right_inner",
    42: "eye_left_inner",
    45: "eye_left_outer",
    48: "mouth_right",
    51: "upper_lip",
    54: "mouth_left",
    57: "lower_lip",
}


def _load_gnm_sparse_landmarks(txt_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse third_party/gnm head_sparse_68.txt -> (68, 3) vertex indices & barycentric weights."""
    rows_idx: list[list[int]] = []
    rows_w: list[list[float]] = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 6:
            rows_idx.append([int(parts[0]), int(parts[2]), int(parts[4])])
            rows_w.append([float(parts[1]), float(parts[3]), float(parts[5])])
    return np.asarray(rows_idx, dtype=np.int64), np.asarray(rows_w, dtype=np.float32)


def _rodrigues_matrix(rvec: Any) -> Any:
    """Differentiable SO(3) rotation matrix from 3D axis-angle vector in PyTorch."""
    theta = torch.linalg.norm(rvec) + 1e-8
    k = rvec / theta
    zero = torch.zeros_like(k[0])
    K = torch.stack(
        [
            zero, -k[2], k[1],
            k[2], zero, -k[0],
            -k[1], k[0], zero,
        ]
    ).view(3, 3)
    eye = torch.eye(3, device=rvec.device, dtype=rvec.dtype)
    return eye + torch.sin(theta) * K + (1.0 - torch.cos(theta)) * (K @ K)


class GNMAdapter(ExternalModelAdapterBase):
    model_id = "gnm"
    display_name = "GNM Head (Google)"
    third_party_folder = "gnm"
    entrypoint_module = "gnm.shape"
    default_topology_id = "gnm_head"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        if torch is None:
            raise RuntimeError("PyTorch is required for GNM parametric fitting.")

        self.ensure_ready()
        t0 = time.perf_counter()
        opts = options or {}

        template = load_canonical_head(prefer_flame=True)
        if template.topology_id != "flame_full_uv":
            raise RuntimeError("GNM head fitting requires third_party/pixel3dmm/assets/head_template.obj.")
        verts_reg, lms_3d, cameras, _ = register_multiview_to_head(template, views)

        gnm_npz = Path(self.validator.validate_model(self.model_id).checkpoints[0].resolved_path)
        lm_txt = (
            self.settings.third_party_dir
            / "gnm"
            / "gnm"
            / "shape"
            / "data"
            / "landmarks"
            / "head_sparse_68.txt"
        )

        dense_pts_np: np.ndarray | None = opts.get("dense_points_3d")
        if dense_pts_np is not None:
            pts = np.asarray(dense_pts_np, dtype=np.float32).reshape(-1, 3)
            pts = pts[np.isfinite(pts).all(axis=1)]
            if len(pts) > 4500:
                step = max(1, len(pts) // 4500)
                pts = pts[::step]
            dense_pts_np = pts if len(pts) >= 50 else None

        def _load_basis(device: Any, dtype: Any) -> dict[str, Any]:
            with np.load(str(gnm_npz), allow_pickle=False) as data:
                mean_v = torch.from_numpy(np.asarray(data["template_vertex_positions"], dtype=np.float32)).to(device)
                id_basis = torch.from_numpy(np.asarray(data["vertex_identity_basis"], dtype=np.float32)).to(device)
            lm_data = _load_gnm_sparse_landmarks(lm_txt) if lm_txt.exists() else None
            return {"mean_v": mean_v, "id_basis": id_basis, "lm_data": lm_data}

        def _infer(basis: Any):
            device = self.gpu_manager.device
            mean_v = basis["mean_v"]  # (17821, 3)
            id_basis = basis["id_basis"]  # (253, 17821, 3)
            lm_data = basis["lm_data"]

            if lm_data is not None:
                tri_idx_np, tri_w_np = lm_data
                pairs = [(ib, rname) for ib, rname in _IBUG68_TO_RHINO.items() if rname in lms_3d and ib < len(tri_idx_np)]
            else:
                pairs = []

            if len(pairs) >= 4:
                ib_sel = [p[0] for p in pairs]
                lm_tri_idx = torch.from_numpy(tri_idx_np[ib_sel]).to(device)  # (L, 3)
                lm_tri_w = torch.from_numpy(tri_w_np[ib_sel]).to(device)  # (L, 3)
                dst_lm_np = np.asarray([lms_3d[p[1]] for p in pairs], dtype=np.float32)

                mean_np = mean_v.detach().cpu().numpy()
                src_lm0 = np.sum(mean_np[tri_idx_np[ib_sel]] * tri_w_np[ib_sel, :, None], axis=1)
                s0, R0, t0_np = umeyama_similarity(src_lm0, dst_lm_np)
                R0_t = torch.from_numpy(R0.astype(np.float32)).to(device)
                t0_t = torch.from_numpy(t0_np.astype(np.float32)).to(device)
                dst_lm_t = torch.from_numpy(dst_lm_np).to(device)
            else:
                lm_tri_idx = None
                lm_tri_w = None
                mean_np = mean_v.detach().cpu().numpy()
                s0 = 1000.0 if float(np.std(mean_np)) < 2.0 else 1.0
                R0_t = torch.eye(3, device=device, dtype=torch.float32)
                t0_t = torch.from_numpy(verts_reg.mean(axis=0).astype(np.float32) - s0 * mean_np.mean(axis=0)).to(device)
                dst_lm_t = None

            # Coarse alignment parameter refinement + 253 GNM identity blendshapes on GPU
            beta = torch.zeros((id_basis.shape[0],), device=device, dtype=torch.float32, requires_grad=True)
            log_scale = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)
            delta_rvec = torch.zeros((3,), device=device, dtype=torch.float32, requires_grad=True)
            delta_trans = torch.zeros((3,), device=device, dtype=torch.float32, requires_grad=True)

            dense_t = (
                torch.from_numpy(dense_pts_np).to(device=device, dtype=torch.float32)
                if dense_pts_np is not None
                else None
            )

            optim = torch.optim.Adam([beta, log_scale, delta_rvec, delta_trans], lr=0.04)
            n_iters = int(opts.get("gnm_fit_iters", 90 if dense_t is not None else 60))
            # Frontal face vertices (~+Z in canonical space) to focus Chamfer fit against dense cloud
            front_v_mask = mean_v[:, 2] > torch.quantile(mean_v[:, 2], 0.35)
            front_idx = torch.nonzero(front_v_mask, as_tuple=True)[0]
            if len(front_idx) > 2500:
                front_idx = front_idx[:: max(1, len(front_idx) // 2500)]

            for _ in range(n_iters):
                optim.zero_grad(set_to_none=True)
                v_local = mean_v + torch.einsum("k,kvc->vc", beta, id_basis)
                R_delta = _rodrigues_matrix(delta_rvec)
                scale_cur = s0 * torch.exp(log_scale.clamp(-0.5, 0.5))
                v_world = scale_cur * ((v_local @ R0_t.T) @ R_delta.T) + t0_t + delta_trans

                loss = 0.015 * torch.mean(beta * beta) + 0.05 * torch.sum(delta_rvec * delta_rvec)
                if dst_lm_t is not None and lm_tri_idx is not None and lm_tri_w is not None:
                    v_lms = torch.sum(v_world[lm_tri_idx] * lm_tri_w.unsqueeze(-1), dim=1)
                    loss = loss + 1.0 * F.smooth_l1_loss(v_lms, dst_lm_t, beta=2.0)

                if dense_t is not None:
                    # Sample closest surface points from dense backbone cloud (with outlier gating at 14 mm)
                    dmat = torch.cdist(dense_t, v_world[front_idx])  # (M, V_sub)
                    min_d, _ = dmat.min(dim=1)
                    inlier = min_d < 14.0
                    if inlier.any():
                        loss = loss + 2.5 * torch.mean(min_d[inlier] ** 2)

                loss.backward()
                optim.step()

            with torch.no_grad():
                v_local = mean_v + torch.einsum("k,kvc->vc", beta, id_basis)
                R_delta = _rodrigues_matrix(delta_rvec)
                scale_cur = s0 * torch.exp(log_scale.clamp(-0.5, 0.5))
                v_world = scale_cur * ((v_local @ R0_t.T) @ R_delta.T) + t0_t + delta_trans
                fitted_verts = v_world.detach().cpu().numpy().astype(np.float32)
                if lm_tri_idx is not None and lm_tri_w is not None:
                    src_fit_lms = (
                        torch.sum(v_world[lm_tri_idx] * lm_tri_w.unsqueeze(-1), dim=1)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    dst_fit_lms = dst_lm_t.detach().cpu().numpy()
                else:
                    src_fit_lms, dst_fit_lms = None, None
            return fitted_verts, src_fit_lms, dst_fit_lms

        fitted_verts, src_fit_lms, dst_fit_lms = self.gpu_manager.run_model(self.model_id, _load_basis, _infer, inference_mode=False)

        peak_vram = max(
            float(self.gpu_manager.last_peak_vram_mb),
            float(opts.get("backbone_peak_vram_mb") or 0.0),
        )
        dt = time.perf_counter() - t0
        return finalize_mesh_result(
            src_verts=fitted_verts,
            src_lm_pts=src_fit_lms,
            dst_lm_pts=dst_fit_lms,
            verts_reg=verts_reg,
            lms_3d=lms_3d,
            cameras=cameras,
            template=template,
            display_name=self.display_name,
            workflow_name=workflow_name,
            inference_time=dt,
            peak_gpu_memory_mb=peak_vram,
            point_maps=opts.get("point_maps_grid"),
            confidence_maps=opts.get("confidence_maps"),
            already_aligned=True,
        )
