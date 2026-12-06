"""RealDenseFace (ZJU) + FLAME dense UV-space correspondence & relative-depth reconstruction adapter."""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import yaml

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from backend.geometry.canonical_head import load_canonical_head
from backend.geometry.registration import register_multiview_to_head
from backend.reconstruction.adapters._gpu_utils import finalize_mesh_result
from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase
from backend.reconstruction.base import ReconstructionResult
from backend.reconstruction.view_selection import select_view_indices


@contextmanager
def _scoped_realdenseface_imports(repo_dir: Path) -> Iterator[None]:
    """Isolate RealDenseFace's top-level `models` and `common` packages from sibling repos."""
    prefixes = ("models", "common", "tracker", "camera")
    saved_modules: dict[str, Any] = {}
    for name in list(sys.modules.keys()):
        if name in prefixes or any(name.startswith(f"{p}.") for p in prefixes):
            saved_modules[name] = sys.modules.pop(name)
    repo_str = str(repo_dir)
    added_path = False
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        added_path = True
    try:
        yield
    finally:
        for name in list(sys.modules.keys()):
            if name in prefixes or any(name.startswith(f"{p}.") for p in prefixes):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        if added_path and repo_str in sys.path:
            sys.path.remove(repo_str)


def _find_flame_pickle(model_root: Path) -> Path | None:
    flame_dir = model_root / "flame"
    for rel in (
        "FLAME2023_Open/flame2023_Open.pkl",
        "FLAME2023/flame2023.pkl",
        "flame2023.pkl",
        "FLAME2020/generic_model.pkl",
    ):
        cand = flame_dir / rel
        if cand.is_file():
            return cand
    return None


def _square_bbox_from_landmarks(lms: Any, img_w: int, img_h: int) -> np.ndarray:
    if lms is not None and getattr(lms, "key_points_px", None):
        pts = np.asarray(list(lms.key_points_px.values()), dtype=np.float32)[:, :2]
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        bw, bh = max(20.0, float(x1 - x0)), max(20.0, float(y1 - y0))
        return np.array(
            [
                max(0.0, float(x0 - 0.15 * bw)),
                max(0.0, float(y0 - 0.30 * bh)),
                min(float(img_w), float(x1 + 0.15 * bw)),
                min(float(img_h), float(y1 + 0.15 * bh)),
            ],
            dtype=np.float32,
        )
    box = min(img_w, img_h) * 0.85
    cx, cy = (img_w - 1) * 0.5, (img_h - 1) * 0.5
    return np.array([cx - box * 0.5, cy - box * 0.5, cx + box * 0.5, cy + box * 0.5], dtype=np.float32)


class RealDenseFaceAdapter(ExternalModelAdapterBase):
    model_id = "realdenseface"
    display_name = "FLAME + RealDenseFace (Research collaborators)"
    third_party_folder = "RealDenseFace"
    entrypoint_module = "realdenseface_adapter"
    default_topology_id = "flame_full_uv"

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        if torch is None:
            raise RuntimeError("PyTorch is required for RealDenseFace inference.")
        conf_pct = float((options or {}).get("rdf_conf_percentile", 35.0))

        self.ensure_ready()
        t0 = time.perf_counter()

        repo_dir = self.settings.third_party_dir / "RealDenseFace"
        cfg_path = repo_dir / "configs" / "model" / "vitb.yaml"
        if not cfg_path.is_file():
            raise RuntimeError(f"RealDenseFace config not found at {cfg_path}")

        ckpt_map = {
            cp.filename: Path(cp.resolved_path)
            for cp in self.validator.validate_model(self.model_id).checkpoints
        }
        vitb_path = ckpt_map["vitb.pth"]
        facebox_path = ckpt_map["face_box.pth"]
        assets_path = ckpt_map["flame_assets.npz"]

        model_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        model_cfg["dino_pretrained"] = False
        target_size = int(model_cfg.get("target_size", 512))
        scale_coord = float(model_cfg.get("scale_coord", 1.0))
        scale_depth = float(model_cfg.get("scale_depth", 8.0))

        with np.load(str(assets_path), allow_pickle=False) as assets:
            vertex_uvs = np.asarray(assets["vertex_uvs"], dtype=np.float32)

        with _scoped_realdenseface_imports(repo_dir):
            from models.facebox import FaceDetector  # type: ignore
            from models.realdenseface import RealDenseFace  # type: ignore
            from tracker.inference.preprocess import (  # type: ignore
                crop_and_resize_image,
                enlarge_bbox,
                make_bbox_square,
            )

        sel_views = [views[i] for i in select_view_indices(views, 4)]

        def _load_models(device: Any, dtype: Any) -> dict[str, Any]:
            rdf = RealDenseFace(**model_cfg)
            sd = torch.load(str(vitb_path), map_location="cpu", weights_only=False)
            rdf.load_state_dict(sd, strict=True)
            del sd
            rdf.to(device=device)
            rdf.eval()
            rdf.build_inference_cache()

            det = FaceDetector(
                model_path=str(facebox_path),
                image_size=(512, 512),
                threshold=0.55,
                half=False,
                device=str(device),
                compile_model=False,
            )
            uv_grid = torch.from_numpy(vertex_uvs).to(device=device, dtype=torch.float32)
            uv_grid = (uv_grid.unsqueeze(0).unsqueeze(2) * 2.0 - 1.0)  # (1, 5023, 1, 2)
            return {"rdf": rdf, "det": det, "uv_grid": uv_grid}

        preds: list[dict[str, Any]] = []

        def _infer(bundle: dict[str, Any]) -> None:
            device = self.gpu_manager.device
            rdf = bundle["rdf"]
            det = bundle["det"]
            uv_grid = bundle["uv_grid"]
            mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)

            with torch.inference_mode():
                for v in sel_views:
                    rgb = np.asarray(v["rgb"], dtype=np.uint8)
                    h, w = rgb.shape[:2]

                    # FaceBox detection at 512x512 padded square
                    padded_h = max(h, w)
                    padded = cv2.copyMakeBorder(
                        rgb, 0, padded_h - h, 0, padded_h - w, cv2.BORDER_CONSTANT, value=0
                    )
                    det_in = cv2.resize(padded, (512, 512), interpolation=cv2.INTER_LINEAR)
                    det_t = torch.from_numpy(det_in).to(device=device, dtype=torch.float32).div_(255.0)
                    det_t = det_t.permute(2, 0, 1).unsqueeze(0).contiguous()
                    box, score = det.detect_one(det_t)
                    if score >= 0.55:
                        bbox = np.asarray(box, dtype=np.float32) * (padded_h / 512.0)
                        bbox[0::2] = np.clip(bbox[0::2], 0.0, float(w))
                        bbox[1::2] = np.clip(bbox[1::2], 0.0, float(h))
                        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                            bbox = _square_bbox_from_landmarks(v.get("landmarks"), w, h)
                    else:
                        bbox = _square_bbox_from_landmarks(v.get("landmarks"), w, h)

                    sq_box = make_bbox_square(enlarge_bbox(bbox, 1.3))
                    crop_rgb, crop_box = crop_and_resize_image(rgb, sq_box, target_size)

                    inp = torch.from_numpy(crop_rgb).to(device=device, dtype=torch.float32).div_(255.0)
                    inp = (inp.permute(2, 0, 1).unsqueeze(0) - mean) / std
                    with torch.autocast(
                        device_type=device.type,
                        dtype=self.gpu_manager.dtype,
                        enabled=self.gpu_manager.cuda_available,
                    ):
                        coords, coord_lv, depths, depth_lv = rdf(inp)
                        coords = (coords / scale_coord) * 0.5 + 0.5
                        depths = depths / scale_depth

                    v_xy = F.grid_sample(coords.float(), uv_grid, mode="bilinear", align_corners=False)
                    v_xy = v_xy.squeeze(0).squeeze(-1).permute(1, 0)  # (5023, 2)
                    v_lv = F.grid_sample(coord_lv.float(), uv_grid, mode="bilinear", align_corners=False).view(-1)
                    v_z = F.grid_sample(depths.float(), uv_grid, mode="bilinear", align_corners=False).view(-1)
                    v_zlv = F.grid_sample(depth_lv.float(), uv_grid, mode="bilinear", align_corners=False).view(-1)

                    bw = float(crop_box[2] - crop_box[0])
                    bh = float(crop_box[3] - crop_box[1])
                    px_xy = v_xy.detach().cpu().numpy().astype(np.float32)
                    px_xy[:, 0] = px_xy[:, 0] * bw + float(crop_box[0])
                    px_xy[:, 1] = px_xy[:, 1] * bh + float(crop_box[1])
                    conf = np.exp(-0.5 * np.clip((v_lv + v_zlv).detach().cpu().numpy(), -8.0, 6.0)).astype(np.float32)

                    preds.append(
                        {
                            "view_id": v["view_id"],
                            "px_xy": px_xy,
                            "rel_z": v_z.detach().cpu().numpy().astype(np.float32),
                            "conf": conf,
                            "w": w,
                            "h": h,
                        }
                    )

        self.gpu_manager.run_model(self.model_id, _load_models, _infer)
        peak_vram = float(self.gpu_manager.last_peak_vram_mb)

        template = load_canonical_head(prefer_flame=True)
        if template.topology_id != "flame_full_uv":
            raise RuntimeError("FLAME + RealDenseFace requires third_party/pixel3dmm/assets/head_template.obj.")
        verts_reg, lms_3d, cameras, _ = register_multiview_to_head(template, views)

        # Fuse multi-view dense UV+depth vertex predictions into canonical mm space
        cam_map = {cam.view_id: cam for cam in cameras}
        nose_tip_mm = np.asarray(lms_3d.get("nose_tip", verts_reg.mean(axis=0)), dtype=np.float64)
        dense_cloud: list[np.ndarray] = []

        for pred in preds:
            cam = cam_map.get(pred["view_id"])
            if cam is None:
                continue
            conf = pred["conf"]
            keep = (
                np.isfinite(pred["px_xy"]).all(axis=1)
                & np.isfinite(pred["rel_z"])
                & (pred["px_xy"][:, 0] >= 0.0)
                & (pred["px_xy"][:, 0] <= float(pred["w"]))
                & (pred["px_xy"][:, 1] >= 0.0)
                & (pred["px_xy"][:, 1] <= float(pred["h"]))
                & (conf >= np.percentile(conf, conf_pct))
            )
            if int(np.sum(keep)) < 200:
                continue
            z_anchor = float((cam.R @ nose_tip_mm + cam.t)[2])
            if z_anchor <= 40.0:
                z_anchor = 480.0
            rel_z = pred["rel_z"][keep].astype(np.float64) * 1000.0
            rel_z -= np.median(rel_z)
            z_cam = np.clip(z_anchor + rel_z, 80.0, 2000.0)

            uv_px = pred["px_xy"][keep].astype(np.float64)
            x_cam = (uv_px[:, 0] - cam.K[0, 2]) * z_cam / max(cam.K[0, 0], 1e-6)
            y_cam = (uv_px[:, 1] - cam.K[1, 2]) * z_cam / max(cam.K[1, 1], 1e-6)
            pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
            pts_world = (cam.R.T @ (pts_cam - cam.t[None, :]).T).T
            dists = np.linalg.norm(pts_world - verts_reg.mean(axis=0)[None, :], axis=1)
            dense_cloud.append(pts_world[dists < 200.0].astype(np.float32))

        src_pts = np.concatenate(dense_cloud, axis=0) if dense_cloud else verts_reg.copy()

        # Optional parametric FLAME2023 shape fitting when local FLAME pickle is installed
        flame_pkl = _find_flame_pickle(self.settings.model_root)
        if flame_pkl is not None and dense_cloud:
            import pickle

            with open(flame_pkl, "rb") as f:
                fdata = pickle.load(f, encoding="latin1")
            v_tmpl = np.asarray(fdata["v_template"], dtype=np.float32) * 1000.0
            s_dirs = np.asarray(fdata["shapedirs"], dtype=np.float32)[..., :100] * 1000.0
            n_v = len(v_tmpl)
            v_tmpl_center = v_tmpl - v_tmpl.mean(axis=0, keepdims=True)
            dst_center = verts_reg.mean(axis=0).astype(np.float32)
            pts_t = torch.from_numpy(src_pts[:: max(1, len(src_pts) // 2500)]).to(
                device=self.gpu_manager.device, dtype=torch.float32
            )
            vt_t = torch.from_numpy(v_tmpl_center + dst_center[None, :]).to(
                device=self.gpu_manager.device, dtype=torch.float32
            )
            sd_t = torch.from_numpy(s_dirs.reshape(n_v * 3, 100)).to(
                device=self.gpu_manager.device, dtype=torch.float32
            )
            shape_c = torch.zeros((100,), device=self.gpu_manager.device, dtype=torch.float32, requires_grad=True)
            shift_t = torch.zeros((3,), device=self.gpu_manager.device, dtype=torch.float32, requires_grad=True)
            opt = torch.optim.Adam([shape_c, shift_t], lr=0.05)
            front_m = vt_t[:, 2] > torch.quantile(vt_t[:, 2], 0.35)
            f_idx = torch.nonzero(front_m, as_tuple=True)[0]
            for _ in range(45):
                opt.zero_grad(set_to_none=True)
                v_cur = vt_t + (sd_t @ shape_c).view(n_v, 3) + shift_t[None, :]
                min_d, _ = torch.cdist(pts_t, v_cur[f_idx]).min(dim=1)
                inlier = min_d < 16.0
                loss = 0.02 * torch.mean(shape_c * shape_c)
                if inlier.any():
                    loss = loss + torch.mean(min_d[inlier] ** 2)
                loss.backward()
                opt.step()
            with torch.no_grad():
                src_pts = (vt_t + (sd_t @ shape_c).view(n_v, 3) + shift_t[None, :]).detach().cpu().numpy().astype(np.float32)

        dt = time.perf_counter() - t0
        return finalize_mesh_result(
            src_verts=src_pts,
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
            already_aligned=True,
        )
