"""Shared GPU inference, alignment, UV lifting, and landmark-correspondence utilities."""

from __future__ import annotations

import importlib.util
import logging
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def ensure_repo_on_path(repo_dir: Path, extra_subdirs: tuple[str, ...] = ()) -> None:
    """Insert a third-party repository root and optional src subdirs onto sys.path."""
    candidates = [repo_dir] + [repo_dir / sub for sub in extra_subdirs]
    for path in reversed(candidates):
        if path.exists():
            p_str = str(path)
            if p_str not in sys.path:
                sys.path.insert(0, p_str)


def load_module_from_file(unique_name: str, file_path: Path) -> Any:
    """Load a specific Python file under a unique module name to prevent sys.modules collisions."""
    if unique_name in sys.modules:
        return sys.modules[unique_name]
    spec = importlib.util.spec_from_file_location(unique_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec for {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _to_namespace(obj: Any) -> Any:
    """Recursively convert nested dicts into SimpleNamespace for config attribute access."""
    if isinstance(obj, dict):
        return types.SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


@contextmanager
def patch_timm_no_download() -> Iterator[None]:
    """Force timm.create_model(pretrained=False) when checkpoint already includes encoder weights."""
    import timm

    orig_create = timm.create_model

    def _local_create_model(model_name: str, *args: Any, **kwargs: Any) -> Any:
        kwargs["pretrained"] = False
        return orig_create(model_name, *args, **kwargs)

    timm.create_model = _local_create_model
    try:
        yield
    finally:
        timm.create_model = orig_create


def ensure_pytorch_lightning_shim() -> None:
    """Provide a lightweight pytorch_lightning shim if Lightning is not installed."""
    if "pytorch_lightning" in sys.modules:
        return
    try:
        import pytorch_lightning  # noqa: F401
        return
    except ImportError:
        pass

    pl_mod = types.ModuleType("pytorch_lightning")
    pl_mod.LightningModule = nn.Module  # type: ignore[attr-defined]
    sys.modules["pytorch_lightning"] = pl_mod
    sys.modules["lightning"] = pl_mod


def ensure_module_shim(*names: str) -> None:
    """Provide minimal dummy module/package shims for unused third-party top-level imports."""
    for name in names:
        if name in sys.modules:
            continue
        try:
            __import__(name)
            continue
        except ImportError:
            pass
        parts = name.split(".")
        accum = ""
        for idx, part in enumerate(parts):
            accum = part if idx == 0 else f"{accum}.{part}"
            if accum not in sys.modules:
                mod = types.ModuleType(accum)
                if idx < len(parts) - 1:
                    mod.__path__ = []  # type: ignore[attr-defined]
                sys.modules[accum] = mod
                if idx > 0:
                    setattr(sys.modules[".".join(parts[:idx])], part, mod)


def ensure_open3d_shim() -> None:
    """Provide a minimal open3d shim when only unused evaluation utilities import it."""
    ensure_module_shim("open3d")


def umeyama_similarity(
    src: np.ndarray,
    dst: np.ndarray,
    robust_iters: int = 3,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Solve dst ~= scale * (R @ src) + t with det(R)=+1 and iterative MAD outlier rejection.
    """
    s_pts = np.asarray(src, dtype=np.float64)
    d_pts = np.asarray(dst, dtype=np.float64)
    valid = np.isfinite(s_pts).all(axis=1) & np.isfinite(d_pts).all(axis=1)
    s_pts = s_pts[valid]
    d_pts = d_pts[valid]

    if len(s_pts) < 3:
        raise ValueError("Need at least 3 valid 3D pairs for Umeyama similarity.")

    mask = np.ones(len(s_pts), dtype=bool)
    scale = 1.0
    R = np.eye(3, dtype=np.float64)
    t = np.zeros(3, dtype=np.float64)

    for _ in range(max(1, robust_iters)):
        sp = s_pts[mask]
        dp = d_pts[mask]
        if len(sp) < 3:
            sp, dp = s_pts, d_pts

        mu_s = sp.mean(axis=0)
        mu_d = dp.mean(axis=0)
        sc = sp - mu_s
        dc = dp - mu_d

        var_s = float(np.mean(np.sum(sc * sc, axis=1)))
        if var_s < 1e-12:
            raise ValueError("Degenerate source variance in Umeyama alignment.")

        cov = (dc.T @ sc) / float(len(sp))
        U, D, Vt = np.linalg.svd(cov)
        S = np.eye(3, dtype=np.float64)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            S[2, 2] = -1.0

        R = U @ S @ Vt
        scale = float(np.sum(D * np.diag(S)) / var_s)
        if not np.isfinite(scale) or scale <= 1e-9:
            scale = float(np.sqrt(np.mean(np.sum(dc * dc, axis=1)) / max(var_s, 1e-12)))
        t = mu_d - scale * (R @ mu_s)

        pred = scale * (R @ s_pts.T).T + t[None, :]
        errs = np.linalg.norm(pred - d_pts, axis=1)
        med = float(np.median(errs))
        if len(s_pts) >= 6:
            new_mask = errs <= max(12.0, med * 2.5)
            if int(np.sum(new_mask)) >= 4:
                mask = new_mask

    return float(scale), R, t


def prepare_square_views(
    views: list[dict[str, Any]],
    size: int,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Resize RGB view images cleanly to (S, size, size, 3) float32 in [0, 1]."""
    resized: list[np.ndarray] = []
    scales: list[tuple[float, float]] = []
    for v in views:
        rgb = np.asarray(v["rgb"], dtype=np.uint8)
        h, w = rgb.shape[:2]
        interp = cv2.INTER_AREA if (w > size or h > size) else cv2.INTER_LINEAR
        img_sq = cv2.resize(rgb, (size, size), interpolation=interp).astype(np.float32) / 255.0
        resized.append(img_sq)
        scales.append((float(size) / max(float(w), 1.0), float(size) / max(float(h), 1.0)))
    return np.stack(resized, axis=0), scales


def _sample_point_map_patch(pmap: np.ndarray, x: float, y: float, radius: int = 1) -> np.ndarray | None:
    """Median sample finite 3D coordinates around pixel (x, y) in a point map (H, W, 3)."""
    h, w = pmap.shape[:2]
    xi = int(round(x))
    yi = int(round(y))
    if not (0 <= xi < w and 0 <= yi < h):
        return None
    x0, x1 = max(0, xi - radius), min(w, xi + radius + 1)
    y0, y1 = max(0, yi - radius), min(h, yi + radius + 1)
    patch = pmap[y0:y1, x0:x1].reshape(-1, 3)
    finite = patch[np.isfinite(patch).all(axis=1)]
    if len(finite) == 0:
        return None
    return np.median(finite, axis=0)


def align_point_maps_to_head_mm(
    point_maps: np.ndarray,
    confidence_maps: np.ndarray | None,
    views: list[dict[str, Any]],
    verts_reg: np.ndarray,
    lms_3d: dict[str, np.ndarray],
    conf_percentile: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Align model-predicted multi-view point maps (S, H, W, 3) into NoseLab canonical head mm space
    using multi-view 2D->3D landmark correspondences and robust Umeyama similarity estimation.
    """
    pmaps = np.asarray(point_maps, dtype=np.float32)
    if pmaps.ndim == 3:
        pmaps = pmaps[None, ...]
    S, H_p, W_p, _ = pmaps.shape

    src_pts: list[np.ndarray] = []
    dst_pts: list[np.ndarray] = []

    for i, view in enumerate(views[:S]):
        lms_info = view.get("landmarks")
        if lms_info is None:
            continue
        named_2d = lms_info.key_points_px
        orig_h, orig_w = np.asarray(view["rgb"]).shape[:2]
        sx = float(W_p) / max(float(orig_w), 1.0)
        sy = float(H_p) / max(float(orig_h), 1.0)
        for name, target_mm in lms_3d.items():
            if name not in named_2d:
                continue
            pt2 = named_2d[name]
            px, py = float(pt2[0]) * sx, float(pt2[1]) * sy
            pt3 = _sample_point_map_patch(pmaps[i], px, py, radius=2)
            if pt3 is not None and np.isfinite(pt3).all():
                src_pts.append(pt3)
                dst_pts.append(np.asarray(target_mm, dtype=np.float64))

    aligned_pmaps = pmaps.astype(np.float64, copy=True)
    scale = 1.0

    if len(src_pts) >= 4:
        try:
            scale, R, t = umeyama_similarity(np.asarray(src_pts), np.asarray(dst_pts))
            flat = aligned_pmaps.reshape(-1, 3)
            fin = np.isfinite(flat).all(axis=1)
            flat[fin] = scale * (R @ flat[fin].T).T + t[None, :]
            aligned_pmaps = flat.reshape(S, H_p, W_p, 3)
        except Exception as exc:
            logger.warning("Umeyama landmark alignment fallback triggered: %s", exc)
            aligned_pmaps, scale = _fallback_bbox_align(aligned_pmaps, verts_reg)
    else:
        aligned_pmaps, scale = _fallback_bbox_align(aligned_pmaps, verts_reg)

    # Filter dense surface points within head bounding volume around face center
    flat_all = aligned_pmaps.reshape(-1, 3)
    valid = np.isfinite(flat_all).all(axis=1)
    if confidence_maps is not None:
        conf_flat = np.asarray(confidence_maps, dtype=np.float32).reshape(-1)
        if len(conf_flat) == len(flat_all):
            fin_conf = conf_flat[valid]
            if len(fin_conf) > 100:
                thresh = float(np.percentile(fin_conf, float(conf_percentile)))
                valid &= conf_flat >= thresh

    head_center = verts_reg.mean(axis=0).astype(np.float64)
    dists = np.linalg.norm(flat_all - head_center[None, :], axis=1)
    valid &= dists < 230.0
    dense_pts = flat_all[valid].astype(np.float32)

    # Cap point count for fast O(N) KNN/RBF surface refinement without memory spikes
    if len(dense_pts) > 25000:
        step = max(1, len(dense_pts) // 25000)
        dense_pts = dense_pts[::step]

    return dense_pts, aligned_pmaps.astype(np.float32), float(scale)


def _fallback_bbox_align(pmaps: np.ndarray, verts_reg: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale and translate point cloud quantiles to canonical head bounding box if landmarks fail."""
    flat = pmaps.reshape(-1, 3).copy()
    fin = np.isfinite(flat).all(axis=1)
    pts = flat[fin]
    if len(pts) < 16:
        return pmaps.astype(np.float32), 1.0

    src_center = np.median(pts, axis=0)
    src_span = float(np.percentile(np.linalg.norm(pts - src_center[None, :], axis=1), 75))
    dst_center = np.mean(verts_reg, axis=0)
    dst_span = float(np.percentile(np.linalg.norm(verts_reg - dst_center[None, :], axis=1), 75))
    scale = dst_span / max(src_span, 1e-6)
    flat[fin] = (pts - src_center[None, :]) * scale + dst_center[None, :]
    return flat.reshape(pmaps.shape), float(scale)


def align_mesh_to_head_mm(
    src_verts: np.ndarray,
    src_lm_pts: np.ndarray | None,
    dst_lm_pts: np.ndarray | None,
    verts_reg: np.ndarray,
) -> np.ndarray:
    """Align reconstructed AI mesh vertices cleanly into NoseLab canonical head mm coordinates."""
    verts = np.asarray(src_verts, dtype=np.float64)
    if src_lm_pts is not None and dst_lm_pts is not None and len(src_lm_pts) >= 4 and len(dst_lm_pts) >= 4:
        try:
            scale, R, t = umeyama_similarity(src_lm_pts, dst_lm_pts)
            return (scale * (R @ verts.T).T + t[None, :]).astype(np.float32)
        except Exception as exc:
            logger.warning("Mesh landmark Umeyama alignment fallback: %s", exc)

    # Bounding-box / extent fallback
    src_c = np.median(verts, axis=0)
    dst_c = np.mean(verts_reg, axis=0)
    src_std = np.maximum(np.std(verts, axis=0), 1e-6)
    dst_std = np.std(verts_reg, axis=0)
    scale = float(np.median(dst_std / src_std))
    return ((verts - src_c[None, :]) * scale + dst_c[None, :]).astype(np.float32)


def run_farl_face_parsing(
    views: list[dict[str, Any]],
    ckpt_path: Path,
    gpu_manager: Any,
    size: int = 512,
) -> np.ndarray:
    """Run TorchScript FaRL CelebM face parsing on CUDA and return (S, size, size) soft masks."""
    if torch is None:
        raise RuntimeError("PyTorch is required for FaRL face parsing.")

    def _load(device: Any, dtype: Any) -> Any:
        mod = torch.jit.load(str(ckpt_path), map_location=device)
        mod.eval()
        return mod

    imgs_np, _ = prepare_square_views(views, size)
    masks_out: list[np.ndarray] = []

    def _infer(farl_model: Any):
        device = gpu_manager.device
        # CelebM FaRL labels: 0=background, 1..13=face/nose/eyes/brows/mouth/ears, 14=neck, 17=hair
        fg_ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], device=device)
        with torch.inference_mode():
            for idx in range(len(imgs_np)):
                # FaRL JIT accepts uint8/float tensor (1, 3, H, W) in [0, 255] or [0, 1] depending on export;
                # normalize via 0..255 uint8 -> float which handles standard facer TorchScript wrapper.
                chw = torch.from_numpy((imgs_np[idx] * 255.0).clip(0, 255)).permute(2, 0, 1).unsqueeze(0).to(device)
                out = farl_model(chw.float())
                logits = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(logits, dict):
                    logits = next(iter(logits.values()))
                probs = torch.softmax(logits, dim=1)
                if probs.shape[1] > 13:
                    mask = probs[0, fg_ids].sum(dim=0)
                else:
                    mask = 1.0 - probs[0, 0]
                masks_out.append(mask.detach().float().clamp(0.0, 1.0).cpu().numpy())

    gpu_manager.run_model("facer", _load, _infer)

    return np.stack(masks_out, axis=0).astype(np.float32)


def run_pixel3dmm_uv(
    views: list[dict[str, Any]],
    uv_ckpt_path: Path,
    third_party_root: Path,
    gpu_manager: Any,
    size: int = 512,
) -> np.ndarray:
    """
    Run TUM Pixel3DMM UV prediction network on GPU across all views with mirrored averaging.
    Returns (S, size, size, 2) UV coordinates in [0, 1].
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for Pixel3DMM UV inference.")

    ensure_pytorch_lightning_shim()
    p3_repo = third_party_root / "pixel3dmm"
    ensure_repo_on_path(p3_repo, ("src",))

    from pixel3dmm.lightning.p3dmm_network import Network  # type: ignore

    def _load(device: Any, dtype: Any) -> Any:
        ckpt = torch.load(str(uv_ckpt_path), map_location="cpu", weights_only=False)
        hparams = ckpt.get("hyper_parameters", {})
        cfg_dict = hparams.get("cfg")
        if cfg_dict is None:
            raise RuntimeError(f"Pixel3DMM checkpoint {uv_ckpt_path} missing hyper_parameters['cfg'].")

        cfg_dict = dict(cfg_dict)
        cfg_dict["n_views"] = 1
        cfg = _to_namespace(cfg_dict)

        state_dict_raw = ckpt["state_dict"]
        net_sd = {
            (k[4:] if k.startswith("net.") else k): v
            for k, v in state_dict_raw.items()
            if k.startswith("net.") or "." in k
        }

        with patch_timm_no_download():
            net = Network(cfg)
        net.load_state_dict(net_sd, strict=False)
        del ckpt, state_dict_raw, net_sd
        net.to(device=device)
        net.eval()
        return net

    imgs_np, _ = prepare_square_views(views, size)
    uv_maps: list[np.ndarray] = []

    def _infer(net: Any):
        device = gpu_manager.device
        with torch.inference_mode():
            for idx in range(len(imgs_np)):
                rgb_bhwc = torch.from_numpy(imgs_np[idx]).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
                rgb_flip = torch.flip(rgb_bhwc, dims=[-2])

                with torch.autocast(device_type=device.type, dtype=gpu_manager.dtype, enabled=gpu_manager.cuda_available):
                    out_raw = net({"tar_rgb": rgb_bhwc})
                    pred = (out_raw[0] if isinstance(out_raw, tuple) else out_raw)["uv_map"][0, 0].float()
                    out_flip_raw = net({"tar_rgb": rgb_flip})
                    pred_flip = (out_flip_raw[0] if isinstance(out_flip_raw, tuple) else out_flip_raw)["uv_map"][0, 0].float()

                pred_flip = torch.flip(pred_flip, dims=[-1])
                # Pixel3DMM predicts signed UVs; the FLAME atlas mirror axis
                # is offset by 0.0075 in the network's signed coordinates.
                pred_flip[0] = 0.015 - pred_flip[0]
                uv_avg = (pred + pred_flip) * 0.25 + 0.5
                uv_hwc = uv_avg.permute(1, 2, 0).clamp(0.0, 1.0).detach().cpu().numpy()
                uv_maps.append(uv_hwc)

    gpu_manager.run_model("pixel3dmm_uv", _load, _infer)

    return np.stack(uv_maps, axis=0).astype(np.float32)


def finalize_backbone_result(
    point_maps: np.ndarray,
    confidence_maps: np.ndarray | None,
    views: list[dict[str, Any]],
    display_name: str,
    workflow_name: str,
    inference_time: float,
    peak_gpu_memory_mb: float,
    topology_id: str = "noselab_canonical_v1",
    camera_intrinsics: list | None = None,
    camera_extrinsics: list | None = None,
    conf_percentile: float = 20.0,
) -> Any:
    """Align multi-view backbone point maps into canonical mm head space and refine nose detail."""
    from backend.geometry.canonical_head import load_canonical_head
    from backend.geometry.nose_refinement import refine_nose_from_multiview
    from backend.geometry.registration import register_multiview_to_head
    from backend.reconstruction.base import ReconstructionResult

    # Align dense backbone geometry to the same anatomical head used by the
    # downstream FLAME and GNM fitting stages.
    template = load_canonical_head(prefer_flame=True)
    verts_reg, lms_3d, cameras, _ = register_multiview_to_head(template, views)
    dense_pts, aligned_pmaps, scale = align_point_maps_to_head_mm(
        point_maps, confidence_maps, views, verts_reg, lms_3d, conf_percentile=conf_percentile
    )
    verts_final, lms_3d = refine_nose_from_multiview(
        verts_reg, lms_3d, template, cameras, dense_points_3d=dense_pts
    )
    return ReconstructionResult(
        vertices=verts_final,
        faces=template.faces.copy(),
        uv_coordinates=template.uvs.copy(),
        uv_faces=template.uv_faces.copy(),
        texture=None,
        point_maps=aligned_pmaps,
        point_map_view_ids=tuple(view["view_id"] for view in views),
        confidence_maps=confidence_maps.astype(np.float32) if confidence_maps is not None else None,
        camera_intrinsics=camera_intrinsics or [c.K.tolist() for c in cameras],
        camera_extrinsics=camera_extrinsics or [{"R": c.R.tolist(), "t": c.t.tolist()} for c in cameras],
        landmarks_3d={k: v.tolist() for k, v in lms_3d.items()},
        topology_id=template.topology_id,
        coordinate_system="noselab_right_handed_y_up_z_front",
        units="mm",
        scale_to_mm=float(scale),
        model_name=display_name,
        workflow_name=workflow_name,
        inference_time=round(inference_time, 3),
        total_processing_time=round(inference_time, 3),
        peak_gpu_memory_mb=round(float(peak_gpu_memory_mb), 2),
        camera_views=cameras,
        landmark_indices=dict(template.landmark_indices),
    )


def finalize_mesh_result(
    src_verts: np.ndarray,
    src_lm_pts: np.ndarray | None,
    dst_lm_pts: np.ndarray | None,
    verts_reg: np.ndarray,
    lms_3d: dict[str, np.ndarray],
    cameras: list[Any],
    template: Any,
    display_name: str,
    workflow_name: str,
    inference_time: float,
    peak_gpu_memory_mb: float,
    point_maps: np.ndarray | None = None,
    confidence_maps: np.ndarray | None = None,
    already_aligned: bool = False,
) -> Any:
    """Register a fitted/predicted 3D mesh into NoseLab editable canonical head topology."""
    from backend.geometry.nose_refinement import refine_nose_from_multiview
    from backend.geometry.topology import register_arbitrary_mesh_to_canonical
    from backend.reconstruction.base import ReconstructionResult

    aligned_src = (
        np.asarray(src_verts, dtype=np.float32)
        if already_aligned
        else align_mesh_to_head_mm(src_verts, src_lm_pts, dst_lm_pts, verts_reg)
    )
    fitted = register_arbitrary_mesh_to_canonical(aligned_src, template, fitted_vertices=verts_reg)
    verts_final, lms_final = refine_nose_from_multiview(fitted, lms_3d, template, cameras)
    return ReconstructionResult(
        raw_geometry=np.asarray(aligned_src, dtype=np.float32),
        vertices=verts_final,
        faces=template.faces.copy(),
        uv_coordinates=template.uvs.copy(),
        uv_faces=template.uv_faces.copy(),
        texture=None,
        point_maps=point_maps,
        confidence_maps=confidence_maps,
        camera_intrinsics=[c.K.tolist() for c in cameras],
        camera_extrinsics=[{"R": c.R.tolist(), "t": c.t.tolist()} for c in cameras],
        landmarks_3d={k: v.tolist() for k, v in lms_final.items()},
        topology_id=template.topology_id,
        coordinate_system="noselab_right_handed_y_up_z_front",
        units="mm",
        scale_to_mm=1.0,
        model_name=display_name,
        workflow_name=workflow_name,
        inference_time=round(inference_time, 3),
        total_processing_time=round(inference_time, 3),
        peak_gpu_memory_mb=round(float(peak_gpu_memory_mb), 2),
        camera_views=cameras,
        landmark_indices=dict(template.landmark_indices),
    )
