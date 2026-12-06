"""Shared full-head reconstruction stage used by every workflow.

Each AI model contributes *face evidence* (its mesh and/or dense point maps). This stage
fits the HRN full-head 3DMM to all photos plus that evidence, which yields a complete,
identity-consistent head (ears, skull, neck) in one fixed, densely sampled topology, and
fuses a photographic texture from all views. Regions never seen by any photo are marked
as estimated in `observed_mask`.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.config import get_settings
from backend.geometry.head_fitting import HeadFitResult, HeadFitter
from backend.geometry.hrn_head_model import BFM_FACE_VERTS, HRNHeadModel, load_hrn_head_model
from backend.geometry.registration import CameraView
from backend.texture.fusion import (
    SYNTH_SHADE,
    FusedTexture,
    fuse_texture,
    pad_texture,
    paint_repaired_cells,
    plan_uv_repair,
    rasterize_uv,
)
from backend.texture.nose_atlas import NoseAtlas, build_nose_atlas

logger = logging.getLogger(__name__)

MP_EYES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
           362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
MP_BROWS = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
MP_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
           78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]
MP_NOSE = [1, 2, 4, 5, 6, 19, 94, 97, 98, 115, 129, 168, 195, 197, 220, 237, 238, 239, 240, 241, 242,
           250, 326, 327, 344, 358, 440, 456, 457, 458, 459, 460, 461, 462]


@dataclass
class FullHeadOutput:
    vertices: np.ndarray        # (Nr, 3) render topology, head frame (mm)
    faces: np.ndarray
    uvs: np.ndarray
    texture: np.ndarray
    observed_mask: np.ndarray
    landmark_indices: dict[str, int]
    cameras: list[CameraView]
    fit: HeadFitResult
    timings: dict[str, float] = field(default_factory=dict)


class _StubGPU:
    """Minimal GPU manager shim so extract_hrn_view_coeffs can run standalone."""

    def __init__(self, device):
        self.device = device
        self.last_peak_vram_mb = 0.0

    def run_model(self, model_id, load, infer, inference_mode=True):
        net = load(self.device, None)
        try:
            return infer(net)
        finally:
            del net


@contextlib.contextmanager
def full_fp32_precision():
    """Run with exact FP32 matmuls/convs, then restore the caller's settings.

    Some backbones (MapAnything at import time) switch on TF32 process-wide. TF32 keeps a 10-bit
    mantissa, which visibly corrupts the fitter's projections (mm coordinates, ~3k px focal) and
    nearest-neighbour searches: measured 4x worse dense-landmark loss for every later job.
    """
    import torch

    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.get_float32_matmul_precision())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[0], saved[1]
        torch.set_float32_matmul_precision(saved[2])


def _with_full_precision(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with full_fp32_precision():
            return fn(*args, **kwargs)
    return wrapper


def full_head_available() -> bool:
    """True when the HRN full-head assets are present and torch can see a CUDA device."""
    try:
        import torch

        root = get_settings().model_root / "hrn_head" / "assets" / "3dmm"
        return torch.cuda.is_available() and (root / "BFM" / "ourRefineBFMEye0504_model.mat").exists() \
            and (root / "template_mesh" / "template_ourFull_bfmEyes.obj").exists()
    except Exception:
        return False


def hrn_initialisation(views: list[dict[str, Any]], gpu_manager: Any = None) -> tuple[np.ndarray, list[np.ndarray]]:
    import torch

    from backend.reconstruction.adapters.hrn_head import extract_hrn_view_coeffs

    settings = get_settings()
    gm = gpu_manager or _StubGPU(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    ids, exps, weights, _, _ = extract_hrn_view_coeffs(
        views, settings.third_party_dir / "hrn", settings.model_root / "hrn_head", gm, "hrn_head")
    w = np.asarray(weights, np.float64)
    w /= w.sum()
    return (np.stack(ids) * w[:, None]).sum(0).astype(np.float32), [e.astype(np.float32) for e in exps]


def _vertex_normals(model: HRNHeadModel, verts: np.ndarray) -> np.ndarray:
    """Outward unit normals per original vertex."""
    V = verts.astype(np.float64)
    F = model.split_to_orig[model.faces]
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return (N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def _ambient_occlusion(model: HRNHeadModel, verts: np.ndarray, normals: np.ndarray,
                       n_dirs: int = 96, res: int = 1024) -> np.ndarray | None:
    """Cosine-weighted ambient occlusion per original vertex (1 = fully open, 0 = enclosed).

    Rendered with nvdiffrast from `n_dirs` near-orthographic directions on the sphere: a vertex is lit
    from a direction if it is the front-most surface there. Ear folds and nostrils get low values,
    open skin ~1. Symmetric and resolution-independent, unlike curvature on an irregular mesh.
    """
    try:
        import torch

        from backend.geometry import nvdr
    except ImportError:
        return None
    if not nvdr.available():
        return None
    dev = torch.device("cuda")
    V = torch.from_numpy(verts.astype(np.float32)).to(dev)
    Nn = torch.from_numpy(normals.astype(np.float32)).to(dev)
    F = torch.from_numpy(model.split_to_orig[model.faces].astype(np.int32)).to(dev)
    c = V.mean(0)
    span = float((V.max(0).values - V.min(0).values).max()) * 1.1
    D = 4000.0
    f = D * res / span
    K = torch.tensor([[f, 0, res / 2], [0, f, res / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    i = np.arange(n_dirs) + 0.5
    phi, th = np.arccos(1 - 2 * i / n_dirs), np.pi * (1 + 5 ** 0.5) * i
    dirs = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1).astype(np.float32)
    lit = torch.zeros(len(V), device=dev)
    tot = torch.zeros(len(V), device=dev)
    with torch.no_grad():
        for d in dirs:
            zc = -d  # camera looks toward the head along -d
            up = np.array([0, 1, 0], np.float32) if abs(d[1]) < 0.9 else np.array([1, 0, 0], np.float32)
            xc = np.cross(up, zc); xc /= np.linalg.norm(xc)
            yc = np.cross(zc, xc)
            R = torch.from_numpy(np.stack([xc, yc, zc])).to(dev)
            x = (V - c) @ R.T
            x[:, 2] += D
            _, tri, depth = nvdr.render_attr(x, F, K, res, res, x[:, 2:3], (res, res), antialias=False)
            depth = torch.where(tri >= 0, depth, torch.full_like(depth, float("inf")))
            u = (K[0, 0] * x[:, 0] / x[:, 2] + K[0, 2]).long().clamp(0, res - 1)
            v = (K[1, 1] * x[:, 1] / x[:, 2] + K[1, 2]).long().clamp(0, res - 1)
            vis = (x[:, 2] <= depth[v, u] + 1.0).float()
            w = (Nn @ torch.from_numpy(d).to(dev)).clamp(min=0)
            lit += vis * w
            tot += w
    return (lit / tot.clamp(min=1e-6)).cpu().numpy().astype(np.float32)


def _region_labels(model: HRNHeadModel, neutral: np.ndarray, mp_vertex: np.ndarray,
                   normals: np.ndarray, occlusion: np.ndarray | None) -> np.ndarray:
    lab = np.zeros(model.n_vertices, np.int8)
    lab[:BFM_FACE_VERTS] = 1
    face = neutral[:BFM_FACE_VERTS]
    for ids, radius in ((MP_EYES, 6.0), (MP_BROWS, 6.0), (MP_LIPS, 5.0), (MP_NOSE, 7.0)):
        verts = [mp_vertex[i] for i in ids if mp_vertex[i] >= 0]
        if not verts:
            continue
        centers = face[verts]
        for s in range(0, len(face), 8000):
            d = np.linalg.norm(face[s:s + 8000, None, :] - centers[None], axis=2).min(1)
            lab[s:s + len(d)][d < radius] = 2
    # Region 3 = neck: head-part vertices below the jaw angle (gonion, iBUG 4/12) of this subject's
    # fitted shape. The neck is poorly observed (shadow under the jaw, collar, beard edge) and its
    # geometry is only loosely constrained, so photo edges projected onto it land in the wrong place
    # and show up as lines. It is textured from the colour-matched template instead.
    kp = neutral[np.asarray(model.keypoints68)]
    gonion_y = 0.5 * (kp[4, 1] + kp[12, 1])
    head = np.arange(model.n_vertices) >= BFM_FACE_VERTS
    lab[head & (neutral[:, 1] < gonion_y)] = 3
    # Region 4 = ears: fixed vertex set of the HRN topology (dense ear cluster beside the skull),
    # selected on the mean shape so it is identical for every subject. The ear shape comes from the
    # statistical model, not from the photos, so photo detail projected onto it lands misaligned
    # (folds, hair, shadows showing up as tears); ears get the subject's ear skin tone instead.
    lab[_ear_vertices(model)] = 4
    # Region 5 = underside of the nose (nostrils, columella base, alar rims seen from below). A frontal
    # photo sees it at a grazing angle, so one pixel smears over a long strip and the moustache/lip
    # bleeds into the nostrils. It only accepts well-viewed photo samples; the rest is synthesised
    # from the subject's own nose skin with geometric shading.
    lab[_nose_underside(model, neutral, normals, occlusion)] = 5
    return lab


def _nose_underside(model: HRNHeadModel, neutral: np.ndarray, normals: np.ndarray,
                    occlusion: np.ndarray | None) -> np.ndarray:
    kp = neutral[np.asarray(model.keypoints68)]
    alar = float(np.linalg.norm(kp[35] - kp[31]))
    ctr = (kp[31] + kp[35] + kp[33]) / 3.0
    face = np.arange(model.n_vertices) < BFM_FACE_VERTS
    ao = occlusion if occlusion is not None else np.ones(len(neutral), np.float32)
    # Only behind the subnasal point (nostril sills, columella base, alar rims) or deep inside the
    # nostrils: the lobule/tip in front is well photographed and must keep the photo texture.
    behind_tip = (neutral[:, 2] <= kp[33, 2] + 3.0) | (ao < 0.7)
    return (face & behind_tip & (np.linalg.norm(neutral - ctr, axis=1) < 0.9 * alar)
            & (neutral[:, 1] > kp[33, 1] - 2.0) & ((normals[:, 1] < -0.4) | (ao < 0.9)))


def _tone_zones(model: HRNHeadModel, neutral: np.ndarray, normals: np.ndarray, vlab: np.ndarray) -> dict[str, np.ndarray]:
    """Subject-specific skin anchors and the areas where jaw lighting needs extra care.

    * ear  <- the subject's upper cheek in front of the ear (between eye and nose-tip height, so
              beard and sideburns are mostly excluded; outliers are trimmed later anyway)
    * nose <- the subject's well-photographed nose skin (tip, dorsum, alar sides facing the camera)
    """
    kp = neutral[np.asarray(model.keypoints68)]
    half_w = 0.5 * (abs(kp[0, 0]) + abs(kp[16, 0]))
    eye_y = kp[36:48, 1].mean()
    cheek = (vlab == 1) & (np.abs(neutral[:, 0]) > 0.55 * half_w) & (neutral[:, 1] < eye_y - 8) \
        & (neutral[:, 1] > kp[30, 1])
    alar = float(np.linalg.norm(kp[35] - kp[31]))
    nose = ((vlab == 1) | (vlab == 2)) & (np.linalg.norm(neutral - kp[30], axis=1) < 0.9 * alar) & (normals[:, 2] > 0.6)
    face_height = float(eye_y - kp[8, 1])
    jaw = (neutral[:, 1] < kp[30, 1] + 0.10 * face_height) & ((vlab == 0) | (vlab == 1) | (vlab == 3))
    distance = np.full(len(neutral), np.inf, dtype=np.float32)
    for a, b in zip(kp[1:15], kp[2:16]):
        edge = b - a
        alpha = np.clip((neutral - a) @ edge / max(float(edge @ edge), 1e-6), 0, 1)
        segment_dist = np.linalg.norm(neutral - (a + alpha[:, None] * edge), axis=1)
        distance = np.minimum(distance, segment_dist)
    jaw_border = jaw * np.clip((0.19 * face_height - distance) / (0.13 * face_height), 0, 1)
    chin_front = ((vlab == 1) & (np.abs(neutral[:, 0] - kp[8, 0]) < 0.53 * half_w)
                  & (neutral[:, 1] < kp[57, 1] - 3) & (neutral[:, 1] > kp[8, 1] + 0.08 * face_height)
                  & (normals[:, 2] > 0.55))
    return {"ear": cheek, "nose": nose, "jaw": jaw, "chin_front": chin_front, "jaw_border": jaw_border}


def _ear_vertices(model: HRNHeadModel) -> np.ndarray:
    m = model.mean
    kp = m[np.asarray(model.keypoints68)]
    ear_y, ear_z = 0.5 * (kp[0, 1] + kp[16, 1]), 0.5 * (kp[0, 2] + kp[16, 2])  # top of jaw line = tragus
    half_w = 0.75 * 0.5 * (abs(kp[0, 0]) + abs(kp[16, 0]))
    head = np.arange(model.n_vertices) >= BFM_FACE_VERTS
    return (head & (np.abs(m[:, 0]) > half_w) & (m[:, 1] > ear_y - 56) & (m[:, 1] < ear_y + 26)
            & (np.abs(m[:, 2] - ear_z + 17) < 28))


def _texel_region(r2o: np.ndarray, faces: np.ndarray, vlab: np.ndarray, ras) -> np.ndarray:
    """Per-texel region: 0 head, 1 face skin, 2 eyes/brows/lips/nose core, 3 neck, 4 ears, 5 nose underside."""
    rl = vlab[r2o][faces[ras.tri]]
    S = ras.size
    out = np.zeros((S, S), np.int8)
    out[ras.ys, ras.xs] = rl.max(1)
    return out


def _texel_scalar(r2o: np.ndarray, faces: np.ndarray, values: np.ndarray, ras) -> np.ndarray:
    """Barycentric interpolation of a per-original-vertex scalar into UV texels."""
    vv = values[r2o][faces[ras.tri]].astype(np.float32)
    out = np.zeros((ras.size, ras.size), np.float32)
    out[ras.ys, ras.xs] = (ras.bary * vv).sum(1)
    return out


@functools.lru_cache(maxsize=1)
def _shared_nose_atlas() -> NoseAtlas:
    model = load_hrn_head_model()
    return build_nose_atlas(model.mean, model.faces, model.uvs, model.split_to_orig, model.keypoints68)


def _texture_full_head(model: HRNHeadModel, fit: HeadFitResult, views: list[dict[str, Any]],
                       parsings: list[np.ndarray], texture_size: int,
                       normals: np.ndarray, occlusion: np.ndarray | None
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, FusedTexture]:
    atlas = _shared_nose_atlas()
    r2o = model.split_to_orig[atlas.source_vertices]
    faces, uvs = atlas.faces, atlas.uvs
    vlab = _region_labels(model, fit.neutral, fit.mp_vertex, normals, occlusion)
    # Sample the original layout too, so the skin outside the cut has the same continuous
    # fusion support and can supply the color at the new chart's boundary.
    raster_faces = np.concatenate([faces, model.faces[atlas.nose_faces]])
    new_chart = np.r_[atlas.nose_faces, np.zeros(len(raster_faces) - len(faces), dtype=bool)]
    ras = rasterize_uv(uvs, raster_faces, texture_size)
    zones = {}
    for key, zone in _tone_zones(model, fit.neutral, normals, vlab).items():
        texels = _texel_scalar(r2o, raster_faces, zone, ras)
        zones[key] = texels if key == "jaw_border" else texels > 0.5
    nose_texels = new_chart[ras.tri]
    orig_uv_corners = model.uvs[model.faces[ras.tri[nose_texels]]]
    nose_template_uvs = (ras.bary[nose_texels, :, None] * orig_uv_corners).sum(axis=1)
    nose_cavity = _texel_scalar(r2o, raster_faces, vlab == 5, ras)
    anchor = int(np.argmin([abs(float(v.get("yaw", 0))) for v in views]))
    fused = fuse_texture(
        render_vertices_per_view=[np.asarray(fv.vertices)[r2o] for fv in fit.views],
        faces=faces, uvs=uvs,
        images=[np.asarray(v["rgb"]) for v in views],
        Ks=[fv.K for fv in fit.views], Rs=[fv.R for fv in fit.views], ts=[fv.t for fv in fit.views],
        parsings=parsings, texel_region=_texel_region(r2o, raster_faces, vlab, ras),
        texel_occlusion=None if occlusion is None else 1.0 - _texel_scalar(r2o, raster_faces, occlusion, ras),
        tone_zones=zones, template=model.template_texture, hair_mask=model.hair_mask_uv,
        size=texture_size, anchor=anchor, raster=ras, nose_faces=new_chart,
        nose_template_uvs=nose_template_uvs, nose_cavity=nose_cavity, vertex_ids=r2o, raster_faces=raster_faces,
    )
    # Repaired triangles elsewhere keep their legacy cells. The nose is already textured as a patch.
    regions = vlab[r2o][faces]
    layout = plan_uv_repair(faces, uvs, fit.neutral[r2o], texture_size,
                            cell=max(8, min(16, texture_size // 128)),
                            keep_overlaps=(regions == 4).all(1), sensitive=(regions == 5).all(1),
                            protected=atlas.nose_faces)
    if len(layout.tris):
        fixed_lab = np.full((model.n_vertices, 3), np.nan, np.float32)
        for reg, lab in fused.synth_lab.items():
            fixed_lab[vlab == reg] = lab
        shade = np.where(vlab == 5, SYNTH_SHADE[5], SYNTH_SHADE[4]).astype(np.float32)
        fused.texture = paint_repaired_cells(fused.texture, layout, faces, uvs, r2o, fixed_lab[r2o],
                                             None if occlusion is None else occlusion[r2o], shade[r2o])
    moved = (ras.tri >= len(faces)) | np.isin(ras.tri, layout.tris)
    fused.observed[ras.ys[moved], ras.xs[moved]] = 0
    fused.source_view[ras.ys[moved], ras.xs[moved]] = -1
    fused.texture = pad_texture(fused.texture, layout.faces, layout.uvs)
    return layout.faces, layout.uvs, r2o[layout.src], fused


@_with_full_precision
def build_full_head(
    views: list[dict[str, Any]],
    evidence_points: np.ndarray | None = None,
    evidence_weights: np.ndarray | None = None,
    evidence_landmarks: dict[str, np.ndarray] | None = None,
    texture_size: int = 2048,
    gpu_manager: Any = None,
    parsings: list[np.ndarray] | None = None,
    offset_iters: int = 400,
    evidence_weight: float = 0.05,
    hair_iters: int = 250,
    cheek_jaw_narrowing_pct: float = 0.0,
) -> FullHeadOutput:
    import torch

    from backend.preprocessing.face_parsing import parse_views, release_parser

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    if parsings is None:
        parsings = parse_views(views)
        release_parser()
    timings["parsing"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    init_id, init_exp = hrn_initialisation(views, gpu_manager)
    timings["hrn_net"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    model = load_hrn_head_model()
    fitter = HeadFitter(model)
    fit = fitter.fit(views, parsings, init_id=init_id, init_exp=init_exp,
                     evidence_points=evidence_points, evidence_weights=evidence_weights,
                     evidence_landmarks=evidence_landmarks, offset_iters=offset_iters,
                     evidence_weight=evidence_weight, hair_iters=hair_iters,
                     cheek_jaw_narrowing_pct=cheek_jaw_narrowing_pct)
    del fitter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    timings["fitting"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    normals = _vertex_normals(model, fit.neutral)
    occlusion = _ambient_occlusion(model, fit.neutral, normals)
    faces_r, uvs_r, r2o, fused = _texture_full_head(model, fit, views, parsings, texture_size, normals, occlusion)
    timings["texture"] = time.perf_counter() - t0

    orig_to_render = np.zeros(model.n_vertices, np.int64)
    orig_to_render[model.split_to_orig[::-1]] = np.arange(len(model.split_to_orig))[::-1]
    landmarks = {k: int(orig_to_render[v]) for k, v in fit.landmark_vertices.items()}

    cameras = []
    for v, fv in zip(views, fit.views):
        cameras.append(CameraView(
            view_id=v["view_id"], slot=v["slot"], rgb=v["rgb"], width=int(v["width"]), height=int(v["height"]),
            yaw=float(v["yaw"]), pitch=float(v["pitch"]), roll=float(v["roll"]),
            blur_score=float(v["blur_score"]), landmarks=v["landmarks"], K=fv.K, R=fv.R, t=fv.t,
            reproj_error_px=fv.reproj_px,
        ))
    logger.info("Full-head stage: %s | %s", {k: round(t, 2) for k, t in timings.items()}, " | ".join(fit.log))
    return FullHeadOutput(
        vertices=fit.neutral[r2o].astype(np.float32), faces=faces_r.astype(np.int32),
        uvs=uvs_r.astype(np.float32), texture=fused.texture, observed_mask=fused.observed,
        landmark_indices=landmarks, cameras=cameras, fit=fit, timings=timings,
    )


# --------------------------------------------------------------------------- per-model evidence
def evidence_from_result(result: Any, views: list[dict[str, Any]], parsings: list[np.ndarray] | None
                         ) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, np.ndarray]]:
    """Turn any model's output into weighted face-surface evidence in the model's own frame.

    * Dense point maps (VGGT / DVLT / MapAnything / DA3 / VGGT-Omega) are the most direct
      evidence: we keep only pixels parsed as facial skin or nose and weight by confidence.
    * The model's mesh contributes its facial region (template skulls are never evidence).
    """
    from backend.preprocessing.face_parsing import SKIN_LABELS

    verts = np.asarray(result.vertices, np.float32)
    lm_idx = dict(result.landmark_indices or {})
    landmarks = {k: verts[i] for k, i in lm_idx.items() if 0 <= i < len(verts)}
    if not landmarks and result.landmarks_3d:
        landmarks = {k: np.asarray(v, np.float32) for k, v in result.landmarks_3d.items()}
    pts: list[np.ndarray] = []
    wts: list[np.ndarray] = []

    pm = getattr(result, "point_maps", None)
    if pm is not None and parsings is not None:
        pm = np.asarray(pm, np.float32)
        if pm.ndim == 3:
            pm = pm[None]
        ids = list(getattr(result, "point_map_view_ids", ()) or [v["view_id"] for v in views][: len(pm)])
        conf = getattr(result, "confidence_maps", None)
        by_id = {v["view_id"]: k for k, v in enumerate(views)}
        for j, vid in enumerate(ids[: len(pm)]):
            k = by_id.get(vid)
            if k is None:
                continue
            Hp, Wp = pm[j].shape[:2]
            lab = cv2.resize(parsings[k], (Wp, Hp), interpolation=cv2.INTER_NEAREST)
            m = np.isin(lab, SKIN_LABELS) & np.isfinite(pm[j]).all(-1)
            m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            if m.sum() < 50:
                continue
            c = np.ones(m.sum(), np.float32)
            if conf is not None and len(conf) > j and np.asarray(conf[j]).shape[:2] == (Hp, Wp):
                cj = np.asarray(conf[j], np.float32)[m]
                c = np.clip(cj / max(float(np.percentile(cj, 90)), 1e-6), 0.05, 1.0)
            pts.append(pm[j][m])
            wts.append(c * 1.0)

    # Mesh evidence: the model's raw geometry when available (template-registered copies discard
    # most of the model's shape), facial region only (around eyes/nose/mouth, in front of the ears).
    raw = getattr(result, "raw_geometry", None)
    if raw is not None and len(raw) > 100:
        verts = np.asarray(raw, np.float32)
        verts = verts[np.isfinite(verts).all(1)]
    if landmarks and all(k in landmarks for k in ("nose_tip", "chin", "eye_right_outer", "eye_left_outer")):
        tip, chin = landmarks["nose_tip"], landmarks["chin"]
        eyes = 0.5 * (landmarks["eye_right_outer"] + landmarks["eye_left_outer"])
        centre = (eyes + chin) * 0.5
        span = float(np.linalg.norm(eyes - chin))
        forward = tip - centre
        forward /= max(float(np.linalg.norm(forward)), 1e-6)
        rel = verts - centre
        face = (np.linalg.norm(rel, axis=1) < 0.85 * span) & (rel @ forward > -0.15 * span)
        if face.sum() > 50:
            # Mesh evidence counts less when the model also delivered dense point maps.
            mesh_w = 0.5 if pts else 1.0
            pts.append(verts[face])
            wts.append(np.full(face.sum(), mesh_w, np.float32))
    if not pts:
        return None, None, landmarks
    return np.concatenate(pts), np.concatenate(wts), landmarks


@_with_full_precision
def complete_result_with_full_head(result: Any, views: list[dict[str, Any]], texture_size: int = 2048,
                                   gpu_manager: Any = None, use_evidence: bool = True,
                                   evidence_weight: float = 0.05, hair_iters: int = 250,
                                   offset_iters: int = 400, cheek_jaw_narrowing_pct: float = 0.0) -> Any:
    """Replace a model's partial head with the fitted full head + fused texture (keeps the model's face)."""
    from backend.preprocessing.face_parsing import parse_views, release_parser

    parsings = parse_views(views)
    release_parser()
    ev_pts = ev_w = None
    ev_lms: dict[str, np.ndarray] = {}
    if use_evidence:
        ev_pts, ev_w, ev_lms = evidence_from_result(result, views, parsings)
    out = build_full_head(views, ev_pts, ev_w, ev_lms, texture_size=texture_size,
                          gpu_manager=gpu_manager, parsings=parsings,
                          evidence_weight=evidence_weight, hair_iters=hair_iters,
                          offset_iters=offset_iters, cheek_jaw_narrowing_pct=cheek_jaw_narrowing_pct)
    result.vertices = out.vertices
    result.faces = out.faces
    result.uv_coordinates = out.uvs
    result.uv_faces = out.faces.copy()
    result.texture = out.texture
    result.observed_mask = out.observed_mask
    result.landmark_indices = out.landmark_indices
    result.landmarks_3d = {k: out.vertices[i].tolist() for k, i in out.landmark_indices.items()}
    result.camera_views = out.cameras
    result.camera_intrinsics = [c.K.tolist() for c in out.cameras]
    result.camera_extrinsics = [{"R": c.R.tolist(), "t": c.t.tolist()} for c in out.cameras]
    result.topology_id = "hrn_full_head_37k"
    result.units = "hrn_model"
    result.scale_to_mm = None
    result.full_head_report = {
        "fit_log": out.fit.log,
        "timings_sec": {k: round(v, 2) for k, v in out.timings.items()},
        "evidence_points": int(0 if ev_pts is None else len(ev_pts)),
        "evidence_rmse_mm": None if out.fit.evidence_rmse_mm is None else round(out.fit.evidence_rmse_mm, 3),
        "reprojection_px": [round(c.reproj_error_px, 2) for c in out.cameras],
        "texture_observed_ratio": round(float((out.observed_mask > 0).mean()), 4),
    }
    return result
