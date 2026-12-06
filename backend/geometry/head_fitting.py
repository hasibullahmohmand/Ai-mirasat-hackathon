"""Multi-view analysis-by-synthesis fitting of the HRN full-head 3DMM.

Shared across every reconstruction workflow:
* one identity (80 coeffs) + per-photo expression (64) + per-photo pose + shared focal,
  so expression differences between photos stop corrupting the neutral geometry;
* sparse (iBUG-68) and dense (MediaPipe, frontal-anchored) landmark reprojection;
* occluding-contour terms from FaRL parsing (jaw/cheek outline and nose silhouette);
* optional 3D evidence from the selected AI model (mesh vertices or point maps);
* a Laplacian-regularised per-vertex offset field restricted to the face, which
  captures person-specific nasal detail the 80-dimensional identity space averages away;
* a photo-contour refinement for the shape of the cheeks and jaw.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from backend.geometry.hrn_head_model import BFM_FACE_VERTS, MP_TO_IBUG68, HRNHeadModel
from backend.geometry.lower_face_fit import fit_lower_face_contour, narrow_cheeks_and_jaw
from backend.preprocessing.face_parsing import EAR_LABELS, SKIN_LABELS, L
from backend.preprocessing.landmarks import MP_LANDMARK_IDS

logger = logging.getLogger(__name__)


@dataclass
class FittedView:
    view_id: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    exp: np.ndarray
    vertices: np.ndarray  # posed (expression) vertices in head frame, original topology
    reproj_px: float


@dataclass
class HeadFitResult:
    neutral: np.ndarray                 # (N, 3) mm, original topology, identity + offsets
    id_coeff: np.ndarray
    offsets: np.ndarray
    views: list[FittedView]
    landmark_vertices: dict[str, int]   # named anatomical landmarks -> original vertex index
    mp_vertex: np.ndarray               # (468,) vertex for each MediaPipe landmark (-1 unknown)
    evidence_rmse_mm: float | None = None
    log: list[str] = field(default_factory=list)


def _rodrigues(r: torch.Tensor) -> torch.Tensor:
    theta = torch.sqrt((r * r).sum() + 1e-12)
    k = r / theta
    Kx = torch.zeros(3, 3, device=r.device, dtype=r.dtype)
    Kx[0, 1], Kx[0, 2], Kx[1, 0] = -k[2], k[1], k[2]
    Kx[1, 2], Kx[2, 0], Kx[2, 1] = -k[0], -k[1], k[0]
    eye = torch.eye(3, device=r.device, dtype=r.dtype)
    return eye + torch.sin(theta) * Kx + (1 - torch.cos(theta)) * (Kx @ Kx)


def _vertex_normals(v: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    tri = v[faces]
    fn = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1)
    n = torch.zeros_like(v)
    for k in range(3):
        n.index_add_(0, faces[:, k], fn)
    return F.normalize(n, dim=1)


def _uniform_laplacian(faces: np.ndarray, n: int, device: torch.device) -> torch.Tensor:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(np.concatenate([e, e[:, ::-1]]), axis=1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=n).astype(np.float32)
    vals = -1.0 / np.maximum(deg[e[:, 0]], 1.0)
    idx = np.concatenate([e.T, np.stack([np.arange(n)] * 2)], axis=1)
    vals = np.concatenate([vals, np.ones(n, np.float32)])
    return torch.sparse_coo_tensor(torch.from_numpy(idx), torch.from_numpy(vals), (n, n)).coalesce().to(device)


def _nearest(a: torch.Tensor, b: torch.Tensor, chunk: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked nearest neighbour of each row of `a` in `b` (distance, index)."""
    ds, ids = [], []
    for s in range(0, len(a), chunk):
        dd = torch.cdist(a[s:s + chunk], b)
        m = dd.min(1)
        ds.append(m.values)
        ids.append(m.indices)
    return torch.cat(ds), torch.cat(ids)


def _default_focal(width: int, height: int) -> float:
    # Clinical portraits and head-cropped photos have ~55-85 mm full-frame equivalent framing
    # (initializing at 26 mm wide-angle inflates 3D cheeks and jaw to compensate for perspective).
    return 60.0 / 43.27 * math.hypot(width, height)


def _contour_dt(labels: np.ndarray, kind: str, scale: float) -> np.ndarray | None:
    """Distance (in pixels at `scale`) to occluding-contour pixels of a parsed region."""
    lab = cv2.resize(labels, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if kind == "face":
        region = np.isin(lab, SKIN_LABELS)
        outside = np.isin(lab, [L["background"], L["neck"], L["cloth"]])
    else:  # nose
        region = lab == L["nose"]
        outside = ~region
    if region.sum() < 50:
        return None
    k = np.ones((3, 3), np.uint8)
    boundary = region & cv2.dilate(outside.astype(np.uint8), k).astype(bool)
    if kind == "face":
        # The hairline is not a geometric silhouette; ignore boundary next to hair.
        near_hair = cv2.dilate((lab == L["hair"]).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        boundary &= ~near_hair
    if boundary.sum() < 20:
        return None
    return cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)


class HeadFitter:
    def __init__(self, model: HRNHeadModel, device: torch.device | None = None):
        self.m = model
        self.dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        d = self.dev
        self.mean = torch.from_numpy(model.mean).to(d)
        self.id_b = torch.from_numpy(model.id_base).to(d).view(-1, 3, 80)
        self.exp_b = torch.from_numpy(model.exp_base).to(d).view(-1, 3, 64)
        faces = model.split_to_orig[model.faces]  # back to original topology
        self.faces_np = faces.astype(np.int64)
        self.faces = torch.from_numpy(self.faces_np).to(d)
        self.faces_i32 = self.faces.int().contiguous()
        self.lap = _uniform_laplacian(self.faces_np, model.n_vertices, d)
        self.kp = torch.from_numpy(model.keypoints68).to(d)
        # Face-region weight for free-form offsets: strongest on the BFM face, fading out.
        w = np.zeros(model.n_vertices, np.float32)
        w[:BFM_FACE_VERTS] = 1.0
        self.offset_mask = torch.from_numpy(w).to(d)

    # ------------------------------------------------------------------ geometry
    def neutral(self, id_c: torch.Tensor, offsets: torch.Tensor | None = None) -> torch.Tensor:
        v = self.mean + torch.einsum("nck,k->nc", self.id_b, id_c)
        if offsets is not None:
            v = v + offsets * self.offset_mask[:, None]
        return v

    def posed(self, neutral: torch.Tensor, exp_c: torch.Tensor) -> torch.Tensor:
        return neutral + torch.einsum("nck,k->nc", self.exp_b, exp_c)

    @staticmethod
    def project(v: torch.Tensor, R: torch.Tensor, t: torch.Tensor, f: torch.Tensor, c: torch.Tensor):
        x = v @ R.T + t
        z = x[:, 2:3].clamp(min=1.0)
        return x[:, :2] / z * f + c, x

    # ------------------------------------------------------------------ main
    def fit(
        self,
        views: list[dict[str, Any]],
        parsings: list[np.ndarray] | None = None,
        init_id: np.ndarray | None = None,
        init_exp: list[np.ndarray] | None = None,
        evidence_points: np.ndarray | None = None,
        evidence_weights: np.ndarray | None = None,
        evidence_landmarks: dict[str, np.ndarray] | None = None,
        offset_iters: int = 400,
        hair_iters: int = 250,
        evidence_weight: float = 0.05,
        cheek_jaw_narrowing_pct: float = 0.0,
    ) -> HeadFitResult:
        d = self.dev
        nv = len(views)
        log: list[str] = []
        lm_px = [np.asarray(v["landmarks"].landmarks_px[:468, :2], np.float32) for v in views]
        sizes = [(int(v["width"]), int(v["height"])) for v in views]
        iod = []
        for p in lm_px:
            iod.append(float(np.linalg.norm(p[33] - p[263])) + 1e-3)
        iod_t = torch.tensor(iod, device=d)

        # ---------------- init pose with PnP of the mean head's keypoints
        mean_np = self.m.mean
        kp3 = mean_np[self.m.keypoints68]
        f0 = float(np.median([_default_focal(w, h) for w, h in sizes]))
        rvecs, tvecs = [], []
        for p, (w, h) in zip(lm_px, sizes):
            K = np.array([[f0, 0, w / 2], [0, f0, h / 2], [0, 0, 1]], np.float64)
            pts2 = p[MP_TO_IBUG68][17:].astype(np.float64)
            ok, rv, tv = cv2.solvePnP(kp3[17:].astype(np.float64), pts2, K, None, flags=cv2.SOLVEPNP_EPNP)
            if ok:
                ok, rv, tv = cv2.solvePnP(kp3[17:].astype(np.float64), pts2, K, None, rv, tv, True,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
            Rm, _ = cv2.Rodrigues(rv)
            if np.linalg.det(Rm) < 0 or tv[2] < 0:
                rv = cv2.Rodrigues(np.diag([1.0, -1.0, -1.0]))[0]
                tv = np.array([[0.0], [0.0], [f0 * 0.15]])
            rvecs.append(rv.reshape(3))
            tvecs.append(tv.reshape(3))

        id_c = torch.tensor(init_id if init_id is not None else np.zeros(80), dtype=torch.float32, device=d)
        id_c.requires_grad_(True)
        exp_init = np.stack(init_exp) if init_exp is not None else np.zeros((nv, 64))
        exp_c = torch.tensor(exp_init, dtype=torch.float32, device=d).requires_grad_(True)
        rv = torch.tensor(np.stack(rvecs), dtype=torch.float32, device=d).requires_grad_(True)
        tv = torch.tensor(np.stack(tvecs), dtype=torch.float32, device=d).requires_grad_(True)
        log_f = torch.zeros((), device=d, requires_grad=True)
        centers = torch.tensor([[w / 2, h / 2] for w, h in sizes], dtype=torch.float32, device=d)
        f_base = torch.tensor(f0, device=d)
        offsets = torch.zeros_like(self.mean, requires_grad=True)
        # Model evidence acts only through this smooth per-vertex displacement along the frontal
        # viewing ray: it can refine depth (nose projection, cheek depth) but cannot change the
        # face's width or identity, which the photographs determine.
        depth_field = torch.zeros(len(self.mean), device=d, requires_grad=True)

        targets68 = torch.tensor(np.stack([p[MP_TO_IBUG68] for p in lm_px]), device=d)
        w68 = torch.ones(68, device=d)
        w68[:17] = 0.35

        # ---------------- contour distance maps
        dt_maps: list[dict[str, tuple[torch.Tensor, float]]] = []
        if parsings is not None:
            for lab, (w, h) in zip(parsings, sizes):
                sc = min(1.0, 1024.0 / max(w, h))
                maps = {}
                for kind in ("face", "nose"):
                    dt = _contour_dt(lab, kind, sc)
                    if dt is not None:
                        maps[kind] = (torch.from_numpy(dt).to(d)[None, None], sc)
                dt_maps.append(maps)
        nose_region = self._nose_region_mask()

        # Face-mask silhouette targets for the differentiable rasterizer (HRN-style dice loss).
        from backend.geometry import nvdr

        mask_targets: list[dict[str, Any] | None] = []
        use_mask = parsings is not None and nvdr.available()
        MRES = 320
        if use_mask:
            face_attr = torch.zeros(self.m.n_vertices, 1, device=d)
            face_attr[:BFM_FACE_VERTS] = 1.0
            for lab, p in zip(parsings, lm_px):
                x1, y1 = p.min(0)
                x2, y2 = p.max(0)
                size = 1.6 * max(x2 - x1, y2 - y1)
                x0, y0 = 0.5 * (x1 + x2) - size / 2, 0.5 * (y1 + y2) - size / 2
                sc = MRES / size
                M = np.array([[sc, 0, -x0 * sc], [0, sc, -y0 * sc]], np.float32)
                crop = cv2.warpAffine(lab, M, (MRES, MRES), flags=cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=int(L["background"]))
                target = np.isin(crop, SKIN_LABELS).astype(np.float32)
                ignore = np.isin(crop, [L["hair"], L["eyeglasses"], L["hat"]])
                mask_targets.append({
                    "x0": float(x0), "y0": float(y0), "sc": float(sc),
                    "target": torch.from_numpy(target).to(d),
                    "weight": torch.from_numpy((~ignore).astype(np.float32)).to(d),
                })

        # ---------------- evidence (model-specific 3D geometry) in its own frame
        ev_pts = ev_w = None
        if evidence_points is not None and len(evidence_points) > 50:
            ev_pts = torch.tensor(evidence_points, dtype=torch.float32, device=d)
            ev_w = torch.tensor(evidence_weights if evidence_weights is not None else np.ones(len(evidence_points)),
                                dtype=torch.float32, device=d)
        ev_sim = None  # (log_s, rvec, t, log_sz) mapping evidence frame -> head frame
        # Feed-forward 3D models are least reliable in depth (point maps come out flattened or
        # stretched along the camera ray). Evidence therefore gets its own depth scale along the
        # frontal viewing axis and may only constrain depth on camera-facing surfaces; width and
        # silhouette stay governed by the photos (landmarks, contours, mask).
        ev_axis = ev_centre = None

        def ev_transform(pts: torch.Tensor) -> torch.Tensor:
            pe = torch.exp(ev_sim[0]) * (pts @ _rodrigues(ev_sim[1]).T) + ev_sim[2]
            if ev_axis is not None:
                along = (pe - ev_centre) @ ev_axis
                pe = pe + (torch.exp(ev_sim[3].clamp(-0.5, 0.5)) - 1.0) * along[:, None] * ev_axis
            return pe
        nn_cache: dict[str, Any] = {}
        if ev_pts is not None and len(ev_pts) > 12000:
            sel = torch.randperm(len(ev_pts), generator=torch.Generator().manual_seed(0))[:12000].to(d)
            ev_pts, ev_w = ev_pts[sel], ev_w[sel]

        mp_vertex = torch.full((468,), -1, dtype=torch.long, device=d)
        state = dict(dense=False, contour=False, evidence=False, offsets=False, depth=False)

        def geometry() -> torch.Tensor:
            v = self.neutral(id_c, offsets if state["offsets"] else None)
            if state["depth"]:
                v = v + (depth_field * self.offset_mask)[:, None] * ev_axis
            return v

        def cams(i):
            R = _rodrigues(rv[i])
            f = f_base * torch.exp(log_f)
            return R, tv[i], f, centers[i]

        def view_visibility(i, verts):
            R, t, _, _ = cams(i)
            n = _vertex_normals(verts, self.faces)
            x = verts @ R.T + t
            ray = -F.normalize(x, dim=1)
            return (n @ R.T * ray).sum(1)  # cos between normal and direction to camera

        def total_loss(it_frac: float):
            neutral = geometry()
            loss = torch.zeros((), device=d)
            terms = {}
            for i in range(nv):
                verts = self.posed(neutral, exp_c[i])
                R, t, f, c = cams(i)
                with torch.no_grad():
                    vis = view_visibility(i, verts)
                proj, xcam = self.project(verts, R, t, f, c)
                # sparse 68
                p68 = proj[self.kp]
                v68 = (vis[self.kp] / 0.25).clamp(0, 1)
                r = ((p68 - targets68[i]) / iod_t[i]).pow(2).sum(1)
                l68 = (w68 * v68 * r).sum() / (w68 * v68).sum().clamp(min=1)
                loss = loss + l68
                terms["lmk68"] = terms.get("lmk68", 0) + float(l68)
                # dense MediaPipe
                if state["dense"]:
                    ok = mp_vertex >= 0
                    idx = mp_vertex[ok]
                    tgt = torch.from_numpy(lm_px[i]).to(d)[ok]
                    vw = (vis[idx] / 0.3).clamp(0, 1)
                    rd = ((proj[idx] - tgt) / iod_t[i]).pow(2).sum(1)
                    ld = (vw * F.smooth_l1_loss(rd, torch.zeros_like(rd), reduction="none", beta=0.01)).sum() / vw.sum().clamp(min=1)
                    loss = loss + 1.5 * ld
                    terms["dense"] = terms.get("dense", 0) + float(ld)
                # face-mask silhouette via nvdiffrast (antialiased, differentiable)
                if state["contour"] and use_mask:
                    mt = mask_targets[i]
                    Kc = torch.stack([
                        torch.stack([f * mt["sc"], torch.zeros((), device=d), (c[0] - mt["x0"]) * mt["sc"]]),
                        torch.stack([torch.zeros((), device=d), f * mt["sc"], (c[1] - mt["y0"]) * mt["sc"]]),
                        torch.tensor([0.0, 0.0, 1.0], device=d),
                    ])
                    img, _, _ = nvdr.render_attr(xcam.contiguous(), self.faces_i32, Kc, MRES, MRES,
                                                 face_attr, (MRES, MRES))
                    pred = img[..., 0].clamp(0, 1)
                    wgt_m, tgt = mt["weight"], mt["target"]
                    inter = (pred * tgt * wgt_m).sum()
                    dice = 1 - 2 * inter / ((pred * wgt_m).sum() + (tgt * wgt_m).sum() + 1e-6)
                    loss = loss + 0.6 * dice
                    terms["mask_dice"] = terms.get("mask_dice", 0) + float(dice)
                # occluding contours
                if state["contour"] and dt_maps and dt_maps[i]:
                    sil = vis.abs() < 0.18
                    for kind, (dt, sc) in dt_maps[i].items():
                        if kind == "face":
                            sel = sil & self._lower_face_mask & (xcam[:, 2] > 0)
                            wgt = 0.25 if use_mask else 0.6
                        else:
                            if abs(views[i].get("yaw", 0.0)) < 15:
                                continue
                            sel = sil & nose_region
                            wgt = 0.8
                        if sel.sum() < 8:
                            continue
                        pp = proj[sel] * sc
                        H, W = dt.shape[-2:]
                        g = torch.stack([pp[:, 0] / (W - 1) * 2 - 1, pp[:, 1] / (H - 1) * 2 - 1], 1)[None, None]
                        dist = F.grid_sample(dt, g, align_corners=True, padding_mode="border")[0, 0, 0]
                        dist = dist / (iod_t[i] * sc)
                        lc = (dist.clamp(max=0.35) ** 2).mean()
                        loss = loss + wgt * lc
                        terms["contour_" + kind] = terms.get("contour_" + kind, 0) + float(lc)
            # regularisers
            loss = loss + 4e-5 * (id_c ** 2).sum() + 2e-5 * (exp_c ** 2).sum() / nv
            loss = loss + 3e-4 * log_f ** 2
            if state["evidence"] and ev_pts is not None and ev_sim is not None:
                pe = ev_transform(ev_pts)
                face_v = neutral[:BFM_FACE_VERTS]
                if nn_cache.get("it", 0) % 15 == 0 or "idx" not in nn_cache:
                    with torch.no_grad():
                        nn_cache["idx"] = _nearest(pe.detach(), face_v.detach())[1]
                nn_cache["it"] = nn_cache.get("it", 0) + 1
                nn_idx = nn_cache["idx"]
                with torch.no_grad():
                    nrm = _vertex_normals(neutral, self.faces)[:BFM_FACE_VERTS][nn_idx]
                    # 0 on side-facing surfaces (they decide width), 1 where the surface faces the camera
                    facing = (((nrm @ ev_axis).abs() - 0.35) / 0.4).clamp(0, 1)
                    wf = ev_w * facing
                r = ((pe - face_v[nn_idx]) * nrm).sum(1)  # point-to-plane (depth-like) residual
                le = (wf * F.smooth_l1_loss(r, torch.zeros_like(r), reduction="none", beta=1.5)).sum() / wf.sum().clamp(min=1e-6)
                loss = loss + evidence_weight * le
                terms["evidence_mm"] = float(r.abs()[wf > 0.5].median()) if bool((wf > 0.5).any()) else 0.0
                terms["ev_depth_scale"] = float(torch.exp(ev_sim[3].clamp(-0.5, 0.5)))
            if state["depth"]:
                lapd = torch.sparse.mm(self.lap, depth_field[:, None])
                loss = loss + 4.0 * (lapd ** 2).sum(1).mean() * 50 + 2e-4 * (depth_field ** 2).mean()
            if state["offsets"]:
                lap = torch.sparse.mm(self.lap, offsets)
                loss = loss + 4.0 * (lap ** 2).sum(1).mean() * 50 + 2e-4 * (offsets ** 2).sum(1).mean()
            return loss, terms

        def run(params, iters, lr, tag):
            opt = torch.optim.Adam(params, lr=lr)
            terms = {}
            for k in range(iters):
                opt.zero_grad(set_to_none=True)
                loss, terms = total_loss(k / max(1, iters))
                loss.backward()
                opt.step()
            log.append(f"{tag}: " + ", ".join(f"{a}={b:.4g}" for a, b in terms.items()))
            logger.info(log[-1])

        # Stage 1: rigid + focal, then identity/expression on sparse landmarks
        run([rv, tv, log_f], 150, 0.01, "pose")
        run([rv, tv, log_f, id_c, exp_c], 300, 0.01, "shape68")

        # Stage 2: frontal-anchored dense MediaPipe correspondences
        with torch.no_grad():
            anchor = int(np.argmin([abs(float(v.get("yaw", 0))) + 0.5 * abs(float(v.get("pitch", 0))) for v in views]))
            neutral = self.neutral(id_c)
            verts = self.posed(neutral, exp_c[anchor])
            vis = view_visibility(anchor, verts)
            R, t, f, c = cams(anchor)
            proj, _ = self.project(verts, R, t, f, c)
            cand = torch.nonzero((vis > 0.25) & (torch.arange(len(vis), device=d) < BFM_FACE_VERTS)).squeeze(1)
            tgt = torch.from_numpy(lm_px[anchor]).to(d)
            dist = torch.cdist(tgt, proj[cand])
            best = dist.min(1)
            good = best.values < 0.04 * iod[anchor]
            mp_vertex[good] = cand[best.indices[good]]
        state["dense"] = True
        state["contour"] = parsings is not None
        run([rv, tv, log_f, id_c, exp_c], 300, 0.006, "dense+contour")

        # Stage 3: align model evidence (similarity) and fit to it
        ev_rmse = None
        if ev_pts is not None and evidence_landmarks:
            named = self._named_from_mp(mp_vertex)
            neutral = self.neutral(id_c).detach().cpu().numpy()
            src = [evidence_landmarks[k] for k in named if k in evidence_landmarks]
            dst = [neutral[named[k]] for k in named if k in evidence_landmarks]
            if len(src) >= 6:
                from backend.reconstruction.adapters._gpu_utils import umeyama_similarity
                s, Rm, tt = umeyama_similarity(np.asarray(src), np.asarray(dst))
                ev_sim = [torch.tensor(math.log(s), device=d, requires_grad=True),
                          torch.tensor(cv2.Rodrigues(Rm)[0].reshape(3), dtype=torch.float32, device=d, requires_grad=True),
                          torch.tensor(tt, dtype=torch.float32, device=d, requires_grad=True),
                          torch.zeros((), device=d, requires_grad=True)]  # log depth scale
                with torch.no_grad():
                    # frontal camera's optical axis expressed in the head frame
                    ev_axis = F.normalize(_rodrigues(rv[anchor]).T @ torch.tensor([0.0, 0.0, 1.0], device=d), dim=0)
                    ev_centre = self.neutral(id_c)[:BFM_FACE_VERTS].mean(0)
                # Keep only evidence near the face surface after alignment (drops background/hair points).
                with torch.no_grad():
                    pe = ev_transform(ev_pts)
                    dmin = _nearest(pe, self.neutral(id_c)[:BFM_FACE_VERTS])[0]
                    keep = dmin < 12.0
                    ev_pts, ev_w = ev_pts[keep], ev_w[keep]
                if len(ev_pts) > 50:
                    state["evidence"] = True
                    run([ev_sim[1], ev_sim[2], ev_sim[0], ev_sim[3]], 100, 0.003, "evidence-align")
                    state["depth"] = True
                    run([depth_field], 300, 0.05, "evidence-depth")
                    state["evidence"] = False  # later stages are photo-driven only

        # Stage 4: free-form face offsets (nose detail)
        if offset_iters > 0:
            state["offsets"] = True
            run([offsets, exp_c, rv, tv], offset_iters, 0.05, "offsets")

        with torch.no_grad():
            neutral_t = geometry()
        hair_offsets = None
        if use_mask and hair_iters > 0:
            hair_offsets = self._fit_hair(neutral_t, exp_c.detach(), [tuple(x.detach() for x in cams(i)) for i in range(nv)],
                                          parsings, lm_px, hair_iters, log)
        with torch.no_grad():
            if hair_offsets is not None:
                neutral_t = neutral_t + hair_offsets
            out_views = []
            for i, v in enumerate(views):
                verts = self.posed(neutral_t, exp_c[i])
                R, t, f, c = cams(i)
                proj, _ = self.project(verts, R, t, f, c)
                err = float((proj[self.kp[17:]] - targets68[i][17:]).norm(dim=1).mean())
                K = np.array([[float(f), 0, float(c[0])], [0, float(f), float(c[1])], [0, 0, 1]], np.float64)
                out_views.append(FittedView(
                    view_id=v["view_id"], K=K, R=R.cpu().numpy().astype(np.float64),
                    t=t.cpu().numpy().astype(np.float64), exp=exp_c[i].cpu().numpy(),
                    vertices=verts.cpu().numpy(), reproj_px=err,
                ))
            if state["depth"]:
                pe = ev_transform(ev_pts)
                ev_rmse = float(_nearest(pe, neutral_t[:BFM_FACE_VERTS])[0].pow(2).mean().sqrt())
            neutral_np = neutral_t.cpu().numpy()
        offsets_np = offsets.detach().cpu().numpy()
        displacement = None
        if use_mask:
            contour_fit = fit_lower_face_contour(self.m, neutral_np, out_views, views, parsings)
            if contour_fit is not None:
                displacement = contour_fit.displacement
                message = (f"cheek/jaw contour: {contour_fit.error_before:.3f} → {contour_fit.error_after:.3f} "
                           f"eye-width units across {contour_fit.view_count} views")
                log.append(message)
                logger.info(message)
        if cheek_jaw_narrowing_pct > 0:
            fitted = neutral_np if displacement is None else neutral_np + displacement
            narrowing = narrow_cheeks_and_jaw(self.m, fitted, cheek_jaw_narrowing_pct)
            displacement = narrowing if displacement is None else displacement + narrowing
            message = (f"cheek/jaw narrowing: {cheek_jaw_narrowing_pct:g}% requested, "
                       f"max lateral shift {np.max(np.abs(narrowing[:, 0])):.1f} mm")
            log.append(message)
            logger.info(message)
        if displacement is not None:
            neutral_np += displacement
            offsets_np += displacement
            for view in out_views:
                view.vertices += displacement
        named = self._named_from_mp(mp_vertex)
        named = self._refine_named(named, neutral_np)
        log.append(f"focal={float(f_base*torch.exp(log_f)):.0f}px, reproj68={[round(v.reproj_px,1) for v in out_views]}")
        return HeadFitResult(
            neutral=neutral_np, id_coeff=id_c.detach().cpu().numpy(), offsets=offsets_np,
            views=out_views, landmark_vertices=named, mp_vertex=mp_vertex.cpu().numpy(),
            evidence_rmse_mm=ev_rmse, log=log,
        )

    # ------------------------------------------------------------------ hair volume
    def _fit_hair(self, neutral: torch.Tensor, exp_c: torch.Tensor, cam_list: list, parsings: list[np.ndarray],
                  lm_px: list[np.ndarray], iters: int, log: list[str]) -> torch.Tensor:
        """Inflate the scalp along its normals so the head silhouette matches parsed hair+head masks.

        The offset is non-negative, smooth (Laplacian) and restricted to the cranium above the ears,
        so the face, ears and neck keep their fitted geometry. It is estimated geometry.
        """
        from backend.geometry import nvdr

        d = self.dev
        RES = 384
        mean = self.mean
        brow_y = float(mean[self.kp[17:27], 1].mean())
        y = neutral[:, 1]
        w = ((y - brow_y + 5.0) / 25.0).clamp(0, 1)
        w = w * w * (3 - 2 * w)
        w[:BFM_FACE_VERTS] = 0.0
        normals = _vertex_normals(neutral, self.faces).detach()
        h = torch.full((self.m.n_vertices,), 2.0, device=d, requires_grad=True)
        ones = torch.ones(self.m.n_vertices, 1, device=d)
        targets = []
        for lab, p in zip(parsings, lm_px):
            x1, y1 = p.min(0)
            x2, y2 = p.max(0)
            size = 2.6 * max(x2 - x1, y2 - y1)
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2) - 0.25 * (y2 - y1)
            x0, y0 = cx - size / 2, cy - size / 2
            sc = RES / size
            M = np.array([[sc, 0, -x0 * sc], [0, sc, -y0 * sc]], np.float32)
            crop = cv2.warpAffine(lab, M, (RES, RES), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=int(L["background"]))
            tgt = np.isin(crop, SKIN_LABELS + EAR_LABELS + [L["hair"], L["hat"]]).astype(np.float32)
            ign = np.isin(crop, [L["neck"], L["cloth"], L["necklace"]])
            # Rows below the chin belong to neck/clothing; only the cranium outline matters here.
            chin_row = int((p[152, 1] - y0) * sc)
            ign[max(0, chin_row):] = True
            targets.append((x0, y0, sc, torch.from_numpy(tgt).to(d), torch.from_numpy((~ign).astype(np.float32)).to(d)))
        opt = torch.optim.Adam([h], lr=0.4)
        dice_v = 0.0
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            hv = h.clamp(0, 40) * w
            base = neutral + hv[:, None] * normals
            loss = torch.zeros((), device=d)
            dice_v = 0.0
            for i, (x0, y0, sc, tgt, wgt) in enumerate(targets):
                R, t, f, c = cam_list[i]
                verts = self.posed(base, exp_c[i])
                xc = (verts @ R.T + t).contiguous()
                Kc = torch.stack([
                    torch.stack([f * sc, torch.zeros((), device=d), (c[0] - x0) * sc]),
                    torch.stack([torch.zeros((), device=d), f * sc, (c[1] - y0) * sc]),
                    torch.tensor([0.0, 0.0, 1.0], device=d),
                ]).detach()
                img, _, _ = nvdr.render_attr(xc, self.faces_i32, Kc, RES, RES, ones, (RES, RES))
                pred = img[..., 0].clamp(0, 1)
                inter = (pred * tgt * wgt).sum()
                dice = 1 - 2 * inter / ((pred * wgt).sum() + (tgt * wgt).sum() + 1e-6)
                loss = loss + dice
                dice_v += float(dice)
            lap = torch.sparse.mm(self.lap, h[:, None])[:, 0]
            loss = loss / len(targets) + 2e-3 * (lap ** 2).sum() / max(1.0, float(w.sum())) * 50 + 1e-5 * (h ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            hv = h.clamp(0, 40) * w
            log.append(f"hair: dice={dice_v / len(targets):.4f}, max_volume_mm={float(hv.max()):.1f}, "
                       f"mean_volume_mm={float(hv[w > 0.5].mean()) if (w > 0.5).any() else 0:.1f}")
            return hv[:, None] * normals

    # ------------------------------------------------------------------ helpers
    @property
    def _lower_face_mask(self) -> torch.Tensor:
        if not hasattr(self, "_lfm"):
            m = torch.zeros(self.m.n_vertices, dtype=torch.bool, device=self.dev)
            mean = self.mean
            eye_y = float(mean[self.kp[36:48], 1].mean())
            m[:BFM_FACE_VERTS] = mean[:BFM_FACE_VERTS, 1] < eye_y
            self._lfm = m
        return self._lfm

    def _nose_region_mask(self) -> torch.Tensor:
        mean = self.mean
        tip = mean[self.kp[30]]
        root = mean[self.kp[27]]
        d = (mean - tip).norm(dim=1)
        m = (d < 0.9 * float((root - tip).norm())) & (mean[:, 2] > float(mean[self.kp[31:36], 2].min()) - 5)
        m[BFM_FACE_VERTS:] = False
        return m

    def _named_from_mp(self, mp_vertex: torch.Tensor) -> dict[str, int]:
        """Anatomical anchors: semantic 3DMM keypoints (identical vertices for every subject)
        for eyes/nose/mouth; MediaPipe correspondences only for forehead/glabella/cheeks."""
        mpv = mp_vertex.cpu().numpy() if torch.is_tensor(mp_vertex) else mp_vertex
        kp = self.m.keypoints68
        named = {
            "nasion": kp[27], "dorsum_upper": kp[28], "dorsum_mid": kp[29], "nose_tip": kp[30],
            "subnasale": kp[33], "alar_right": kp[31], "alar_left": kp[35],
            "nostril_right": kp[32], "nostril_left": kp[34],
            "eye_right_outer": kp[36], "eye_right_inner": kp[39], "eye_left_inner": kp[42],
            "eye_left_outer": kp[45], "mouth_right": kp[48], "mouth_left": kp[54],
            "upper_lip": kp[51], "lower_lip": kp[57], "chin": kp[8],
            "cheek_right": kp[2], "cheek_left": kp[14],
        }
        named = {k: int(v) for k, v in named.items()}
        for name in ("glabella", "forehead_top"):
            mp_i = MP_LANDMARK_IDS[name]
            named[name] = int(mpv[mp_i]) if mp_i < len(mpv) and mpv[mp_i] >= 0 else int(kp[27])
        return named

    def _refine_named(self, named: dict[str, int], verts: np.ndarray) -> dict[str, int]:
        """Derive the remaining nasal anchors geometrically on the fitted surface."""
        face_idx = np.arange(BFM_FACE_VERTS)
        face = verts[:BFM_FACE_VERTS]
        mid_x = 0.5 * (face[named["eye_right_inner"], 0] + face[named["eye_left_inner"], 0])

        def surface_point(target: np.ndarray, radius: float = 4.0, lateral: float | None = None) -> int:
            d = np.linalg.norm(face[:, :2] - target[None, :2], axis=1)
            cand = face_idx[d < radius]
            if len(cand) == 0:
                return int(np.argmin(np.linalg.norm(face - target, axis=1)))
            return int(cand[np.argmax(face[cand, 2])])  # front-most surface point under target

        tip0 = face[named["nose_tip"]]
        near = np.flatnonzero(np.linalg.norm(face - tip0, axis=1) < 8.0)
        named["nose_tip"] = int(near[np.argmax(face[near, 2])])  # pronasale = most anterior point
        tip, nasion, sn = face[named["nose_tip"]], face[named["nasion"]], face[named["subnasale"]]
        for name, frac in (("dorsum_upper", 0.33), ("dorsum_mid", 0.6), ("supratip", 0.82)):
            p = nasion + frac * (tip - nasion)
            p[0] = mid_x
            named[name] = surface_point(p, 3.0)
        col = 0.5 * (tip + sn)
        col[0] = mid_x
        # Columella: lowest-front midline point between tip and subnasale.
        d = np.linalg.norm(face - col, axis=1)
        cand = np.flatnonzero((d < 6.0) & (np.abs(face[:, 0] - mid_x) < 2.0))
        named["columella_mid"] = int(cand[np.argmin(face[cand, 1] - 0.3 * face[cand, 2])]) if len(cand) else int(np.argmin(d))
        du = face[named["dorsum_upper"]]
        half = 0.25 * np.linalg.norm(face[named["alar_left"]] - face[named["alar_right"]])
        for side, sgn in (("bridge_right", -1.0), ("bridge_left", 1.0)):
            p = du.copy()
            p[0] = mid_x + sgn * max(half, 5.0)
            named[side] = surface_point(p, 3.0)
        named["glabella"] = surface_point(np.array([mid_x, face[named["glabella"], 1], 0.0]), 3.0)
        return named
