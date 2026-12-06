"""Expression-aware, parsing-gated multi-view texture fusion with multi-band blending.

Why this replaces plain weighted averaging:
* every photo is projected through *its own* posed mesh (per-photo expression + camera),
  so eyelid/lip differences between photos no longer create double contours;
* samples are rejected when the photo pixel is background/clothing (FaRL parsing),
  occluded (z-buffer), grazing, or too close to a silhouette;
* weights are sharpened toward the best view, with frontal preference for the eyes,
  brows and lips; low frequencies are blended widely and high frequencies
  narrowly (Burt-Adelson multi-band), which removes seams without ghosting;
* unseen regions use the HRN full-head skin template, colour-matched in LAB to the
  subject, with hair colour taken from parsed hair pixels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from backend.preprocessing.face_parsing import EAR_LABELS, SKIN_LABELS, L

logger = logging.getLogger(__name__)

REJECT_LABELS = [L["background"], L["cloth"], L["hat"], L["eyeglasses"], L["necklace"]]


@dataclass
class UVRaster:
    ys: np.ndarray
    xs: np.ndarray
    tri: np.ndarray
    bary: np.ndarray  # (M, 3)
    size: int


@dataclass
class FusedTexture:
    texture: np.ndarray        # (S, S, 3) uint8
    observed: np.ndarray       # (S, S) uint8: 255 photographed, 0 estimated
    source_view: np.ndarray    # (S, S) int8 dominant photo per texel (-1 estimated)
    coverage: float
    synth_lab: dict = field(default_factory=dict)  # region id -> LAB tone of synthesised skin


def rasterize_uv(uvs: np.ndarray, faces: np.ndarray, size: int) -> UVRaster:
    S = int(size)
    P = np.stack([uvs[:, 0] * S - 0.5, (1.0 - uvs[:, 1]) * S - 0.5], 1)
    ids = np.zeros((S, S), np.int32)
    Pi = np.round(P * 4).astype(np.int32)
    for t in range(len(faces)):
        cv2.fillConvexPoly(ids, Pi[faces[t]], t + 1, shift=2)
    # Conservative 1-px dilation so bilinear lookups at island borders stay inside.
    grown = cv2.dilate(ids.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
    ids = np.where(ids > 0, ids, grown)
    ys, xs = np.nonzero(ids)
    tri = ids[ys, xs] - 1
    a, b, c = P[faces[tri, 0]], P[faces[tri, 1]], P[faces[tri, 2]]
    q = np.stack([xs, ys], 1).astype(np.float64)
    v0, v1, v2 = b - a, c - a, q - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    w1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    w2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    W = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1)
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    return UVRaster(ys, xs, tri, W.astype(np.float32), S)


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def _sample(img: np.ndarray, u: np.ndarray, v: np.ndarray, interp=cv2.INTER_LINEAR) -> np.ndarray:
    out = []
    for s in range(0, len(u), 30000):
        out.append(cv2.remap(img, u[s:s + 30000].astype(np.float32).reshape(-1, 1),
                             v[s:s + 30000].astype(np.float32).reshape(-1, 1), interp,
                             borderMode=cv2.BORDER_REPLICATE).reshape(len(u[s:s + 30000]), -1))
    return np.concatenate(out).squeeze(-1) if out[0].shape[-1] == 1 else np.concatenate(out)


def _depth_map_nvdr(V: np.ndarray, faces: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray,
                    w: int, h: int, max_side: int = 2048) -> np.ndarray | None:
    try:
        import torch

        from backend.geometry import nvdr
    except ImportError:
        return None
    if not nvdr.available():
        return None
    sc = min(1.0, max_side / max(w, h))
    rw, rh = int(round(w * sc)), int(round(h * sc))
    dev = torch.device("cuda")
    x = torch.from_numpy((V @ R.T + t).astype(np.float32)).to(dev)
    f = torch.from_numpy(faces.astype(np.int32)).to(dev)
    Kt = torch.from_numpy(K.astype(np.float32)).to(dev)
    with torch.no_grad():
        _, tri, depth = nvdr.render_attr(x, f, Kt, w, h, x[:, 2:3], (rh, rw), antialias=False)
        depth = torch.where(tri >= 0, depth, torch.full_like(depth, float("inf")))
    return depth.cpu().numpy()


def _occlusion_edge_weight(depth: np.ndarray, jump_mm: float = 8.0, margin_frac: float = 0.006) -> np.ndarray:
    """0 near depth discontinuities of the rendered head (and its silhouette), ramping to 1 away.

    A pixel or two of registration error at an occlusion boundary paints the occluder (beard, jaw,
    hair, background) onto the occluded surface (neck, behind the ear). Texture mappers therefore
    drop samples close to such boundaries (Waechter et al. 2014) and take them from other views.
    """
    finite = np.isfinite(depth)
    d = np.where(finite, depth, np.nanmax(np.where(finite, depth, 0)) + 1000.0).astype(np.float32)
    edge = np.zeros(d.shape, bool)
    for axis in (0, 1):
        jump = np.abs(np.diff(d, axis=axis)) > jump_mm
        if axis == 0:
            edge[1:] |= jump
            edge[:-1] |= jump
        else:
            edge[:, 1:] |= jump
            edge[:, :-1] |= jump
    dist = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5)
    margin = margin_frac * max(d.shape)
    return np.clip(dist / margin - 0.5, 0, 1).astype(np.float32)


def _pull_push(img: np.ndarray, w: np.ndarray, levels: int = 9) -> np.ndarray:
    """Fill unsupported pixels with a smooth extrapolation (push-pull hole filling)."""
    imgs, ws = [img * w[..., None]], [w]
    for _ in range(levels):
        imgs.append(cv2.pyrDown(imgs[-1]))
        ws.append(cv2.pyrDown(ws[-1]))
    filled = imgs[-1] / np.maximum(ws[-1][..., None], 1e-6)
    for lv in range(levels - 1, -1, -1):
        up = cv2.pyrUp(filled, dstsize=(imgs[lv].shape[1], imgs[lv].shape[0]))
        a = np.clip(ws[lv] * 4, 0, 1)[..., None]
        filled = a * imgs[lv] / np.maximum(ws[lv][..., None], 1e-6) + (1 - a) * up
    return filled


def _multiband(layers: list[np.ndarray], weights: list[np.ndarray], levels: int = 6) -> np.ndarray:
    wsum = np.maximum(sum(weights), 1e-8)
    norm = [w / wsum for w in weights]
    out = None
    for img, w in zip(layers, norm):
        g = [img]
        for _ in range(levels):
            g.append(cv2.pyrDown(g[-1]))
        lap = [g[k] - cv2.pyrUp(g[k + 1], dstsize=(g[k].shape[1], g[k].shape[0])) for k in range(levels)] + [g[-1]]
        gw = [w]
        for _ in range(levels):
            gw.append(cv2.pyrDown(gw[-1]))
        contrib = [lap[k] * gw[k][..., None] for k in range(levels + 1)]
        out = contrib if out is None else [o + c for o, c in zip(out, contrib)]
    res = out[-1]
    for k in range(levels - 1, -1, -1):
        res = cv2.pyrUp(res, dstsize=(out[k].shape[1], out[k].shape[0])) + out[k]
    return res


def _lab_stats(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return np.median(lab, 0), np.maximum(lab.std(0), 2.0)


def _transfer_lab(img: np.ndarray, src_stats, dst_stats, strength=1.0) -> np.ndarray:
    lab = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    (ms, ss), (md, sd) = src_stats, dst_stats
    ratio = np.clip(sd / ss, 0.5, 2.0)
    ratio[0] = np.clip(ratio[0], 0.7, 1.4)
    out = (lab - ms) * ratio + md
    out = strength * out + (1 - strength) * lab
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)


@dataclass
class UVLayout:
    faces: np.ndarray        # (F, 3) render faces into the extended vertex list
    uvs: np.ndarray          # (N + 3k, 2)
    src: np.ndarray          # (N + 3k,) original render vertex of every vertex (identity for the first N)
    tris: np.ndarray         # (k,) repacked triangle ids
    old_px: np.ndarray       # (k, 3, 2) their old UV corners in texture pixels
    new_px: np.ndarray       # (k, 3, 2) their new UV corners in texture pixels
    size: int
    cell: int = 16
    margin: float = 2.0


def plan_uv_repair(faces: np.ndarray, uvs: np.ndarray, positions: np.ndarray, size: int,
                   min_ratio: float = 0.1, overlap_frac: float = 0.3, cell: int = 16,
                   keep_overlaps: np.ndarray | None = None, sensitive: np.ndarray | None = None,
                   protected: np.ndarray | None = None) -> UVLayout:
    """Give triangles without usable texels their own cell in free atlas space.

    A UV layout can (a) squeeze small hidden surfaces (nostril interiors, deep ear folds) to almost no
    texels, and (b) map several triangles onto the same texels (the HRN layout overlaps ~1,350
    triangles, mostly in the ears and nostrils). Either way the triangle shows a colour that belongs
    elsewhere: streaks, tears, tone jumps, asymmetric nostrils. Such triangles get a cell of their own
    outside the original chart for painting after fusion.
    Their corners become new vertices appended at the end: existing vertex indices are unchanged.
    `keep_overlaps` (per face) leaves overlaps alone where every triangle gets the same uniform
    synthesised skin anyway (ears), so they keep the template's gentle variation.
    `sensitive` (per face) uses stricter thresholds where repairing costs nothing because the skin
    is synthesised anyway (nostrils): tiny or partly overlapped triangles are repaired too.
    """
    S = int(size)
    P = np.stack([uvs[:, 0] * S - 0.5, (1.0 - uvs[:, 1]) * S - 0.5], 1)
    Pi = np.round(P * 4).astype(np.int32)
    ids = np.zeros((S, S), np.int32)
    for t in range(len(faces)):
        cv2.fillConvexPoly(ids, Pi[faces[t]], t + 1, shift=2)
    won = np.bincount(ids.ravel(), minlength=len(faces) + 1)[1:]
    X = positions[faces]
    a3 = 0.5 * np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)
    d = P[faces[:, 1:]] - P[faces[:, [0]]]
    a2 = 0.5 * np.abs(d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0])
    ok = a3 > 1e-6
    ratio = a2 / np.maximum(a3, 1e-9)
    med = float(np.median(ratio[ok])) if ok.any() else 0.0
    collapsed = ok & (ratio < min_ratio * med) & (a3 > 0.05)
    overlapped = ok & (a2 > 4) & (won < overlap_frac * a2)
    if keep_overlaps is not None:
        overlapped &= ~keep_overlaps
    if sensitive is not None:
        collapsed |= sensitive & ok & (ratio < 0.5 * med)
        overlapped |= sensitive & ok & (a2 > 0.5) & (won < 0.7 * a2)
    repair = collapsed | overlapped
    if protected is not None:
        repair &= ~protected
    bad = np.flatnonzero(repair)
    identity = UVLayout(faces, uvs, np.arange(len(uvs)), np.zeros(0, np.int64),
                        np.zeros((0, 3, 2)), np.zeros((0, 3, 2)), S, cell)
    if len(bad) == 0:
        return identity
    occ = cv2.dilate((ids > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    nb = S // cell
    blocks = occ[:nb * cell, :nb * cell].reshape(nb, cell, nb, cell).sum((1, 3))
    by, bx = np.nonzero(blocks == 0)
    if len(by) < len(bad):
        # Not enough room: keep the triangles with the largest surface area.
        logger.warning("UV repair: room for %d of %d triangles", len(by), len(bad))
        bad = bad[np.argsort(-a3[bad])[: len(by)]]
    m = 2.0
    corners = np.array([[m, m], [cell - m, m], [m, cell - m]])
    new_px = np.stack([bx[:len(bad)] * cell, by[:len(bad)] * cell], 1)[:, None, :] + corners[None]
    old_px = P[faces[bad]]
    faces2 = faces.copy()
    base = len(uvs)
    faces2[bad] = base + np.arange(3 * len(bad)).reshape(-1, 3)
    new_uv = np.stack([(new_px[..., 0] + 0.5) / S, 1.0 - (new_px[..., 1] + 0.5) / S], -1).reshape(-1, 2)
    uvs2 = np.concatenate([uvs, new_uv.astype(uvs.dtype)])
    src = np.concatenate([np.arange(len(uvs)), faces[bad].reshape(-1)])
    logger.info("UV repair: %d collapsed + %d overlapping triangles get their own texels",
                int(collapsed[bad].sum()), int((overlapped & ~collapsed)[bad].sum()))
    return UVLayout(faces2, uvs2, src, bad, old_px, new_px.astype(np.float64), S, cell, m)


def paint_repaired_cells(texture: np.ndarray, layout: UVLayout, orig_faces: np.ndarray, orig_uvs: np.ndarray,
                         vertex_ids: np.ndarray, fixed_lab: np.ndarray | None = None,
                         occlusion: np.ndarray | None = None, shade: np.ndarray | None = None) -> np.ndarray:
    """Colour the cells of repaired triangles from smooth per-vertex colours.

    `texture` is the fused texture in the original layout. Cells are painted after fusion (not by it)
    because fusion filters in atlas space and would mix neighbouring cells into a mosaic.

    Per welded vertex (`vertex_ids`: render vertex -> welded id):
    * default: mean texture colour of its well-mapped incident triangles, diffused over the mesh to
      vertices that only touch repaired triangles;
    * `fixed_lab` rows (not NaN): that LAB tone, i.e. the same skin used for the region's texels;
    * darkened by `shade` x ambient occlusion so cavities stay continuous with their texels.
    """
    if len(layout.tris) == 0:
        return texture
    S = texture.shape[0]
    good = np.ones(len(orig_faces), bool)
    good[layout.tris] = False
    cen = orig_uvs[orig_faces[good]].mean(1)
    col = _sample(texture.astype(np.float32), cen[:, 0] * S - 0.5, (1.0 - cen[:, 1]) * S - 0.5)
    n = int(vertex_ids.max()) + 1
    acc, cnt = np.zeros((n, 3)), np.zeros(n)
    wf = vertex_ids[orig_faces[good]]
    for k in range(3):
        np.add.at(acc, wf[:, k], col)
        np.add.at(cnt, wf[:, k], 1.0)
    known = cnt > 0
    vcol = np.where(known[:, None], acc / np.maximum(cnt, 1)[:, None], 0.0)
    fb = vertex_ids[orig_faces[layout.tris]]
    for _ in range(50):
        if known[fb].all():
            break
        s_acc, s_cnt = np.zeros((n, 3)), np.zeros(n)
        for i in range(3):
            for j in range(3):
                if i != j:
                    src = known[fb[:, j]]
                    np.add.at(s_acc, fb[src, i], vcol[fb[src, j]])
                    np.add.at(s_cnt, fb[src, i], 1.0)
        new = ~known & (s_cnt > 0)
        vcol[new] = s_acc[new] / s_cnt[new, None]
        known |= new
    lab = cv2.cvtColor(np.clip(vcol, 0, 255).astype(np.uint8)[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    if fixed_lab is not None:
        # Synthesised regions: open vertices (entrance, rim) keep their neighbours' colour, which
        # already blends into the photo around them; enclosed ones move to the region's tone with
        # cavity shading. Blending by depth avoids specks at the region border.
        rows = ~np.isnan(fixed_lab).any(1)
        target = fixed_lab[rows].copy()
        depth = np.ones(rows.sum(), np.float32)
        if occlusion is not None and shade is not None:
            depth = synth_occlusion(1.0 - occlusion[rows])
            target[:, 0] *= 1.0 - shade[rows] * depth
        vid = vertex_ids[rows]
        lab[vid] = (1.0 - depth[:, None]) * lab[vid] + depth[:, None] * target
    vcol = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0].astype(np.float32)

    out = texture.copy()
    c, m = layout.cell, layout.margin
    yy, xx = np.mgrid[0:c, 0:c].astype(np.float32)
    span = c - 2 * m
    w1 = np.clip((xx - m) / span, 0, 1)
    w2 = np.clip((yy - m) / span, 0, 1)
    tot = np.maximum(1.0, w1 + w2)
    w1, w2 = w1 / tot, w2 / tot
    w0 = 1.0 - w1 - w2
    for k, new in enumerate(layout.new_px):
        x0, y0 = int(round(new[0, 0] - m)), int(round(new[0, 1] - m))
        c3 = vcol[fb[k]]
        patch = w0[..., None] * c3[0] + w1[..., None] * c3[1] + w2[..., None] * c3[2]
        out[y0:y0 + c, x0:x0 + c] = np.clip(patch, 0, 255).astype(out.dtype)
    return out


def pad_texture(texture: np.ndarray, faces: np.ndarray, uvs: np.ndarray, iters: int = 4) -> np.ndarray:
    """Extend every UV island a few texels outward (edge padding) so filtering never reads garbage."""
    S = texture.shape[0]
    Pi = np.round(np.stack([uvs[:, 0] * S - 0.5, (1.0 - uvs[:, 1]) * S - 0.5], 1) * 4).astype(np.int32)
    cov = np.zeros((S, S), np.uint8)
    for t in range(len(faces)):
        cv2.fillConvexPoly(cov, Pi[faces[t]], 1, shift=2)
    cov = cv2.dilate(cov, np.ones((3, 3), np.uint8))
    img = texture.astype(np.float32) * cov[..., None]
    w = cov.astype(np.float32)
    k = np.ones((3, 3), np.float32)
    for _ in range(iters):
        s_img = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_CONSTANT)
        s_w = cv2.filter2D(w, -1, k, borderType=cv2.BORDER_CONSTANT)
        grow = (w == 0) & (s_w > 0)
        img[grow] = s_img[grow] / s_w[grow, None]
        w[grow] = 1.0
    out = texture.copy()
    filled = w > 0
    out[filled] = np.clip(img[filled], 0, 255).astype(texture.dtype)
    return out


# Ambient-occlusion darkening of synthesised skin: ear folds only hinted; nostrils are real cavities.
SYNTH_SHADE = {4: 0.15, 5: 0.75}


def _trimmed_skin_stats(rgb: np.ndarray, low_pct: float = 30):
    """LAB stats of skin samples without shadows, stubble and highlights (darkest `low_pct` %, brightest 5 %)."""
    if len(rgb) < 300:
        return None
    lum = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    lo, hi = np.percentile(lum, [low_pct, 95])
    keep = (lum >= lo) & (lum <= hi)
    return _lab_stats(rgb[keep]) if keep.sum() >= 200 else None


def _synthesise_skin(tpl: np.ndarray, synth: np.ndarray, occlusion: np.ndarray | None, target,
                     shade_strength: float, detail_gain: float = 1.0) -> np.ndarray:
    """Replace `synth` (soft S x S mask) in the template by clean subject skin.

    * colour: the subject's own skin tone (`target` LAB stats from a nearby photographed area);
    * texture: only the template's gentle variation inside the region (L +-8, a/b +-4, softened), so
      the template's baked photo (another person's dark ear bowl, red rims, nostril shading) and its
      blotches cannot show; no amplification from the subject's skin (a bearded cheek would turn
      stubble into blotches);
    * shading: enclosed parts are darkened from the fitted 3D surface's ambient occlusion.
    """
    S = tpl.shape[0]
    lab = cv2.cvtColor(np.clip(tpl, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    m = synth > 0.5
    if m.sum() < 50:
        return tpl
    med = np.median(lab[m], 0)
    detail = cv2.GaussianBlur(np.clip(lab - med, [-8, -4, -4], [8, 4, 4]), (0, 0), S / 512.0) * detail_gain
    out = target[0].astype(np.float32)[None, None, :] + detail
    if occlusion is not None:
        # Ears: soft (smooth folds). Nostrils: ~1 texel, so small entrance triangles are not washed
        # out by neighbouring UV islands and match their repaired neighbours exactly.
        out[..., 0] *= 1.0 - shade_strength * synth_occlusion(occlusion, S, 1 / 512 if detail_gain > 0 else 1 / 2048)
    w = synth[..., None]
    lab = lab * (1 - w) + out * w
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)


def synth_occlusion(occlusion: np.ndarray, S: int | None = None, blur_frac: float = 1 / 512) -> np.ndarray:
    """(1 - ambient occlusion) -> 0..1 shading weight; open skin 0, deep cavities 1.

    Shared by the texel synthesis and the repacked triangles so both shade identically.
    """
    occ = occlusion.astype(np.float32)
    if S is not None:
        occ = cv2.GaussianBlur(occ, (0, 0), max(S * blur_frac, 0.5))
    return np.clip((occ - 0.1) / 0.7, 0, 1)


def _nose_focus(rgb: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
    """Compare blur at a common nose crop size, independently of the photo resolution."""
    if len(u) == 0:
        return 0.0
    x0, x1 = int(u.min()), int(u.max()) + 1
    y0, y1 = int(v.min()), int(v.max()) + 1
    crop = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    crop = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_LINEAR)
    detail = cv2.Laplacian(cv2.GaussianBlur(crop, (3, 3), 0), cv2.CV_32F)
    return float(np.clip(np.percentile(np.abs(detail), 90) / 8.0, 0.2, 1.0))


def _skin_detail(rgb: np.ndarray, donor: np.ndarray, shape: tuple[int, int]) -> np.ndarray | float:
    """Borrow fine variation from a small patch surrounded by valid skin pixels."""
    distance = cv2.distanceTransform(donor.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(distance), distance.shape)
    radius = min(12, int(distance[y, x] * 0.6), y, x, donor.shape[0] - 1 - y, donor.shape[1] - 1 - x)
    if radius < 2:
        return 0.0
    tile = rgb[y - radius:y + radius + 1, x - radius:x + radius + 1]
    detail = np.clip(tile - cv2.GaussianBlur(tile, (0, 0), 1.3), -8.0, 8.0)
    return cv2.copyMakeBorder(detail, 0, shape[0], 0, shape[1], cv2.BORDER_REFLECT_101)[:shape[0], :shape[1]]


def _complete_nose(fused: np.ndarray, fallback: np.ndarray, photo: np.ndarray, observed: np.ndarray,
                   nose: np.ndarray, occlusion: np.ndarray, cheek: np.ndarray,
                   cavity: np.ndarray | None = None) -> None:
    """Use reliable local skin for uncovered texels and retain cavity shading."""
    ys, xs = np.nonzero(nose)
    window = np.s_[max(ys.min() - 1, 0):ys.max() + 2, max(xs.min() - 1, 0):xs.max() + 2]
    mask = nose[window]
    seen = observed[window] & mask
    missing = mask & ~seen
    pixels = fused[window]
    rgb = photo[window]
    if not missing.any():
        pixels[seen] = rgb[seen]
        return
    enclosed = synth_occlusion(occlusion[window])
    cavity_soft: np.ndarray | None = None
    if cavity is not None:
        cav_w = cavity[window].astype(np.float32)
        enclosed *= cav_w
        # Occlusion is sampled at vertices. Smooth the resulting shadow so it follows
        # the cavity rather than individual mesh edges on the surrounding skin.
        enclosed = cv2.GaussianBlur(enclosed, (0, 0), max(fused.shape[0] / 768.0, 0.8))
        cavity_soft = np.clip(
            cv2.GaussianBlur(cav_w, (0, 0), max(fused.shape[0] / 384.0, 1.0)), 0.0, 1.0
        )
    donor = seen & (enclosed < 0.15)
    if cavity is not None:
        donor &= cavity[window] < 0.15
    if donor.any():
        # Trim cast shadows, stubble and bright tip highlights from the fallback's source pixels.
        lum = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
        lo, hi = np.percentile(lum[donor], [10, 82])
        trimmed = donor & (lum >= lo) & (lum <= hi)
        if trimmed.any():
            donor = trimmed
        tone = _pull_push(rgb, donor.astype(np.float32))
        detail = _skin_detail(rgb, donor, mask.shape)
    elif cheek.any():
        colours = photo[cheek]
        lum = colours @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        lo, hi = np.percentile(lum, [15, 85])
        trimmed = colours[(lum >= lo) & (lum <= hi)]
        tone = np.median(trimmed if len(trimmed) else colours, axis=0)
        detail = _skin_detail(photo, cheek, mask.shape)
    else:
        tone = np.median(fallback[window][mask], axis=0)
        detail = 0.0
    # Add gentle ambient underside shading on the nasal base/columella so it never glows flat peach
    underside_shade = (
        (1.0 - 0.16 * cavity_soft * (1.0 - enclosed))[..., None]
        if cavity_soft is not None
        else 1.0
    )
    estimate = (
        (tone + detail * (1.0 - enclosed[..., None]))
        * underside_shade
        * (1.0 - 0.75 * enclosed[..., None])
    )
    pixels[missing] = estimate[missing]
    # Blend toward the measured skin across a smooth feather strip around the underside boundary.
    width = max(3, fused.shape[0] // 112)
    dist = cv2.distanceTransform((~missing).astype(np.uint8), cv2.DIST_L2, 5)
    blend = np.clip(dist / width, 0, 1)
    blend = (blend * blend * (3.0 - 2.0 * blend))[..., None]
    pixels[seen] = (rgb * blend + estimate * (1.0 - blend))[seen]
    # Leave a texel marked as photographed only where photography supplies most of its color.
    observed[window][seen & (blend[..., 0] < 0.5)] = False


def _blend_nose_border(fused: np.ndarray, observed: np.ndarray, dominant: np.ndarray, raster: UVRaster,
                       nose_mask: np.ndarray, nose_texels: np.ndarray, original_uvs: np.ndarray) -> None:
    """Feather into the original texture at the chart's cut through the surrounding skin."""
    size = raster.size
    y, x = raster.ys[nose_texels], raster.xs[nose_texels]
    margin = max(3, size // 128)
    y0, y1 = max(0, y.min() - 1), min(size, y.max() + 2)
    x0, x1 = max(0, x.min() - 1), min(size, x.max() + 2)
    edge = cv2.distanceTransform(nose_mask[y0:y1, x0:x1].astype(np.uint8), cv2.DIST_L2, 5)
    dist = edge[y - y0, x - x0]
    ring = dist < margin
    if not ring.any():
        return
    u, v = (original_uvs[ring] * [size, -size] + [-0.5, size - 0.5]).T
    ty, tx = y[ring], x[ring]
    blend = np.clip((dist[ring] - 1.0) / (margin - 1.0), 0, 1)
    blend = (blend * blend * (3.0 - 2.0 * blend))[:, None]
    fused[ty, tx] = fused[ty, tx] * blend + _sample(fused, u, v) * (1.0 - blend)
    observed[ty, tx] &= _sample(observed.astype(np.uint8), u, v, cv2.INTER_NEAREST).astype(bool)
    dominant[ty, tx] = np.where(observed[ty, tx], dominant[ty, tx], -1)


def _prefer_lit_jaw_samples(layers: list[np.ndarray], weights: list[np.ndarray],
                           y: np.ndarray, x: np.ndarray) -> None:
    """Prefer a well-lit observation when another camera sees the same skin in shadow."""
    if len(layers) < 2 or not len(x):
        return
    sample_weight = np.stack([weight[y, x] for weight in weights])
    brightness = np.stack([layer[y, x] @ np.array([0.299, 0.587, 0.114], np.float32) for layer in layers])
    # A low-angle or clipped sample may not set the brightness reference for a reliable view.
    reliable = (sample_weight >= np.maximum(0.045, sample_weight.max(0) * 0.3)) & (brightness < 244)
    reference = np.where(reliable, brightness, 0.0).max(axis=0)
    ratio = brightness / np.maximum(reference, 1.0)
    enough = reliable.sum(0) >= 2
    for i, weight in enumerate(weights):
        shadow = np.clip((ratio[i] - 0.65) / 0.22, 0.04, 1.0)
        weight[y, x] *= np.where(enough, shadow, 1.0)


def _exterior_distance(observed: np.ndarray) -> np.ndarray:
    """Distance inside observed texels from the exterior unobserved region (ignoring internal holes)."""
    unobs = (~observed).astype(np.uint8)
    _, labels = cv2.connectedComponents(unobs, connectivity=4)
    border_labels = set(np.unique(np.r_[labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
    border_labels.discard(0)
    if not border_labels:
        return np.full(observed.shape, float(max(observed.shape)), dtype=np.float32)
    exterior = np.isin(labels, list(border_labels))
    return cv2.distanceTransform((~exterior).astype(np.uint8), cv2.DIST_L2, 5)


def _has_facial_hair(fused: np.ndarray, observed: np.ndarray, chin: np.ndarray,
                     cheek_lightness: float) -> bool:
    """Detect photographed facial hair on the front chin relative to clean cheek lightness."""
    visible_chin = chin & observed
    if visible_chin.sum() < 25:
        return False
    chin_lab = cv2.cvtColor(fused[visible_chin].clip(0, 255).astype(np.uint8).reshape(-1, 1, 3),
                            cv2.COLOR_RGB2LAB)[:, 0, 0].astype(np.float32)
    return bool((chin_lab < cheek_lightness - max(18, cheek_lightness * 0.12)).mean() > 0.24)


def _extend_jaw_beard(fused: np.ndarray, observed: np.ndarray, jaw_zone: np.ndarray,
                      region_uv: np.ndarray, cheek_lightness: float,
                      hair_mask: np.ndarray | None = None) -> None:
    """Extend photographed beard texture smoothly into the unobserved underside of the jaw."""
    S = fused.shape[0]
    n, cc, stats, _ = cv2.connectedComponentsWithStats(observed.astype(np.uint8), connectivity=4)
    if n <= 1:
        return
    main_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    main_obs = cc == main_lbl
    seam_r = max(3, S // 256)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * seam_r + 1, 2 * seam_r + 1))
    core_obs = cv2.erode(main_obs.astype(np.uint8), k) > 0
    if core_obs.sum() < 100:
        return
    _, u_cc = cv2.connectedComponents((~core_obs).astype(np.uint8), connectivity=4)
    border_lbls = set(np.unique(np.r_[u_cc[0, :], u_cc[-1, :], u_cc[:, 0], u_cc[:, -1]]))
    border_lbls.discard(0)
    if not border_lbls:
        return
    exterior = np.isin(u_cc, list(border_lbls))

    dist_out = cv2.distanceTransform(exterior.astype(np.uint8), cv2.DIST_L2, 5)
    ext_w = max(24.0, S / 22.0)
    target = exterior & (dist_out > 0) & (dist_out <= ext_w) & jaw_zone & (region_uv != 2) & (region_uv != 4)
    if hair_mask is not None:
        hm = cv2.resize(hair_mask, (S, S))
        target &= hm < 0.4
    if not target.any():
        return

    d_smooth = cv2.GaussianBlur(dist_out, (0, 0), max(2.0, S / 128.0))
    gx = cv2.Sobel(d_smooth, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(d_smooth, cv2.CV_32F, 0, 1, ksize=5)
    gnorm = np.hypot(gx, gy)
    ix = -gx / np.maximum(gnorm, 1e-6)
    iy = -gy / np.maximum(gnorm, 1e-6)

    ty, tx = np.nonzero(target)
    d = dist_out[ty, tx]
    bx = np.clip(tx + ix[ty, tx] * (d + 2.0), 0, S - 1)
    by = np.clip(ty + iy[ty, tx] * (d + 2.0), 0, S - 1)
    mirror = np.minimum(d, ext_w * 0.55)
    sx = np.clip(bx + ix[ty, tx] * mirror, 0, S - 1)
    sy = np.clip(by + iy[ty, tx] * mirror, 0, S - 1)

    lab_full = cv2.cvtColor(fused.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    low_L = cv2.GaussianBlur(lab_full[..., 0], (0, 0), max(3.0, S / 160.0))
    b_L = _sample(low_L, bx, by)
    is_beard_edge = np.clip((cheek_lightness - 10.0 - b_L) / 22.0, 0.0, 1.0)

    sampled = _sample(fused, sx, sy)
    fade_in = np.clip(d / max(2.0, seam_r * 0.6), 0.0, 1.0)
    t = np.clip(1.0 - d / ext_w, 0.0, 1.0)
    fade_out = t * t * (3.0 - 2.0 * t)
    alpha = (fade_in * fade_out * is_beard_edge)[:, None]
    fused[ty, tx] = fused[ty, tx] * (1.0 - alpha) + sampled * alpha


def _relight_jaw_shadow(fused: np.ndarray, observed: np.ndarray, border: np.ndarray,
                        clean_skin: np.ndarray, chin: np.ndarray, cheek_lightness: float) -> None:
    """Replace jaw-rim shadows and hair-bleed with clean local skin on clean-shaven faces while keeping real beards."""
    ys, xs = np.nonzero(border > 0)
    if not len(ys):
        return
    if _has_facial_hair(fused, observed, chin, cheek_lightness):
        return  # Consistently dark photographed chin skin can be real facial hair.

    size = fused.shape[0]
    margin = max(8, size // 24)
    window = np.s_[max(0, ys.min() - margin):ys.max() + margin + 1,
                   max(0, xs.min() - margin):xs.max() + margin + 1]
    patch = fused[window]
    band = border[window]
    donor = clean_skin[window] & (band < 0.08)
    if donor.sum() < 25:
        return
    lab = cv2.cvtColor(patch.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness = lab[..., 0]
    # Estimate the local skin color from unobscured skin outside the jaw band.
    donor &= (lightness > cheek_lightness - 15) & (lightness < cheek_lightness + 24)
    if donor.sum() < 25:
        return
    reference = _pull_push(lab, donor.astype(np.float32))
    # Smoothly replace the jaw rim with clean local skin so hair strands, shadows, and seams vanish.
    w = np.clip(band, 0.0, 1.0)[..., None]
    lab = lab * (1.0 - w) + reference * w
    relit = cv2.cvtColor(lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    active = band > 0
    patch[active] = relit[active]


def fuse_texture(
    render_vertices_per_view: list[np.ndarray],
    faces: np.ndarray,
    uvs: np.ndarray,
    images: list[np.ndarray],
    Ks: list[np.ndarray],
    Rs: list[np.ndarray],
    ts: list[np.ndarray],
    parsings: list[np.ndarray] | None,
    texel_region: np.ndarray,          # (S, S) int8: 0 head, 1 face skin, 2 eyes/brows/lips/nose core, 3 neck, 4 ears
    template: np.ndarray | None = None,  # (S, S, 3) uint8 completion atlas in the same UV layout
    hair_mask: np.ndarray | None = None,  # (S, S) float, where the template scalp is
    size: int = 2048,
    anchor: int = 0,
    raster: UVRaster | None = None,
    texel_occlusion: np.ndarray | None = None,  # (S, S) 0 open .. 1 enclosed (1 - ambient occlusion)
    tone_zones: dict[str, np.ndarray] | None = None,  # (S, S) skin anchors and soft jaw-border mask
    nose_faces: np.ndarray | None = None,
    nose_template_uvs: np.ndarray | None = None,  # (N_nose_texels, 2), original atlas samples
    nose_cavity: np.ndarray | None = None,  # (S, S) underside region in the new chart
    vertex_ids: np.ndarray | None = None,  # render vertex -> welded vertex, for seam-safe normals
    raster_faces: np.ndarray | None = None,  # UV-only faces, including the original nose layout
) -> FusedTexture:
    S = int(size)
    ras = raster or rasterize_uv(uvs, faces, S)
    nview = len(images)
    region = cv2.resize(texel_region.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)[ras.ys, ras.xs]
    nose_texels = nose_faces[ras.tri] if nose_faces is not None else np.zeros(len(ras.tri), dtype=bool)
    has_nose = nose_texels.any()
    nose_y, nose_x = ras.ys[nose_texels], ras.xs[nose_texels]
    zones = tone_zones or {}
    jaw_zone = zones.get("jaw")
    jaw_texels = ((jaw_zone[ras.ys, ras.xs] & (region == 1) & ~nose_texels)
                  if jaw_zone is not None else np.zeros_like(nose_texels))
    nose_best = np.zeros(len(nose_y), dtype=np.float32)
    frontal = (region == 2) & ~nose_texels
    welded_faces = faces if vertex_ids is None else vertex_ids[faces]
    representatives = None if vertex_ids is None else np.unique(vertex_ids, return_index=True)
    fv = (faces if raster_faces is None else raster_faces)[ras.tri]

    layers, wmaps, label_samples = [], [], []
    for i in range(nview):
        V = render_vertices_per_view[i]
        if representatives is None:
            Nv = _vertex_normals(V, faces)
        else:
            ids, first = representatives
            welded_v = np.zeros((int(vertex_ids.max()) + 1, 3), dtype=V.dtype)
            welded_v[ids] = V[first]
            Nv = _vertex_normals(welded_v, welded_faces)[vertex_ids]
        P = (ras.bary[:, :, None] * V[fv]).sum(1)
        Nn = (ras.bary[:, :, None] * Nv[fv]).sum(1)
        Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-9)
        X = P @ Rs[i].T + ts[i]
        z = X[:, 2]
        K = Ks[i]
        u = K[0, 0] * X[:, 0] / np.maximum(z, 1) + K[0, 2]
        v = K[1, 1] * X[:, 1] / np.maximum(z, 1) + K[1, 2]
        h, w = images[i].shape[:2]
        to_camera = -X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        cos = ((Nn @ Rs[i].T) * to_camera).sum(1)
        inside = (z > 1) & (u > 1) & (v > 1) & (u < w - 2) & (v < h - 2) & (cos > 0.08)

        depth = _depth_map_nvdr(V, faces, Rs[i], ts[i], K, w, h)
        if depth is not None:
            # Exact per-pixel visibility from the differentiable rasterizer.
            ds = depth.shape[0] / h
            ui = np.clip((u * ds).astype(np.int64), 0, depth.shape[1] - 1)
            vi = np.clip((v * ds).astype(np.int64), 0, depth.shape[0] - 1)
            vis = inside & (z <= depth[vi, ui] + 1.5)
            edge_ok = _occlusion_edge_weight(depth)[vi, ui]
        else:
            # Texel-splat z-buffer at reduced resolution for occlusion.
            zs = 0.25 if max(h, w) > 2000 else 0.5
            zh, zw = int(h * zs) + 1, int(w * zs) + 1
            zbuf = np.full(zh * zw, np.inf, np.float32)
            ui = np.clip((u * zs).astype(np.int64), 0, zw - 1)
            vi = np.clip((v * zs).astype(np.int64), 0, zh - 1)
            flat = vi * zw + ui
            np.minimum.at(zbuf, flat[inside], z[inside])
            zbuf = cv2.erode(zbuf.reshape(zh, zw), np.ones((3, 3), np.uint8)).reshape(-1)  # fill splat gaps
            vis = inside & (z <= zbuf[flat] + 4.0)
            edge_ok = np.ones(len(u), np.float32)

        col = np.zeros((len(u), 3), np.float32)
        if vis.any():
            col[vis] = _sample(images[i].astype(np.float32), u[vis], v[vis])
        wgt = np.zeros(len(u), np.float32)
        res = (K[0, 0] / np.maximum(z, 1)) ** 2  # pixels per mm^2
        wgt[vis] = (np.clip(cos[vis], 0, 1) ** 2.5) * res[vis] / np.median(res[vis]) if vis.any() else 0
        # Grazing views smear one pixel over a long strip of surface; when such a view is the only one
        # it would otherwise get full weight. Face texels keep a lenient cutoff (nose sidewalls are
        # often only seen obliquely and a template face looks artificial); head/ear/neck texels fall
        # back to the colour-matched template instead.
        lo, hi = np.where(region >= 1, 0.15, 0.30), np.where(region >= 1, 0.35, 0.55)
        wgt *= np.clip((cos - lo) / (hi - lo), 0, 1)
        wgt *= edge_ok  # no samples straddling occlusion boundaries (jaw->neck, ear->head, silhouette)
        wgt[jaw_texels] *= np.clip((cos[jaw_texels] - 0.28) / 0.25, 0, 1)

        lab = np.full(len(u), L["background"], np.int32)
        if parsings is not None:
            labels = parsings[i]
            if vis.any():
                lab[vis] = _sample(labels, u[vis], v[vis], cv2.INTER_NEAREST).astype(np.int32)
            bad = np.isin(labels, REJECT_LABELS)
            # Straps/collars parsed as neck: reject neck pixels much darker than the neck's skin.
            neck = labels == L["neck"]
            if neck.sum() > 500:
                gray = cv2.cvtColor(images[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
                med = float(np.median(gray[neck]))
                strap = neck & (gray < 0.6 * med)
                strap = cv2.morphologyEx(strap.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
                bad |= cv2.dilate(strap.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            bad = bad.astype(np.uint8)
            dist = cv2.distanceTransform(1 - bad, cv2.DIST_L2, 5)
            margin = 0.006 * max(h, w)
            dsamp = np.zeros(len(u), np.float32)
            if vis.any():
                dsamp[vis] = _sample(dist, u[vis], v[vis])
            wgt *= np.clip(dsamp / margin - 0.5, 0, 1)  # feather away from background/clothing
            # Ears may only be painted from ear pixels, skin from skin pixels.
            wgt[(region == 1) & np.isin(lab, EAR_LABELS)] = 0
            jaw_samples = jaw_texels & (wgt > 0)
            if jaw_samples.any():
                face_dist = cv2.distanceTransform((labels == L["face"]).astype(np.uint8), cv2.DIST_L2, 5)
                clearance = _sample(face_dist, u[jaw_samples], v[jaw_samples])
                # A few pixels of registration error here otherwise stamp hair or neck shadow onto the jaw.
                margin = max(3.0, 0.009 * max(h, w))
                wgt[jaw_samples] *= np.clip((clearance / margin - 0.35) / 0.65, 0, 1)
        wgt[~vis] = 0
        # Neck, ears and any underside beyond the dedicated chart retain the original fallback.
        wgt[(region >= 3) & ~nose_texels] = 0

        # The frontal photo owns expression-sensitive features.
        wgt[frontal] *= 6.0 if i == anchor else 0.15
        if has_nose:
            projected = nose_texels & vis
            focus = _nose_focus(images[i], u[projected], v[projected])
            incidence = np.clip(cos[nose_texels], 0, 1)
            density = np.sqrt(res[nose_texels] * incidence)
            quality = focus * np.clip((density - 0.4) / 1.6, 0, 1)
            quality *= np.clip((incidence - 0.22) / 0.43, 0, 1)
            underside = region[nose_texels] == 5
            if parsings is not None:
                labels = lab[nose_texels]
                quality *= (labels == L["nose"]) | ((labels == L["face"]) & ~underside)
                inner = underside & (quality > 0)
                if inner.any():
                    # Require clearance inside the parsed nose. At the lower lip of the mask,
                    # a slight camera misalignment otherwise stamps moustache onto the sill.
                    distance = cv2.distanceTransform((parsings[i] == L["nose"]).astype(np.uint8), cv2.DIST_L2, 5)
                    clear = _sample(distance, u[nose_texels][inner], v[nose_texels][inner])
                    quality[inner] *= np.clip((clear / np.maximum(density[inner], 1.0) - 0.5), 0, 1)
                    up = to_camera[nose_texels][inner] @ Rs[i][:, 1]
                    quality[inner] *= np.clip((-up - 0.05) / 0.25, 0, 1)
            else:
                quality *= ~underside
            weights = wgt[nose_texels] * quality
            # Reject a weak sample even when it is the only view of the texel.
            weights[quality < 0.10] = 0
            wgt[nose_texels] = weights
            nose_best = np.maximum(nose_best, weights)
        layer = np.zeros((S, S, 3), np.float32)
        wm = np.zeros((S, S), np.float32)
        layer[ras.ys, ras.xs] = col
        wm[ras.ys, ras.xs] = wgt
        layers.append(layer)
        wmaps.append(wm)
        label_samples.append(lab)

    # Exposure/white balance: per-view per-channel gain on overlap with the anchor.
    a_w = wmaps[anchor]
    for i in range(nview):
        if i == anchor:
            continue
        ov = (wmaps[i] > 0.05) & (a_w > 0.05)
        if ov.sum() > 2000:
            g = np.median(layers[anchor][ov], 0) / np.maximum(np.median(layers[i][ov], 0), 1.0)
            layers[i] *= np.clip(g, 0.7, 1.4)[None, None, :]

    _prefer_lit_jaw_samples(layers, wmaps, ras.ys[jaw_texels], ras.xs[jaw_texels])
    total = sum(wmaps)
    observed = total > 0.02
    observed[nose_y, nose_x] = nose_best > 0.025
    # Sharpen toward the best view: near winner-take-all, smooth only where views tie.
    sharp = [np.power(w / np.maximum(total, 1e-8), 4.0) * observed for w in wmaps]
    dominant = np.argmax(np.stack(wmaps), 0).astype(np.int8)
    dominant[~observed] = -1

    obs_rgb = sum(l * s[..., None] for l, s in zip(layers, sharp)) / np.maximum(sum(sharp), 1e-8)[..., None]

    # ---- completion layer (HRN template colour-matched to the subject)
    synth_lab: dict[int, np.ndarray] = {}
    clean_skin = None
    cheek_lightness = None
    if template is not None:
        tpl = cv2.resize(template, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32)
        if has_nose and nose_template_uvs is not None:
            tpl[nose_y, nose_x] = _sample(tpl, nose_template_uvs[:, 0] * S - 0.5,
                                           (1 - nose_template_uvs[:, 1]) * S - 0.5)
        skin_texels = observed.copy()
        skin_texels[ras.ys, ras.xs] &= np.isin(label_samples[anchor], [L["face"], L["nose"]]) | (region == 1)
        if hair_mask is not None:
            hm = cv2.resize(hair_mask, (S, S))
            skin_texels &= hm < 0.3
        if skin_texels.sum() > 500:
            face_stats = _lab_stats(obs_rgb[skin_texels])
            # One skin tone for everything synthesised (head, neck, ears): the subject's clean cheek
            # skin. Measured over all face skin, beard and shadow pull it darker and greyer than the
            # face, and the neck/back of head then separate visibly from the ears and cheeks.
            cheek = skin_texels.copy()
            if "ear" in zones:
                cheek &= cv2.resize(zones["ear"].astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
            tone = _trimmed_skin_stats(obs_rgb[cheek], low_pct=15) or _trimmed_skin_stats(obs_rgb[skin_texels], low_pct=15)
            if tone is not None:
                face_stats = (tone[0], face_stats[1])  # cheek tone, face-wide variation
            tpl = _transfer_lab(tpl, _lab_stats(tpl[skin_texels]), face_stats)
            if jaw_zone is not None:
                jaw_skin = np.zeros((S, S), dtype=np.float32)
                jaw_skin[ras.ys, ras.xs] = (region == 3) | (jaw_zone[ras.ys, ras.xs] & (region <= 1))
                safe_skin = jaw_skin.copy()
                jaw_skin = cv2.GaussianBlur(jaw_skin, (0, 0), max(1.0, S / 512.0))
                jaw_skin *= safe_skin
                tpl = _synthesise_skin(tpl, jaw_skin, None, face_stats, 0.0, detail_gain=0.0)
                clean_skin = np.zeros_like(observed)
                if parsings is not None:
                    # Use the source selected for each texel, even where the anchor view cannot see it.
                    eligible = np.flatnonzero(observed[ras.ys, ras.xs] & (region == 1))
                    rr, cc = ras.ys[eligible], ras.xs[eligible]
                    labels = np.stack([labels[eligible] for labels in label_samples])
                    clean_skin[rr, cc] = labels[dominant[rr, cc], np.arange(len(eligible))] == L["face"]
                cheek_lightness = float(face_stats[0][0])
            # Ears and the unseen nose underside: subject skin synthesised from a nearby photographed area.
            occ_full = None if texel_occlusion is None else cv2.resize(texel_occlusion.astype(np.float32), (S, S))
            for reg, zone_key in ((4, "ear"), (5, "nose")):  # shading strength: SYNTH_SHADE[reg]
                synth = np.zeros((S, S), np.float32)
                synth[ras.ys, ras.xs] = (region == reg) & ~nose_texels
                if synth.sum() < 50:
                    continue
                src = skin_texels.copy()
                if reg == 5:
                    # Nose underside: the photographed skin ring right around it (alar sides, tip
                    # underside, upper lip), which carries the same lighting, so the edge has no tone
                    # step; moustache and shadow are trimmed by the darker percentile cut.
                    ring_px = max(3, S // 128)
                    hard = (synth > 0).astype(np.uint8)
                    ring = cv2.dilate(hard, np.ones((2 * ring_px + 1,) * 2, np.uint8)) > 0
                    src &= ring & (hard == 0)
                    low = 35
                else:
                    if zone_key in zones:
                        src &= cv2.resize(zones[zone_key].astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
                    low = 15
                stats = _trimmed_skin_stats(obs_rgb[src], low_pct=low)
                if stats is None and zone_key in zones:
                    zsrc = skin_texels & (cv2.resize(zones[zone_key].astype(np.uint8), (S, S),
                                                     interpolation=cv2.INTER_NEAREST) > 0)
                    stats = _trimmed_skin_stats(obs_rgb[zsrc], low_pct=15)
                stats = stats or face_stats
                synth = cv2.GaussianBlur(cv2.dilate(synth, np.ones((5, 5), np.uint8)), (0, 0), S / 256.0)
                # Nostrils: tone + cavity shading only, exactly what the repaired cells get, so the
                # entrance shows no tone steps between regular and repaired triangles.
                tpl = _synthesise_skin(tpl, synth, occ_full, stats, SYNTH_SHADE[reg], 0.0 if reg == 5 else 1.0)
                synth_lab[reg] = stats[0].astype(np.float32)
        # Hair: colour observed hair texels and paint the template scalp with it.
        hair_obs = np.zeros((S, S), bool)
        for i in range(nview):
            hl = np.zeros((S, S), bool)
            hl[ras.ys, ras.xs] = label_samples[i] == L["hair"]
            hair_obs |= hl & (wmaps[i] > 0)
        if hair_mask is not None and hair_obs.sum() > 0.01 * observed.sum():
            hair_rgb = np.median(obs_rgb[hair_obs], 0)
            hm = cv2.GaussianBlur(cv2.resize(hair_mask, (S, S)), (0, 0), S / 200)[..., None]
            lum = cv2.cvtColor(tpl.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
            detail = (lum / max(float(np.median(lum)), 1.0))[..., None]
            rng = np.random.default_rng(0)
            noise = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), 1.2)[..., None]
            hair_layer = hair_rgb[None, None, :] * np.clip(0.9 * detail + 0.12 * noise, 0.6, 1.4)
            tpl = tpl * (1 - hm) + hair_layer * hm
        layers_mb = [_pull_push(obs_rgb, observed.astype(np.float32)), tpl]
        # Feather photographed texels by distance to the unobserved boundary (in UV pixels) so
        # the template takes over gradually instead of along a hard line.
        dist_in = cv2.distanceTransform(observed.astype(np.uint8), cv2.DIST_L2, 5)
        w_obs = np.clip(dist_in / (S / 64.0), 0, 1) ** 1.5
        weights_mb = [w_obs, np.full((S, S), 1e-3, np.float32)]
        fused = _multiband(layers_mb, weights_mb)
    else:
        fused = _pull_push(obs_rgb, observed.astype(np.float32))

    # Multi-band blend between photos to remove exposure seams while keeping sharp detail.
    filled = [_pull_push(l, (w > 0).astype(np.float32)) for l, w in zip(layers, wmaps)]
    blended = _multiband(filled, [s + 1e-6 * observed for s in sharp])
    soft = np.clip(cv2.distanceTransform(observed.astype(np.uint8), cv2.DIST_L2, 5) / (S / 64.0), 0, 1)[..., None]
    fused = blended * soft + fused * (1 - soft)

    if clean_skin is not None and "jaw_border" in zones and "chin_front" in zones:
        if _has_facial_hair(fused, observed, zones["chin_front"], cheek_lightness):
            if jaw_zone is not None:
                region_uv = np.zeros((S, S), dtype=np.int8)
                region_uv[ras.ys, ras.xs] = region
                region_uv[nose_y, nose_x] = 2
                _extend_jaw_beard(fused, observed, jaw_zone, region_uv, cheek_lightness, hair_mask)
        else:
            jaw_band = zones["jaw_border"].astype(np.float32).copy()
            if jaw_zone is not None:
                dist_ext = _exterior_distance(observed)
                rim_w = max(20.0, S / 18.0)
                obs_rim = np.clip((1.0 - dist_ext / rim_w) / 0.62, 0.0, 1.0)
                obs_rim = obs_rim * obs_rim * (3.0 - 2.0 * obs_rim)
                jaw_area = jaw_zone[ras.ys, ras.xs] & ((region == 0) | (region == 1) | (region == 3)) & ~nose_texels
                jaw_skin_uv = np.zeros((S, S), dtype=np.float32)
                jaw_skin_uv[ras.ys, ras.xs] = jaw_area.astype(np.float32)
                jaw_skin_uv = cv2.GaussianBlur(jaw_skin_uv, (0, 0), max(1.0, S / 140.0))
                jaw_band = np.maximum(jaw_band, obs_rim * jaw_skin_uv)
                protected = np.zeros((S, S), dtype=bool)
                protected[ras.ys, ras.xs] = (region == 2) | nose_texels
                jaw_band[protected] = 0.0
            _relight_jaw_shadow(fused, observed, jaw_band, clean_skin, zones["chin_front"], cheek_lightness)

    if has_nose:
        nose_mask = np.zeros_like(observed)
        nose_mask[nose_y, nose_x] = True
        cheek = np.zeros_like(observed)
        cheek_zone = (tone_zones or {}).get("ear")
        if cheek_zone is not None and parsings is not None:
            eligible = np.flatnonzero((observed & cheek_zone & ~nose_mask)[ras.ys, ras.xs])
            rr, cc = ras.ys[eligible], ras.xs[eligible]
            # A valid cheek donor needs a skin label in the dominant photograph.
            labels = np.stack([lab[eligible] for lab in label_samples])
            cheek[rr, cc] = np.isin(labels[dominant[rr, cc], np.arange(len(eligible))], [L["face"], L["nose"]])
        fallback = tpl if template is not None else fused
        occ = texel_occlusion if texel_occlusion is not None else np.zeros_like(observed, dtype=np.float32)
        _complete_nose(fused, fallback, obs_rgb, observed, nose_mask, occ, cheek, nose_cavity)
        dominant[nose_mask & ~observed] = -1
        if nose_template_uvs is not None:
            _blend_nose_border(fused, observed, dominant, ras, nose_mask, nose_texels, nose_template_uvs)

    tex = np.clip(fused, 0, 255).astype(np.uint8)
    cov = float(observed[ras.ys, ras.xs].mean())
    return FusedTexture(texture=tex, observed=(observed * 255).astype(np.uint8), source_view=dominant, coverage=cov,
                        synth_lab=synth_lab)
