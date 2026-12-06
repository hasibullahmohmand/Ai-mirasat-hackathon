"""Canonical anatomical 3D head topology (with FLAME2023_Open auto-loading when present)."""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from backend.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class CanonicalHeadTemplate:
    topology_id: str
    vertices: np.ndarray  # (N, 3) float32 in millimeters, +Y up, +Z forward, +X anatomical left
    faces: np.ndarray  # (F, 3) int32
    uvs: np.ndarray  # (N, 2) float32 in [0, 1]
    uv_faces: np.ndarray  # (F, 3) int32
    landmark_indices: dict[str, int]
    face_mask: np.ndarray  # (N,) bool: front facial/nasal observation core
    cranium_mask: np.ndarray  # (N,) bool: back/sides/neck template completion region


def _gaussian2d(x: np.ndarray, y: np.ndarray, x0: float, y0: float, sx: float, sy: float) -> np.ndarray:
    return np.exp(-0.5 * (((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2))


def _build_procedural_anatomical_head() -> CanonicalHeadTemplate:
    """
    Construct a high-resolution, anatomically sculpted canonical full-head mesh (~10k vertices)
    in millimeters (+X anatomical left / viewer right, +Y up, +Z forward).
    Vertex grid is non-uniformly concentrated around the nose and central face for crisp
    surgical deformation and multi-view texture projection without faceted artifacts.
    """
    # Non-uniform angular grid for azimuth theta in [-pi, pi], concentrated around theta=0 (face/nose)
    # Use smooth monotonic warp: theta(u) = pi * (0.45*u + 0.55*u^3) for u in [-1, 1]
    n_u = 128  # azimuth segments (closed seam by duplicating UV column or wrapping faces cleanly)
    n_v = 96   # elevation segments from neck base to cranial vertex

    u_lin = np.linspace(-1.0, 1.0, n_u, endpoint=False)
    # Non-uniform azimuth spacing: denser near frontal midline (theta=0) for nose/eyes/lips
    theta_vals = np.pi * (0.35 * u_lin + 0.65 * (u_lin ** 3))

    # Elevation phi from -pi/2 (neck bottom / under-chin) to +pi/2 (crown), denser on midface [-0.35..0.35]
    v_lin = np.linspace(-1.0, 1.0, n_v)
    phi_vals = (np.pi * 0.48) * (0.55 * v_lin + 0.45 * (v_lin ** 3))

    # Build grid [n_v, n_u]
    TH, PH = np.meshgrid(theta_vals, phi_vals)

    # Base cranial ellipsoid in mm (~148mm width, ~220mm height, ~190mm AP depth)
    rx = 74.0
    ry = 110.0
    rz = 94.0

    # Taper jaw & neck downward cleanly
    sin_p = np.sin(PH)
    cos_p = np.cos(PH)
    sin_t = np.sin(TH)
    cos_t = np.cos(TH)

    # Jaw/chin narrowing below eye level (sin_p < 0)
    lower_taper = np.where(sin_p < 0.0, 1.0 - 0.34 * np.clip(-sin_p, 0.0, 0.85) ** 1.35, 1.0)
    # Neck cylindrical transition below chin (PH < -0.98 rad)
    neck_blend = np.clip((-PH - 0.92) / 0.55, 0.0, 1.0)

    X = rx * cos_p * sin_t * lower_taper
    Y = ry * sin_p
    Z = rz * cos_p * cos_t * (1.0 - 0.14 * np.clip(-sin_p, 0.0, 0.9))

    # Pull neck down smoothly at bottom poles & keep cylindrical neck shape
    neck_r_x = 56.0
    neck_r_z = 58.0
    X = X * (1.0 - neck_blend) + (neck_r_x * sin_t) * neck_blend
    Z = Z * (1.0 - neck_blend) + (neck_r_z * cos_t - 16.0) * neck_blend
    Y = Y - 22.0 * neck_blend

    # Frontal facial parameter coordinates (ang_x ~ X_mm on face, Y_mm on face)
    front_mask = np.clip((cos_t - 0.15) / 0.85, 0.0, 1.0) * np.clip(1.0 - neck_blend, 0.0, 1.0)

    # --- Sculpt anatomical facial features on frontal mask (millimeters) ---
    # 1. Forehead & brow ridge (y ~ +38..+75 mm)
    brow_ridge = 5.5 * _gaussian2d(X, Y, 0.0, 36.0, 44.0, 11.0) * front_mask
    glabella_bump = 2.5 * _gaussian2d(X, Y, 0.0, 34.0, 12.0, 9.0) * front_mask

    # 2. Orbital eye sockets (depressed around (+/- 31.5 mm, +23 mm)) + subtle eyeball bulge inside
    orbit_r = -9.5 * _gaussian2d(X, Y, -31.5, 22.0, 16.0, 11.0) * front_mask
    orbit_l = -9.5 * _gaussian2d(X, Y, 31.5, 22.0, 16.0, 11.0) * front_mask
    eyeball_r = 4.8 * _gaussian2d(X, Y, -31.5, 22.0, 8.2, 6.2) * front_mask
    eyeball_l = 4.8 * _gaussian2d(X, Y, 31.5, 22.0, 8.2, 6.2) * front_mask

    # 3. Cheekbones / malar prominence (+/- 44 mm, +2 mm)
    cheek_r = 6.5 * _gaussian2d(X, Y, -44.0, 2.0, 18.0, 16.0) * front_mask
    cheek_l = 6.5 * _gaussian2d(X, Y, 44.0, 2.0, 18.0, 16.0) * front_mask

    # 4. Anatomical Nose Pyramid (radix y=+24, tip y=-12, subnasale y=-23)
    # Radix depression between eyes
    radix_dip = -2.2 * _gaussian2d(X, Y, 0.0, 23.0, 9.0, 7.0) * front_mask
    # Nasal dorsal bridge ridge running from y=+22 down to y=-11
    y_bridge = np.clip((Y - (-12.0)) / (22.0 - (-12.0)), 0.0, 1.0)
    in_nose_y = _gaussian2d(X * 0.0, Y, 0.0, 5.0, 1.0, 18.0)
    bridge_width_profile = 7.2 + 3.0 * (1.0 - y_bridge)  # slightly wider near tip
    bridge_profile_z = (
        11.0 * (1.0 - y_bridge) ** 0.75 + 7.5 * np.sin(np.pi * y_bridge)
    ) * np.exp(-0.5 * (X / bridge_width_profile) ** 2) * in_nose_y * front_mask

    # Nasal tip dome (pronasale at X=0, Y=-11.5)
    tip_dome = 16.8 * _gaussian2d(X, Y, 0.0, -11.5, 10.2, 9.5) * front_mask
    # Supratip gentle transition just above tip
    supratip_trough = -1.3 * _gaussian2d(X, Y, 0.0, -3.5, 8.5, 4.5) * front_mask
    # Columella & subnasale base
    columella = 7.2 * _gaussian2d(X, Y, 0.0, -19.0, 4.8, 5.5) * front_mask
    # Bilateral alar wings (nasal sidewalls / nostrils around X=+/-14.5, Y=-15.5)
    alar_r = 8.4 * _gaussian2d(X, Y, -13.8, -15.5, 6.2, 6.0) * front_mask
    alar_l = 8.4 * _gaussian2d(X, Y, 13.8, -15.5, 6.2, 6.0) * front_mask
    # Subtle nostril recesses below alar rim
    nostril_r = -3.4 * _gaussian2d(X, Y, -8.2, -18.5, 3.6, 2.8) * front_mask
    nostril_l = -3.4 * _gaussian2d(X, Y, 8.2, -18.5, 3.6, 2.8) * front_mask

    # 5. Mouth, upper/lower lips, philtrum & mentolabial sulcus
    philtrum_groove = -2.2 * _gaussian2d(X, Y, 0.0, -28.0, 3.8, 5.0) * front_mask
    upper_lip = 7.4 * _gaussian2d(X, Y, 0.0, -36.5, 19.5, 5.2) * front_mask
    mouth_fissure = -3.8 * _gaussian2d(X, Y, 0.0, -41.5, 22.0, 2.2) * front_mask
    lower_lip = 7.8 * _gaussian2d(X, Y, 0.0, -47.0, 17.5, 5.4) * front_mask
    mentolabial = -4.0 * _gaussian2d(X, Y, 0.0, -56.5, 18.0, 4.5) * front_mask
    chin_prom = 8.5 * _gaussian2d(X, Y, 0.0, -70.0, 18.5, 12.0) * front_mask

    # 6. Subtle ears on +/- X sides (theta near +/- pi/2)
    ear_r = 9.5 * _gaussian2d(TH, Y, -np.pi * 0.52, 2.0, 0.12, 22.0)
    ear_l = 9.5 * _gaussian2d(TH, Y, np.pi * 0.52, 2.0, 0.12, 22.0)

    Z_sculpted = (
        Z
        + brow_ridge
        + glabella_bump
        + orbit_r
        + orbit_l
        + eyeball_r
        + eyeball_l
        + cheek_r
        + cheek_l
        + radix_dip
        + bridge_profile_z
        + tip_dome
        + supratip_trough
        + columella
        + alar_r
        + alar_l
        + nostril_r
        + nostril_l
        + philtrum_groove
        + upper_lip
        + mouth_fissure
        + lower_lip
        + mentolabial
        + chin_prom
    )
    X_sculpted = X - ear_r + ear_l

    # Flatten vertices and build clean closed cylindrical topology with explicit UV seam column
    # Duplicate the back-of-head seam column (theta = -pi and +pi) so UV u=0 and u=1 never wrap across faces!
    n_u_seam = n_u + 1
    theta_seam = np.append(theta_vals, np.pi)

    def _close_seam(arr: np.ndarray) -> np.ndarray:
        return np.concatenate([arr, arr[:, :1]], axis=1)

    Xs = _close_seam(X_sculpted)
    Ys = _close_seam(Y)
    Zs = _close_seam(Z_sculpted)

    vertices = np.stack([Xs, Ys, Zs], axis=-1).reshape(-1, 3).astype(np.float32)

    # Smooth UV layout: u maps azimuth theta from [-pi..pi] -> [0.02..0.98]
    # with extra UV space allocated to frontal face [-pi/2 .. +pi/2] -> [0.20 .. 0.80]
    THs = np.broadcast_to(theta_seam[None, :], (n_v, n_u_seam))
    PHs = np.broadcast_to(phi_vals[:, None], (n_v, n_u_seam))

    u_uv = 0.5 + 0.48 * (THs / np.pi) * (0.65 + 0.35 * np.cos(THs * 0.5))
    # Map elevation phi to v in [0.05..0.95] (v=1 top of texture)
    v_uv = 0.5 + 0.46 * (PHs / (np.pi * 0.48))
    uvs = np.stack([u_uv, v_uv], axis=-1).reshape(-1, 2).astype(np.float32)
    uvs = np.clip(uvs, 0.01, 0.99)

    # Build triangle indices
    faces_list: list[list[int]] = []
    for r in range(n_v - 1):
        for c in range(n_u_seam - 1):
            v00 = r * n_u_seam + c
            v01 = r * n_u_seam + (c + 1)
            v10 = (r + 1) * n_u_seam + c
            v11 = (r + 1) * n_u_seam + (c + 1)
            # Counter-clockwise outward facing normals (+Z facing)
            faces_list.append([v00, v01, v11])
            faces_list.append([v00, v11, v10])

    # Cap top crown & neck base cleanly around ring centerpoints
    crown_center_idx = len(vertices)
    crown_center = np.array([[0.0, float(np.max(vertices[:, 1])) + 2.0, -8.0]], dtype=np.float32)
    neck_center_idx = len(vertices) + 1
    neck_center = np.array([[0.0, float(np.min(vertices[:, 1])), -16.0]], dtype=np.float32)

    vertices = np.vstack([vertices, crown_center, neck_center])
    uvs = np.vstack([uvs, np.array([[0.5, 0.98], [0.5, 0.02]], dtype=np.float32)])

    top_row = n_v - 1
    for c in range(n_u_seam - 1):
        v0 = top_row * n_u_seam + c
        v1 = top_row * n_u_seam + (c + 1)
        faces_list.append([v0, v1, crown_center_idx])
        b0 = c
        b1 = c + 1
        faces_list.append([b1, b0, neck_center_idx])

    faces = np.array(faces_list, dtype=np.int32)
    uv_faces = faces.copy()

    # Exact landmark vertex assignment by nearest anatomical target on the sculpted head
    target_coords: dict[str, tuple[float, float, float]] = {
        "forehead_top": (0.0, 68.0, 74.0),
        "glabella": (0.0, 34.0, 96.0),
        "nasion": (0.0, 23.0, 95.0),
        "dorsum_upper": (0.0, 12.0, 102.0),
        "dorsum_mid": (0.0, 2.0, 108.0),
        "supratip": (0.0, -4.0, 111.0),
        "nose_tip": (0.0, -11.5, 116.0),
        "columella_mid": (0.0, -17.0, 107.0),
        "subnasale": (0.0, -21.5, 100.0),
        "alar_right": (-16.0, -15.5, 99.0),
        "alar_left": (16.0, -15.5, 99.0),
        "nostril_right": (-9.0, -18.0, 101.0),
        "nostril_left": (9.0, -18.0, 101.0),
        "bridge_right": (-9.0, 6.0, 98.0),
        "bridge_left": (9.0, 6.0, 98.0),
        "eye_right_outer": (-45.0, 22.0, 77.0),
        "eye_right_inner": (-18.0, 22.0, 86.0),
        "eye_left_inner": (18.0, 22.0, 86.0),
        "eye_left_outer": (45.0, 22.0, 77.0),
        "cheek_right": (-58.0, 0.0, 56.0),
        "cheek_left": (58.0, 0.0, 56.0),
        "mouth_right": (-24.0, -41.0, 85.0),
        "mouth_left": (24.0, -41.0, 85.0),
        "upper_lip": (0.0, -36.5, 95.0),
        "lower_lip": (0.0, -47.0, 94.0),
        "chin": (0.0, -70.0, 81.0),
    }
    landmark_indices: dict[str, int] = {}
    for name, tgt in target_coords.items():
        dists = np.linalg.norm(vertices - np.array(tgt, dtype=np.float32), axis=1)
        landmark_indices[name] = int(np.argmin(dists))

    # Calibrate IPD (midpoint between right inner/outer and left inner/outer eye landmarks) to exact 63.0 mm
    r_eye = 0.5 * (
        vertices[landmark_indices["eye_right_outer"]]
        + vertices[landmark_indices["eye_right_inner"]]
    )
    l_eye = 0.5 * (
        vertices[landmark_indices["eye_left_outer"]]
        + vertices[landmark_indices["eye_left_inner"]]
    )
    current_ipd = float(np.linalg.norm(l_eye - r_eye))
    if current_ipd > 1e-3:
        scale = 63.0 / current_ipd
        vertices *= scale

    face_mask = (vertices[:, 2] > 18.0) & (vertices[:, 1] > -88.0) & (vertices[:, 1] < 85.0)
    cranium_mask = ~face_mask

    return CanonicalHeadTemplate(
        topology_id="noselab_canonical_v1",
        vertices=vertices,
        faces=faces,
        uvs=uvs,
        uv_faces=uv_faces,
        landmark_indices=landmark_indices,
        face_mask=face_mask,
        cranium_mask=cranium_mask,
    )


def _load_flame_obj(path: Path) -> CanonicalHeadTemplate:
    # The OBJ has separate position and UV indices. Split only UV seams so that
    # the renderer, texture projector, and glTF all use the same triangle indices.
    import trimesh
    from scipy.spatial import cKDTree

    mesh = trimesh.load(path, process=False)
    original = np.asarray([
        [float(x) for x in line.split()[1:4]]
        for line in path.read_text().splitlines() if line.startswith("v ")
    ])
    # These anatomical anchors refer to the original FLAME 5023 vertex ordering.
    indices = {
        "forehead_top": 3550, "glabella": 3704, "nasion": 3553,
        "dorsum_upper": 3518, "dorsum_mid": 3548, "supratip": 3521,
        "nose_tip": 3564, "columella_mid": 3575, "subnasale": 3556,
        "alar_right": 3092, "nostril_right": 2752, "bridge_right": 2195,
        "eye_right_outer": 2424, "eye_right_inner": 3589, "cheek_right": 2211,
        "mouth_right": 2715, "upper_lip": 3546, "lower_lip": 3511, "chin": 3400,
    }
    vertex_tree = cKDTree(mesh.vertices)
    landmarks = {}
    for name, idx in indices.items():
        xyz = original[idx]
        landmarks[name] = int(vertex_tree.query(xyz)[1])
        if name.endswith("_right") or name.startswith("eye_right"):
            landmarks[name.replace("right", "left")] = int(vertex_tree.query(xyz * [-1, 1, 1])[1])
    vertices = ((mesh.vertices - [0., 1.50, -0.02]) * 1000.).astype(np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    mask = (vertices[:, 2] > 18.) & (vertices[:, 1] > -85.)
    return CanonicalHeadTemplate(
        topology_id="flame_full_uv", vertices=vertices, faces=faces,
        uvs=np.asarray(mesh.visual.uv, dtype=np.float32), uv_faces=faces,
        landmark_indices=landmarks, face_mask=mask, cranium_mask=~mask,
    )


def _try_load_flame_template() -> CanonicalHeadTemplate | None:
    """Load FLAME2023_Open / FLAME2023 / FLAME2020 pickle if installed under MODEL_ROOT/flame/."""
    settings = get_settings()
    flame_root = settings.model_root / "flame"
    candidates = [
        flame_root / "FLAME2023_Open" / "flame2023_Open.pkl",
        flame_root / "FLAME2023" / "flame2023.pkl",
        flame_root / "FLAME2020" / "generic_model.pkl",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            try:
                with open(path, "rb") as f:
                    data = pickle.load(f, encoding="latin1")
                v_template = np.asarray(data["v_template"], dtype=np.float32) * 1000.0  # m -> mm
                faces = np.asarray(data["f"], dtype=np.int32)
                # Build frontal spherical UV if UV coordinates absent
                x, y, z = v_template[:, 0], v_template[:, 1], v_template[:, 2]
                theta = np.arctan2(x, np.maximum(z, -200.0))
                u = np.clip(0.5 + 0.45 * (theta / np.pi), 0.02, 0.98)
                y_min, y_max = float(np.min(y)), float(np.max(y))
                v = np.clip((y - y_min) / max(1e-3, y_max - y_min) * 0.9 + 0.05, 0.02, 0.98)
                uvs = np.stack([u, v], axis=-1).astype(np.float32)
                # Center origin cleanly
                v_template -= np.mean(v_template, axis=0, keepdims=True)
                target_coords = {
                    "forehead_top": (0.0, 68.0, 74.0),
                    "glabella": (0.0, 34.0, 96.0),
                    "nasion": (0.0, 23.0, 95.0),
                    "dorsum_upper": (0.0, 12.0, 102.0),
                    "dorsum_mid": (0.0, 2.0, 108.0),
                    "supratip": (0.0, -4.0, 111.0),
                    "nose_tip": (0.0, -11.5, 116.0),
                    "columella_mid": (0.0, -17.0, 107.0),
                    "subnasale": (0.0, -21.5, 100.0),
                    "alar_right": (-16.0, -15.5, 99.0),
                    "alar_left": (16.0, -15.5, 99.0),
                    "nostril_right": (-9.0, -18.0, 101.0),
                    "nostril_left": (9.0, -18.0, 101.0),
                    "bridge_right": (-9.0, 6.0, 98.0),
                    "bridge_left": (9.0, 6.0, 98.0),
                    "eye_right_outer": (-45.0, 22.0, 77.0),
                    "eye_right_inner": (-18.0, 22.0, 86.0),
                    "eye_left_inner": (18.0, 22.0, 86.0),
                    "eye_left_outer": (45.0, 22.0, 77.0),
                    "cheek_right": (-58.0, 0.0, 56.0),
                    "cheek_left": (58.0, 0.0, 56.0),
                    "mouth_right": (-24.0, -41.0, 85.0),
                    "mouth_left": (24.0, -41.0, 85.0),
                    "upper_lip": (0.0, -36.5, 95.0),
                    "lower_lip": (0.0, -47.0, 94.0),
                    "chin": (0.0, -70.0, 81.0),
                }
                # Match landmarks by normalized head bounding box
                vmin, vmax = v_template.min(axis=0), v_template.max(axis=0)
                center_scale = np.array([148.0, 220.0, 190.0], dtype=np.float32) / np.maximum(
                    vmax - vmin, 1e-3
                )
                v_norm = v_template * center_scale
                lm_idx: dict[str, int] = {}
                for name, tgt in target_coords.items():
                    dists = np.linalg.norm(v_norm - np.array(tgt, dtype=np.float32), axis=1)
                    lm_idx[name] = int(np.argmin(dists))

                face_mask = v_template[:, 2] > np.percentile(v_template[:, 2], 45)
                logger.info("Loaded FLAME template from %s (%d vertices)", path, len(v_template))
                return CanonicalHeadTemplate(
                    topology_id="flame_5023",
                    vertices=v_template,
                    faces=faces,
                    uvs=uvs,
                    uv_faces=faces.copy(),
                    landmark_indices=lm_idx,
                    face_mask=face_mask,
                    cranium_mask=~face_mask,
                )
            except Exception as exc:
                logger.warning("Failed loading FLAME pickle %s (%s); using procedural canonical head.", path, exc)
    return None


@lru_cache(maxsize=2)
def load_canonical_head(prefer_flame: bool = False) -> CanonicalHeadTemplate:
    """Return a clean canonical head template (FLAME if requested & installed, else NoseLab high-res canonical head)."""
    if prefer_flame:
        obj = get_settings().third_party_dir / "pixel3dmm" / "assets" / "head_template.obj"
        if obj.is_file():
            return _load_flame_obj(obj)
        flame = _try_load_flame_template()
        if flame is not None:
            return flame
    return _build_procedural_anatomical_head()
