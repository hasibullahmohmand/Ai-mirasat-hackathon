"""Alibaba HRN full-head 3DMM (BFM face fused with a FLAME-style skull, ears and neck).

The ModelScope ``cv_HRN_head-reconstruction`` checkpoint ships a complete head
morphable model (``ourRefineBFMEye0504_model.mat``, 37,550 vertices) whose 80
identity and 64 expression bases span the face *and* the cranium, ears and
neck, plus a full-head UV atlas and a bald skin template texture. Using this
model (instead of the face-only BFM) is what lets unseen regions follow the
subject's identity rather than an average template.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from backend.config import get_settings

# BFM vertices come first in the HRN head; everything after is skull/ears/neck.
BFM_FACE_VERTS = 35709
# HRN 3DMM units are ~decimetres (Deep3DFaceRecon convention).
UNIT_TO_MM = 100.0

# MediaPipe FaceMesh index for each iBUG-68 landmark (inner points are exact
# semantic matches; jaw points are surface points along the lower face).
MP_TO_IBUG68 = np.array([
    127, 234, 93, 132, 58, 172, 136, 150, 152, 379, 365, 397, 288, 361, 323, 454, 356,
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    168, 197, 5, 4, 75, 97, 2, 326, 305,
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87,
], dtype=np.int64)


@dataclass
class HRNHeadModel:
    mean: np.ndarray        # (N, 3) mm
    id_base: np.ndarray     # (N*3, 80) mm per unit coefficient
    exp_base: np.ndarray    # (N*3, 64)
    faces: np.ndarray       # (F, 3) int32 (render topology, UV seams split)
    uvs: np.ndarray         # (N_split, 2)
    split_to_orig: np.ndarray  # (N_split,) original vertex index for each render vertex
    keypoints68: np.ndarray    # (68,) original vertex indices
    face_region: np.ndarray    # (N,) bool BFM face vertices
    template_texture: np.ndarray  # (S, S, 3) uint8 bald skin atlas in UV space
    hair_mask_uv: np.ndarray      # (S, S) float in UV space
    model_dir: Path

    @property
    def n_vertices(self) -> int:
        return self.mean.shape[0]

    def shape(self, id_coeff: np.ndarray, exp_coeff: np.ndarray | None = None) -> np.ndarray:
        v = self.mean.reshape(-1) + self.id_base @ id_coeff
        if exp_coeff is not None:
            v = v + self.exp_base @ exp_coeff
        return v.reshape(-1, 3)

    def to_render(self, vertices: np.ndarray) -> np.ndarray:
        return np.asarray(vertices)[self.split_to_orig]


def _read_obj_uv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vt, fv, ft = [], [], []
    for line in path.read_text().splitlines():
        if line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            parts = [p.split("/") for p in line.split()[1:4]]
            fv.append([int(p[0]) - 1 for p in parts])
            ft.append([int(p[1]) - 1 for p in parts])
    return np.asarray(vt, np.float32), np.asarray(fv, np.int64), np.asarray(ft, np.int64)


@lru_cache(maxsize=1)
def load_hrn_head_model() -> HRNHeadModel:
    root = get_settings().model_root / "hrn_head"
    mat = loadmat(str(root / "assets" / "3dmm" / "BFM" / "ourRefineBFMEye0504_model.mat"))
    mean = mat["meanshape"].reshape(-1, 3).astype(np.float32) * UNIT_TO_MM
    id_base = mat["idBase"].astype(np.float32) * UNIT_TO_MM
    exp_base = mat["exBase"].astype(np.float32) * UNIT_TO_MM
    keypoints = np.squeeze(mat["keypoints"]).astype(np.int64) - 1

    vt, fv, ft = _read_obj_uv(root / "assets" / "3dmm" / "template_mesh" / "template_ourFull_bfmEyes.obj")
    # Split only vertices that carry several UVs so geometry, texture and glTF share indices.
    pairs = np.stack([fv.reshape(-1), ft.reshape(-1)], axis=1)
    uniq, inverse = np.unique(pairs, axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.int32)
    split_to_orig = uniq[:, 0]
    uvs = vt[uniq[:, 1]]
    # Unreferenced original vertices (if any) are dropped from the render mesh.

    face_region = np.zeros(len(mean), dtype=bool)
    face_region[:BFM_FACE_VERTS] = True

    tex_dir = root / "assets" / "texture"
    bald = cv2.cvtColor(cv2.imread(str(tex_dir / "template_bald_tex_2.jpg")), cv2.COLOR_BGR2RGB)
    # The atlas stores the head in its top square; eyeballs live below it.
    side = bald.shape[1]
    template = bald[:side]
    hair = cv2.imread(str(tex_dir / "hair_mask_male.png"), cv2.IMREAD_UNCHANGED)
    hair = hair[..., 0] if hair.ndim == 3 else hair
    hair = cv2.resize(hair.astype(np.float32) / 255.0, (side, side + side // 4))[:side]

    return HRNHeadModel(
        mean=mean, id_base=id_base, exp_base=exp_base, faces=faces, uvs=uvs,
        split_to_orig=split_to_orig, keypoints68=keypoints, face_region=face_region,
        template_texture=template, hair_mask_uv=hair, model_dir=root,
    )
