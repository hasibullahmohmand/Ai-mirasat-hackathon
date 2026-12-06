"""Binary glTF 2.0 (.glb) exporter with embedded photographic PBR texture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


def export_glb(
    output_path: Path,
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    texture_rgb: np.ndarray,
    normals: np.ndarray | None = None,
    scale_to_meters: bool = True,
) -> Path:
    """
    Export a watertight, textured glTF 2.0 binary (.glb) file.
    By default scales millimeter coordinates by 0.001 to standard glTF meters.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices_mm, dtype=np.float32)
    if scale_to_meters:
        verts = verts * 0.001

    img = Image.fromarray(np.asarray(texture_rgb, dtype=np.uint8), mode="RGB")
    material = trimesh.visual.material.PBRMaterial(
        name="SkinPhotographicMaterial",
        baseColorTexture=img,
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        metallicFactor=0.0,
        roughnessFactor=0.68,
    )
    visual = trimesh.visual.TextureVisuals(uv=np.asarray(uvs, dtype=np.float32), material=material)
    mesh = trimesh.Trimesh(
        vertices=verts,
        faces=np.asarray(faces, dtype=np.int32),
        vertex_normals=np.asarray(normals, dtype=np.float32) if normals is not None else None,
        visual=visual,
        process=False,
    )
    glb_bytes = trimesh.exchange.gltf.export_glb(mesh)
    output_path.write_bytes(glb_bytes)
    return output_path
