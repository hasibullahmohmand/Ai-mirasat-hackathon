"""Wavefront OBJ + MTL + texture.png exporter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def export_obj_bundle(
    output_dir: Path,
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    texture_rgb: np.ndarray,
    obj_filename: str = "model.obj",
    mtl_filename: str = "model.mtl",
    tex_filename: str = "texture.png",
) -> tuple[Path, Path, Path]:
    """Write model.obj, model.mtl, and texture.png into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    obj_path = output_dir / obj_filename
    mtl_path = output_dir / mtl_filename
    tex_path = output_dir / tex_filename

    Image.fromarray(np.asarray(texture_rgb, dtype=np.uint8), mode="RGB").save(tex_path, format="PNG")

    mtl_content = "\n".join(
        [
            "# NoseLab Photographic Skin Material",
            "newmtl skin_mat",
            "Ka 1.000 1.000 1.000",
            "Kd 1.000 1.000 1.000",
            "Ks 0.080 0.080 0.080",
            "Ns 28.0",
            "d 1.0",
            "illum 2",
            f"map_Kd {tex_filename}",
            "",
        ]
    )
    mtl_path.write_text(mtl_content, encoding="utf-8")

    lines: list[str] = [
        "# NoseLab Exported Textured Head Mesh (units: mm)",
        f"mtllib {mtl_filename}",
        "o noselab_head",
        "usemtl skin_mat",
    ]
    for vx, vy, vz in vertices_mm:
        lines.append(f"v {vx:.4f} {vy:.4f} {vz:.4f}")
    for u, v in uvs:
        lines.append(f"vt {u:.6f} {v:.6f}")
    for nx, ny, nz in normals:
        lines.append(f"vn {nx:.5f} {ny:.5f} {nz:.5f}")
    for i0, i1, i2 in faces:
        a, b, c = int(i0) + 1, int(i1) + 1, int(i2) + 1
        lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")

    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return obj_path, mtl_path, tex_path
