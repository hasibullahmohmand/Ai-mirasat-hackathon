"""Six-view Before/After comparison sheet (PNG + PDF) exporter."""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as rl_canvas


STANDARD_VIEWS: list[tuple[str, str, float, float]] = [
    ("front", "Front 0° / Ön 0°", 0.0, 0.0),
    ("right_diagonal", "Right +45° / Sağ +45°", 45.0, 0.0),
    ("right_profile", "Right +90° / Sağ +90°", 90.0, 0.0),
    ("left_diagonal", "Left -45° / Sol -45°", -45.0, 0.0),
    ("left_profile", "Left -90° / Sol -90°", -90.0, 0.0),
    ("bottom", "Bottom / Alt", 0.0, 62.0),
]


def _render_mesh_view_software(
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    texture_rgb: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    width: int = 360,
    height: int = 380,
) -> np.ndarray:
    """
    Fast software orthographic-perspective painter's-algorithm renderer producing a clean
    textured thumbnail when frontend WebGL snapshots are not passed in.
    """
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    cy = math.cos(math.radians(-yaw_deg))
    sy = math.sin(math.radians(-yaw_deg))
    cp = math.cos(math.radians(-pitch_deg))
    sp = math.sin(math.radians(-pitch_deg))

    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    R = Rx @ Ry

    v_rot = vertices @ R.T
    # Simple studio perspective projection
    cam_dist = 460.0
    focal = 780.0
    z_cam = cam_dist - v_rot[:, 2]
    z_safe = np.maximum(z_cam, 20.0)
    px = width * 0.5 + focal * (v_rot[:, 0] / z_safe)
    py = height * 0.52 - focal * (v_rot[:, 1] / z_safe)

    # Triangle depth & simple shading
    v0 = v_rot[faces[:, 0]]
    v1 = v_rot[faces[:, 1]]
    v2 = v_rot[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-6)
    fn /= fn_len
    # Backface culling & painter sort
    front_tris = np.where(fn[:, 2] > -0.05)[0]
    tri_z = (z_cam[faces[front_tris, 0]] + z_cam[faces[front_tris, 1]] + z_cam[faces[front_tris, 2]]) / 3.0
    order = front_tris[np.argsort(-tri_z)]

    th, tw = texture_rgb.shape[:2]
    uv_px_x = np.clip((uvs[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
    uv_px_y = np.clip(((1.0 - uvs[:, 1]) * (th - 1)).astype(np.int32), 0, th - 1)
    v_col = texture_rgb[uv_px_y, uv_px_x].astype(np.float32)

    light_dir = np.array([0.25, 0.35, 0.90], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    pts_2d = np.stack([px, py], axis=-1).astype(np.int32)

    for tid in order:
        i0, i1, i2 = faces[tid]
        lam = max(0.32, float(np.dot(fn[tid], light_dir)))
        shade = 0.55 + 0.55 * lam
        c = np.clip(((v_col[i0] + v_col[i1] + v_col[i2]) / 3.0) * shade, 0, 255).astype(np.uint8)
        poly = np.array([pts_2d[i0], pts_2d[i1], pts_2d[i2]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, poly, color=(int(c[0]), int(c[1]), int(c[2])))

    return canvas


def _decode_base64_image(b64_str: str) -> Image.Image | None:
    try:
        if "," in b64_str:
            b64_str = b64_str.split(",", 1)[1]
        raw = base64.b64decode(b64_str)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return None


def export_comparison_sheet(
    png_path: Path,
    pdf_path: Path,
    base_vertices: np.ndarray,
    edited_vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    texture_rgb: np.ndarray,
    workflow_name: str,
    measurements: dict,
    comparison_sheet_png_base64: str | None = None,
    view_snapshots_base64: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    """
    Create a 6-view Before / After comparison sheet as PNG and PDF.
    Uses frontend-captured WebGL views when provided, otherwise renders cleanly on the backend.
    """
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    if comparison_sheet_png_base64:
        img = _decode_base64_image(comparison_sheet_png_base64)
        if img is not None:
            img.save(png_path, format="PNG")
            _write_pdf_from_image(png_path, pdf_path)
            return png_path, pdf_path

    cell_w, cell_h = 340, 340
    cols = 3
    rows = 2
    pad = 22
    header_h = 84
    footer_h = 68

    pair_w = cell_w * 2 + 12
    sheet_w = cols * pair_w + (cols + 1) * pad
    sheet_h = header_h + rows * (cell_h + 44) + (rows + 1) * pad + footer_h

    sheet = Image.new("RGB", (sheet_w, sheet_h), (11, 17, 23))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    # Header
    draw.text(
        (pad, 20),
        f"NoseLab Clinical Simulation — 6-View Before / After Sheet ({workflow_name})",
        fill=(241, 245, 249),
        font=font,
    )
    orig_m = measurements.get("original", {})
    edit_m = measurements.get("modified", {})
    summary_line = (
        f"Nasofrontal: {orig_m.get('nasofrontal_angle_deg', 0):.1f}° -> {edit_m.get('nasofrontal_angle_deg', 0):.1f}°  |  "
        f"Nasolabial: {orig_m.get('nasolabial_angle_deg', 0):.1f}° -> {edit_m.get('nasolabial_angle_deg', 0):.1f}°  |  "
        f"Projection: {orig_m.get('tip_projection_mm', 0):.1f} -> {edit_m.get('tip_projection_mm', 0):.1f} mm  |  "
        f"Max Disp: {edit_m.get('max_displacement_mm', 0):.2f} mm"
    )
    draw.text((pad, 48), summary_line, fill=(34, 211, 238), font=font)

    snaps = view_snapshots_base64 or {}
    for idx, (view_id, label, yaw, pitch) in enumerate(STANDARD_VIEWS):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (pair_w + pad)
        y0 = header_h + pad + r * (cell_h + 44 + pad)

        draw.text((x0, y0), label, fill=(226, 232, 240), font=font)

        before_key = f"{view_id}_before"
        after_key = f"{view_id}_after"
        before_img = _decode_base64_image(snaps[before_key]) if before_key in snaps else None
        after_img = _decode_base64_image(snaps[after_key]) if after_key in snaps else None

        if before_img is None:
            arr_b = _render_mesh_view_software(
                base_vertices, faces, uvs, texture_rgb, yaw, pitch, cell_w, cell_h
            )
            before_img = Image.fromarray(arr_b)
        else:
            before_img = before_img.resize((cell_w, cell_h), Image.Resampling.LANCZOS)

        if after_img is None:
            arr_a = _render_mesh_view_software(
                edited_vertices, faces, uvs, texture_rgb, yaw, pitch, cell_w, cell_h
            )
            after_img = Image.fromarray(arr_a)
        else:
            after_img = after_img.resize((cell_w, cell_h), Image.Resampling.LANCZOS)

        img_y = y0 + 22
        sheet.paste(before_img, (x0, img_y))
        sheet.paste(after_img, (x0 + cell_w + 12, img_y))

        draw.rectangle([x0 + 8, img_y + 8, x0 + 96, img_y + 28], fill=(15, 23, 42))
        draw.text((x0 + 14, img_y + 12), "BEFORE / ONCESI", fill=(148, 163, 184), font=font)

        ax = x0 + cell_w + 12
        draw.rectangle([ax + 8, img_y + 8, ax + 96, img_y + 28], fill=(8, 145, 178))
        draw.text((ax + 14, img_y + 12), "AFTER / SONRASI", fill=(255, 255, 255), font=font)

    draw.text(
        (pad, sheet_h - 36),
        "Simulated visualization for clinical consultation & competition evaluation. Scale estimated from IPD=63mm unless calibrated.",
        fill=(148, 163, 184),
        font=font,
    )
    sheet.save(png_path, format="PNG")
    _write_pdf_from_image(png_path, pdf_path)
    return png_path, pdf_path


def _write_pdf_from_image(png_path: Path, pdf_path: Path) -> None:
    with Image.open(png_path) as im:
        iw, ih = im.size
    page_w, page_h = landscape(A4)
    c = rl_canvas.Canvas(str(pdf_path), pagesize=(page_w, page_h))
    margin = 18
    avail_w = page_w - 2 * margin
    avail_h = page_h - 2 * margin
    scale = min(avail_w / iw, avail_h / ih)
    dw = iw * scale
    dh = ih * scale
    x = (page_w - dw) * 0.5
    y = (page_h - dh) * 0.5
    c.drawImage(ImageReader(str(png_path)), x, y, width=dw, height=dh)
    c.showPage()
    c.save()
