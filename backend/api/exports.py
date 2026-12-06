"""Export endpoints (GLB, OBJ+MTL+texture, changes/measurements/metadata JSON, 6-view PNG/PDF, ZIP)."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from PIL import Image

from backend.deformation.measurements import compute_anatomical_measurements
from backend.deformation.morph_targets import apply_nose_deformation, load_tool_specs
from backend.exporters.comparison_sheet import export_comparison_sheet
from backend.exporters.glb import export_glb
from backend.exporters.json_export import (
    export_changes_json,
    export_measurements_json,
    export_metadata_json,
)
from backend.exporters.obj import export_obj_bundle
from backend.geometry.mesh_validation import compute_vertex_normals
from backend.reconstruction.manager import JOB_ID_PATTERN, JobState, get_reconstruction_manager
from backend.schemas.reconstruction import ExportFileEntry, ExportRequest, ExportResponse

router = APIRouter(prefix="/api/export", tags=["exports"])


@router.post("/{job_id}", response_model=ExportResponse)
def export_job_artifacts(job_id: str, req: ExportRequest) -> ExportResponse:
    mgr = get_reconstruction_manager()
    with mgr.artifact_lock:
        job = mgr.get_job(job_id)
        if not job or not job.job_dir or not job.mesh_available or job.status != "completed":
            raise HTTPException(status_code=404, detail=f"Completed mesh not found for job '{job_id}'.")
        export_id = uuid.uuid4().hex[:8]
        root = mgr.settings.outputs_dir / job_id
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".export-", dir=root) as staging:
            directory = Path(staging)
            result = _write_export(job, req, export_id, directory)
            directory.rename(root / export_id)
        return result


def _write_export(job: JobState, req: ExportRequest, export_id: str, out_dir: Path) -> ExportResponse:
    job_id = job.job_id
    assert job.job_dir is not None
    jdir = job.job_dir
    mesh_npz = np.load(jdir / "mesh_data.npz")
    weights_npz = np.load(jdir / "weights_data.npz")
    meta = json.loads((jdir / "metadata.json").read_text(encoding="utf-8"))
    texture_rgb = np.array(Image.open(jdir / "texture.png").convert("RGB"), dtype=np.uint8)

    base_verts = mesh_npz["vertices"].astype(np.float32)
    base_normals = mesh_npz["normals"].astype(np.float32)
    faces = mesh_npz["faces"].astype(np.int32)
    uvs = mesh_npz["uvs"].astype(np.float32)

    tools = load_tool_specs()
    weights_payload = {
        "weights": {t.id: weights_npz[f"w_{t.id}"] for t in tools},
        "anchors": meta["anchors"],
        "midline_deviation_x": weights_npz["midline_deviation_x"],
    }

    # Optional custom scale calibration factor (e.g., user measured real IPD)
    scale_factor = 1.0
    if req.custom_ipd_mm is not None:
        assumed_ipd = meta.get("metadata", {}).get("scale", {}).get("ipd_assumed_mm", 63.0)
        scale_factor = req.custom_ipd_mm / assumed_ipd
    calibrated = bool(meta.get("calibrated") or req.custom_ipd_mm is not None)

    scaled_base = base_verts * scale_factor
    edited_verts, warnings = apply_nose_deformation(
        scaled_base,
        {
            "weights": weights_payload["weights"],
            "anchors": {
                k: [float(c) * scale_factor for c in vals] if k != "nose_len_dir" else vals
                for k, vals in weights_payload["anchors"].items()
            },
            "midline_deviation_x": weights_payload["midline_deviation_x"] * scale_factor,
        },
        req.changes,
        faces=faces,
    )
    edited_normals = compute_vertex_normals(edited_verts, faces, weld_seams=True)

    lm_indices = meta["landmark_indices"]
    measurements = compute_anatomical_measurements(scaled_base, edited_verts, lm_indices)
    measurements["warnings"] = warnings
    measurements["calibrated"] = calibrated

    # 1. original.glb & modified.glb
    orig_glb = out_dir / "original.glb"
    if abs(scale_factor - 1.0) < 1e-4 and (jdir / "original.glb").exists():
        shutil.copy2(jdir / "original.glb", orig_glb)
    else:
        export_glb(orig_glb, scaled_base, faces, uvs, texture_rgb, normals=base_normals)

    mod_glb = out_dir / "modified.glb"
    export_glb(mod_glb, edited_verts, faces, uvs, texture_rgb, normals=edited_normals)

    # 2. model.obj + model.mtl + texture.png (original baseline mesh + texture per F12, plus modified OBJ)
    obj_path, mtl_path, tex_path = export_obj_bundle(
        out_dir, scaled_base, faces, uvs, base_normals, texture_rgb
    )

    # 3. changes.json, measurements.json, metadata.json
    changes_path = export_changes_json(
        out_dir / "changes.json",
        workflow_id=job.workflow_id,
        changes=req.changes,
        calibrated=calibrated,
    )
    meas_path = export_measurements_json(out_dir / "measurements.json", measurements)
    meta_out = dict(meta.get("metadata", {}))
    meta_out["export_id"] = export_id
    meta_out["scale"] = {
        "unit": "mm",
        "calibrated": calibrated,
        "glb_unit": "meters (0.001 * mm)",
    }
    meta_path = export_metadata_json(out_dir / "metadata.json", meta_out)

    # 4. 6-view comparison.png & comparison.pdf
    comp_png, comp_pdf = export_comparison_sheet(
        png_path=out_dir / "comparison.png",
        pdf_path=out_dir / "comparison.pdf",
        base_vertices=scaled_base,
        edited_vertices=edited_verts,
        faces=faces,
        uvs=uvs,
        texture_rgb=texture_rgb,
        workflow_name=job.workflow_name,
        measurements=measurements,
        comparison_sheet_png_base64=req.comparison_sheet_png_base64,
        view_snapshots_base64=req.view_snapshots_base64,
    )

    exported_defs = [
        (orig_glb, "Original Textured 3D Head (GLB)", "Orijinal Dokulu 3D Kafa (GLB)"),
        (mod_glb, "Edited Textured 3D Head (GLB)", "Düzenlenmiş Dokulu 3D Kafa (GLB)"),
        (obj_path, "Wavefront Mesh (OBJ)", "Wavefront Mesh (OBJ)"),
        (mtl_path, "Material Definition (MTL)", "Materyal Dosyası (MTL)"),
        (tex_path, "Photographic Skin Texture (PNG)", "Fotoğrafik Ten Dokusu (PNG)"),
        (changes_path, "Rhinoplasty Sliders (changes.json)", "Burun Değişiklikleri (changes.json)"),
        (meas_path, "Anatomical Measurements (JSON)", "Anatomik Ölçümler (JSON)"),
        (meta_path, "Reconstruction Metadata & Licenses (JSON)", "Model Bilgisi ve Lisanslar (JSON)"),
        (comp_png, "6-View Before/After Sheet (PNG)", "6 Açı Öncesi/Sonrası Pafta (PNG)"),
        (comp_pdf, "6-View Before/After Sheet (PDF)", "6 Açı Öncesi/Sonrası Pafta (PDF)"),
    ]

    zip_name = f"noselab_export_{job_id}.zip"
    zip_path = out_dir / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath, _, _ in exported_defs:
            if fpath.exists():
                zf.write(fpath, arcname=fpath.name)

    entries = [
        ExportFileEntry(
            name=fpath.name,
            label_en=len_str,
            label_tr=ltr_str,
            size_bytes=fpath.stat().st_size,
            download_url=f"/api/export/{job_id}/{export_id}/files/{fpath.name}",
        )
        for fpath, len_str, ltr_str in exported_defs
        if fpath.exists()
    ]

    return ExportResponse(
        job_id=job_id,
        export_id=export_id,
        files=entries,
        bundle_zip_url=f"/api/export/{job_id}/{export_id}/files/{zip_name}",
        measurements=measurements,
    )


@router.get("/{job_id}/{export_id}/files/{filename}")
def download_versioned_export(job_id: str, export_id: str, filename: str) -> FileResponse:
    if not re.fullmatch(r"[0-9a-f]{8}", export_id):
        raise HTTPException(status_code=404, detail="Export not found.")
    return _download_export(job_id, filename, export_id)


@router.get("/{job_id}/files/{filename}")
def download_export_file(job_id: str, filename: str) -> FileResponse:
    # Keep existing links to export files written before versioned exports.
    return _download_export(job_id, filename)


def _download_export(job_id: str, filename: str, export_id: str = "") -> FileResponse:
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Export not found.")
    mgr = get_reconstruction_manager()
    out_dir = (mgr.settings.outputs_dir / job_id / export_id).resolve()
    target = (out_dir / filename).resolve()
    if target.parent != out_dir or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Exported file '{filename}' not found.")
    return FileResponse(target, filename=target.name)
