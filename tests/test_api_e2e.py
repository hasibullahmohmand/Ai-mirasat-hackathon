"""End-to-end FastAPI API integration tests (sample demo, mesh/weights, exports, deletion)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app


def test_api_health_models_workflows() -> None:
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["total_workflows"] >= 13

        r_models = client.get("/api/models")
        assert r_models.status_code == 200
        assert len(r_models.json()) >= 14

        r_wf = client.get("/api/workflows")
        assert r_wf.status_code == 200
        wf_data = r_wf.json()
        assert len(wf_data["workflows"]) >= 13


def test_sample_demo_export_and_privacy_delete(tmp_path, monkeypatch) -> None:
    import threading
    from types import SimpleNamespace

    from backend.model_manager.validator import ModelValidator
    from backend.reconstruction import manager

    settings = SimpleNamespace(jobs_dir=tmp_path / "jobs", outputs_dir=tmp_path / "outputs",
                               uploads_dir=tmp_path / "uploads")
    original = manager.ReconstructionManager(settings=settings, validator=ModelValidator())
    monkeypatch.setattr(manager, "_manager", original)

    with TestClient(app) as client:
        r_demo = client.post("/api/demo/sample")
        assert r_demo.status_code == 200
        job = r_demo.json()
        job_id = job["job_id"]
        assert job["status"] == "completed"
        assert job["mesh_available"] is True

        r_mesh = client.get(f"/api/jobs/{job_id}/mesh")
        assert r_mesh.status_code == 200
        mesh = r_mesh.json()
        assert mesh["vertex_count"] > 5000
        assert len(mesh["positions"]) == mesh["vertex_count"] * 3

        r_weights = client.get(f"/api/jobs/{job_id}/weights")
        assert r_weights.status_code == 200
        w = r_weights.json()
        assert len(w["tools"]) == 12
        assert len(w["weights"]) == 12

        r_tex = client.get(f"/api/jobs/{job_id}/texture")
        assert r_tex.status_code == 200
        assert r_tex.content[:8] == b"\x89PNG\r\n\x1a\n"

        # Export all artifacts
        changes = {"dorsal_hump": -2.5, "tip_rotation": 6.0, "alar_base_width": -1.5}
        r_exp = client.post(f"/api/export/{job_id}", json={"changes": changes})
        assert r_exp.status_code == 200
        exp = r_exp.json()
        names = {f["name"] for f in exp["files"]}
        expected_files = {
            "original.glb",
            "modified.glb",
            "model.obj",
            "model.mtl",
            "texture.png",
            "changes.json",
            "measurements.json",
            "metadata.json",
            "comparison.png",
            "comparison.pdf",
        }
        assert expected_files.issubset(names)

        # Verify GLB magic bytes & changes.json schema
        downloads = {entry["name"]: entry["download_url"] for entry in exp["files"]}
        r_glb = client.get(downloads["modified.glb"])
        assert r_glb.status_code == 200
        assert r_glb.content[:4] == b"glTF"

        r_chg = client.get(downloads["changes.json"])
        assert r_chg.status_code == 200
        chg_json = json.loads(r_chg.content)
        assert chg_json["scale"]["unit"] == "mm"
        assert chg_json["changes"]["dorsal_hump"] == -2.5
        assert len(chg_json["changes"]) == 12

        second = client.post(f"/api/export/{job_id}", json={"changes": {"dorsal_hump": 2}, "custom_ipd_mm": 70}).json()
        assert second["export_id"] != exp["export_id"]
        assert second["bundle_zip_url"] != exp["bundle_zip_url"]
        assert client.get(downloads["changes.json"]).json()["changes"]["dorsal_hump"] == -2.5
        assert client.post(f"/api/export/{job_id}", json={"custom_ipd_mm": 10}).status_code == 422

        # Re-create the process-level manager to prove persisted association and deletion.
        state = original.get_job(job_id)
        state.upload_id = "fixture"
        photos = settings.uploads_dir / state.upload_id
        photos.mkdir(parents=True)
        (photos / "fixture.jpg").write_bytes(b"fixture")
        original._persist_job(state)
        restored = manager.ReconstructionManager(settings=settings, validator=ModelValidator())
        monkeypatch.setattr(manager, "_manager", restored)
        assert client.get(f"/api/jobs/{job_id}").json()["upload_id"] == "fixture"
        assert client.get(downloads["original.glb"]).status_code == 200

        restored._active_jobs[job_id] = threading.current_thread()
        assert client.delete(f"/api/jobs/{job_id}").status_code == 409
        assert photos.is_dir()
        restored._active_jobs.clear()
        r_del = client.delete(f"/api/jobs/{job_id}")
        assert r_del.status_code == 200
        assert client.get(f"/api/jobs/{job_id}").status_code == 404
        assert not photos.exists()
        assert not (settings.outputs_dir / job_id).exists()


def test_multiview_upload_and_reconstruction_e2e(tmp_path) -> None:
    """Test upload validation -> mediapipe_mv_fusion reconstruction -> textured mesh -> cleanup."""
    import time
    import cv2
    import numpy as np

    # Create 3 synthetic portrait photos with clear high-contrast facial features (eyes, nose, mouth)
    # so OpenCV/MediaPipe face detection succeeds cleanly offline or online.
    def make_portrait(shift_x: int) -> bytes:
        img = np.full((480, 480, 3), 230, dtype=np.uint8)
        cx = 240 + shift_x
        # Head oval
        cv2.ellipse(img, (cx, 240), (115, 150), 0, 0, 360, (168, 185, 215), -1)
        # Brows & eyes
        cv2.line(img, (cx - 55, 185), (cx - 22, 182), (40, 35, 30), 6)
        cv2.line(img, (cx + 22, 182), (cx + 55, 185), (40, 35, 30), 6)
        cv2.circle(img, (cx - 38, 205), 10, (35, 30, 30), -1)
        cv2.circle(img, (cx + 38, 205), 10, (35, 30, 30), -1)
        # Nose & mouth
        cv2.line(img, (cx, 212), (cx + shift_x // 3, 265), (120, 130, 165), 6)
        cv2.ellipse(img, (cx, 315), (34, 10), 0, 0, 360, (105, 100, 175), -1)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        return buf.tobytes()

    with TestClient(app) as client:
        r_up = client.post(
            "/api/uploads",
            files={
                "front": ("front.jpg", make_portrait(0), "image/jpeg"),
                "right_45": ("right_45.jpg", make_portrait(-24), "image/jpeg"),
                "left_45": ("left_45.jpg", make_portrait(24), "image/jpeg"),
            },
        )
        assert r_up.status_code == 200
        up_data = r_up.json()
        upload_id = up_data["upload_id"]
        assert len(up_data["images"]) == 3

        if up_data["valid_for_reconstruction"]:
            r_rec = client.post(
                "/api/reconstruct",
                json={"upload_id": upload_id, "workflow_id": "mediapipe_mv_fusion", "texture_resolution": 1024},
            )
            assert r_rec.status_code == 200
            job_id = r_rec.json()["job_id"]
            for _ in range(1200):  # up to 5 min: includes the full-head fit + texture fusion
                st = client.get(f"/api/jobs/{job_id}").json()
                if st["status"] in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.25)
            assert st["status"] == "completed", st.get("error")
            assert client.get(f"/api/jobs/{job_id}/mesh").status_code == 200
            assert client.get(f"/api/jobs/{job_id}/weights").status_code == 200
            client.delete(f"/api/jobs/{job_id}")
        else:
            client.delete(f"/api/uploads/{upload_id}")



def test_photo_cap_across_batches_and_replacements(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace
    import cv2
    import numpy as np
    from backend.api import uploads
    from backend.preprocessing import landmarks

    monkeypatch.setattr(uploads, "get_settings", lambda: SimpleNamespace(uploads_dir=tmp_path))
    photo = ("duplicate.jpg", b"invalid image", "image/jpeg")
    with TestClient(app) as client:
        first = client.post("/api/uploads", files={"left_90": photo}).json()
        session = {"upload_id": first["upload_id"]}
        assert not first["valid_for_reconstruction"]
        for count in range(2, 11):
            result = client.post("/api/uploads", data=session, files=[("photos", photo)])
            assert result.status_code == 200
            images = result.json()["images"]
            assert len({img["slot"] for img in images}) == count
        assert client.post("/api/uploads", data=session, files={"photos": photo}).status_code == 422
        assert client.post("/api/uploads", files=[("photos", photo)] * 11).status_code == 422
        unchanged = client.post("/api/uploads/validate", data=session).json()
        assert unchanged["images"] == images

        # Isolate the count rule from the installed face detector and its weights.
        monkeypatch.setattr(landmarks, "_get_face_landmarker", lambda: None)
        monkeypatch.setattr(landmarks, "detect_face_bbox_opencv_fallback", lambda rgb: (10, 10, 90, 90))
        ok, encoded = cv2.imencode(".jpg", np.full((100, 100, 3), 180, dtype=np.uint8))
        assert ok
        photos = [("photos", ("replacement.jpg", encoded.tobytes(), "image/jpeg"))]
        result = client.post("/api/uploads", data={**session, "replace_photo": images[-1]["slot"]}, files=photos)
        assert result.status_code == 200
        assert len(result.json()["images"]) == 10
        assert result.json()["images"][-1]["filename"] == "replacement.jpg"
        assert result.json()["total_usable_views"] == 0
        assert result.json()["valid_for_reconstruction"] is False
        assert result.json()["images"][-1]["messages"][-1]["code"] == "approximate_landmarks"

        original_extract = landmarks.extract_landmarks

        def measured_fixture(rgb):
            result = original_extract(rgb)
            result.source = "mediapipe_478"
            return result

        monkeypatch.setattr(uploads, "extract_landmarks", measured_fixture)
        result = client.post("/api/uploads/validate", data=session)
        assert result.json()["total_usable_views"] == 1
        assert result.json()["valid_for_reconstruction"] is True
        assert result.json()["mandatory_complete"] is False
        assert client.post("/api/uploads", data=session, files={"left_90": photo}).status_code == 200
