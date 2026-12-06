#!/usr/bin/env python3
"""
Benchmark harness implementing Section 20 experiments:
- E1: 3 mandatory photos (front, right_45, left_45)
- E2: 5 photos (adding left_90, right_90)
- E3: Photos + selected video frames
Runs the application pipeline and reports timing and mesh metrics as JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import shutil
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.api.uploads import validate_upload_session
from backend.config import Settings
from backend.reconstruction.manager import ReconstructionManager


class BenchmarkSettings(Settings):
    benchmark_workspace: Path

    @property
    def workspace_dir(self) -> Path:
        return self.benchmark_workspace


def run_benchmark(
    subject_dir: Path,
    experiment: str,
    workflow_id: str,
    *,
    timeout_sec: float = 600.0,
) -> dict:
    slots = ["front", "right_45", "left_45"]
    if experiment != "E1":
        slots += ["right_90", "left_90"]

    with tempfile.TemporaryDirectory(prefix="noselab-benchmark-") as tmp:
        settings = BenchmarkSettings(benchmark_workspace=Path(tmp))
        settings.ensure_directories()
        manager = ReconstructionManager(settings=settings)
        upload_id = "benchmark"
        directory = settings.uploads_dir / upload_id
        directory.mkdir()
        manifest = {"upload_id": upload_id, "images": {}, "video": None}

        t0 = time.perf_counter()
        for slot in slots:
            for suffix in (".jpg", ".jpeg", ".png", ".webp"):
                photo = subject_dir / f"{slot}{suffix}"
                if photo.is_file():
                    destination = directory / photo.name
                    shutil.copyfile(photo, destination)
                    manifest["images"][slot] = {"filename": photo.name, "path": str(destination)}
                    break
        if experiment == "E3":
            for suffix in (".mp4", ".mov", ".webm", ".avi"):
                video = subject_dir / f"video{suffix}"
                if video.is_file():
                    destination = directory / video.name
                    shutil.copyfile(video, destination)
                    manifest["video"] = {"filename": video.name, "path": str(destination)}
                    break
        (directory / "upload_meta.json").write_text(json.dumps(manifest), encoding="utf-8")

        validation = validate_upload_session(upload_id, settings)
        if not validation.valid_for_reconstruction:
            raise RuntimeError("The subject folder contains no photo with reliable facial landmarks.")

        job = manager.start_reconstruction(
            upload_id, workflow_id, texture_resolution=settings.texture_resolution,
            max_input_images=settings.max_input_images,
        )
        if not manager.wait_for_job(job.job_id, timeout_sec):
            manager.cancel_job(job.job_id)
            # The worker owns the temporary files until the current stage stops.
            manager.wait_for_job(job.job_id)
            raise RuntimeError(f"Reconstruction exceeded {timeout_sec:g} seconds.")
        if job.status != "completed":
            raise RuntimeError(job.error or f"Reconstruction ended with status {job.status}.")
        mesh = manager.load_mesh_payload(job.job_id)
        weights = manager.load_weights_payload(job.job_id)
        total = round(time.perf_counter() - t0, 3)
        metadata = mesh["metadata"]
        stats = metadata["mesh_stats"]
        return {
            "experiment": experiment,
            "workflow_id": workflow_id,
            "input_views": metadata["input_views"],
            "total_reconstruction_time_sec": total,
            "timing_scope": "Local file staging, upload validation, reconstruction and reading editor payloads",
            "ai_inference_time_sec": job.inference_time_sec,
            "peak_gpu_memory_mb": job.peak_gpu_memory_mb,
            "vertex_count": stats["vertex_count"],
            "triangle_count": stats["triangle_count"],
            "landmark_reprojection_error_px": metadata["mean_reprojection_error_px"],
            "mesh_completeness": stats["completeness_score"],
            "invalid_triangles": stats["invalid_triangles"],
            "texture_coverage": metadata["texture_coverage_ratio"],
            "deformation_compatible": len(weights["weights"]) == 12,
            "speed_bonus_tier": (
                "+20 (<60s)" if total < 60 else "+10 (<3m)" if total < 180
                else "+5 (<5m)" if total < 300 else "+0"
            ),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="NoseLab benchmark runner")
    parser.add_argument("--subject-dir", type=Path, required=True, help="Directory with front/right_45/left_45 images")
    parser.add_argument("--experiment", choices=["E1", "E2", "E3"], default="E1")
    parser.add_argument("--workflow", default="mediapipe_mv_fusion")
    parser.add_argument("--out", type=Path, default=ROOT / "workspace" / "outputs" / "benchmark.json")
    args = parser.parse_args()

    report = run_benchmark(args.subject_dir, args.experiment, args.workflow)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
