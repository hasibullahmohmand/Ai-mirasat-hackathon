"""Reconstruction job manager, workflow orchestrator, SSE event broadcaster, and sample demo builder."""

from __future__ import annotations

import asyncio
import json
import gc
import logging
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from backend.config import Settings, get_settings
from backend.deformation.measurements import compute_anatomical_measurements
from backend.deformation.morph_targets import load_tool_specs
from backend.deformation.weights import compute_nose_weights_payload
from backend.exporters.glb import export_glb
from backend.geometry.alignment import align_head_to_canonical_axes
from backend.geometry.canonical_head import load_canonical_head
from backend.geometry.mesh_validation import clean_and_validate_mesh
from backend.geometry.registration import camera_for_view
from backend.geometry.scaling import calibrate_scale_to_mm
from backend.model_manager.downloader import ModelDownloader
from backend.model_manager.loader import GPUMemoryManager, get_gpu_manager
from backend.model_manager.registry import ModelRegistry, get_registry
from backend.model_manager.validator import ModelValidator
from backend.preprocessing.face_detection import load_and_check_image
from backend.preprocessing.head_pose import estimate_head_pose
from backend.preprocessing.image_quality import compute_sharpness_laplacian
from backend.preprocessing.landmarks import extract_landmarks
from backend.preprocessing.video_frames import extract_best_video_frames
from backend.reconstruction.adapters import ADAPTER_CLASSES
from backend.reconstruction.view_selection import select_view_indices
from backend.reconstruction.base import (
    MissingModelDependencyError,
    ReconstructionResult,
)
from backend.reconstruction.workflows import HYBRID_WORKFLOW_CLASSES, HybridBackboneFittingWorkflow
from backend.reconstruction.workflow_settings import resolve_settings
from backend.schemas.reconstruction import MAX_UPLOAD_PHOTOS, JobProgressEvent, JobSummaryResponse

logger = logging.getLogger(__name__)


def release_host_memory() -> None:
    """Return freed RAM to the OS after a job.

    Large image/point-map buffers are freed by Python but glibc keeps the pages in its per-thread
    arenas, so a long-running server grew ~5 GB per job until the kernel OOM-killed it (24.9 GB on
    a 30 GB machine). gc + malloc_trim returns those pages (measured 8.9 GB -> 3.5 GB).
    """
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # non-glibc platforms (macOS, musl): nothing to trim
        pass

JOB_ID_PATTERN = re.compile(r"(?:[0-9a-f]{12}|demo_[0-9a-f]{8})")


STAGE_MILESTONES: list[tuple[str, int, str, str]] = [
    ("input_validation", 5, "Validating input photographs", "Girdi fotoğrafları doğrulanıyor"),
    ("video_extraction", 10, "Extracting optimal video frames", "Videodan en net açılı kareler seçiliyor"),
    ("dependency_check", 15, "Checking model checkpoints & dependencies", "Model ağırlıkları ve bağımlılıklar kontrol ediliyor"),
    ("model_loading", 20, "Preparing reconstruction engine on GPU/CPU", "Rekonstrüksiyon motoru hazırlanıyor"),
    ("ai_reconstruction", 50, "Running 3D facial geometry reconstruction", "3D yüz geometrisi oluşturuluyor"),
    ("mesh_processing", 65, "Aligning head, refining individual nose & validating mesh", "Baş hizalanıyor, kişiye özgü burun işleniyor"),
    ("texture_generation", 85, "Projecting & blending multi-view facial texture", "Fotoğraflardan çoklu açı ten dokusu giydiriliyor"),
    ("deformation_masks", 95, "Generating 12 anatomical nose deformation masks", "12 anatomik burun deformasyon maskesi hazırlanıyor"),
    ("glb_export", 100, "Exporting textured GLB & ready for editing", "Dokulu GLB dışa aktarılıyor ve düzenlemeye hazır"),
]


class JobBusyError(RuntimeError):
    """A job still owns its input or output files."""


class JobCancelledError(RuntimeError):
    """Raised when the user cancels an active reconstruction job."""


@dataclass
class JobState:
    job_id: str
    upload_id: str | None
    workflow_id: str
    workflow_name: str
    status: str = "queued"  # queued | running | completed | failed | cancelled
    stage: str = "queued"
    stage_label_en: str = "Queued"
    stage_label_tr: str = "Sırada"
    progress: int = 0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    inference_time_sec: float | None = None
    total_processing_time_sec: float | None = None
    peak_gpu_memory_mb: float = 0.0
    error: str | None = None
    missing_dependencies: list[dict[str, str]] = field(default_factory=list)
    cancel_requested: bool = False
    job_dir: Path | None = None
    mesh_available: bool = False
    weights_available: bool = False
    texture_available: bool = False
    upload_link_known: bool = True
    subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = field(default_factory=list)

    def elapsed_sec(self) -> float:
        base = self.started_at or self.created_at
        end = self.finished_at or time.time()
        return round(max(0.0, end - base), 2)

    def to_progress_event(self) -> JobProgressEvent:
        est_rem = None
        if self.status == "running" and self.progress > 5:
            el = self.elapsed_sec()
            est_rem = round(max(0.5, el * (100 - self.progress) / max(1, self.progress)), 1)
        return JobProgressEvent(
            job_id=self.job_id,
            status=self.status,  # type: ignore[arg-type]
            stage=self.stage,
            stage_label_en=self.stage_label_en,
            stage_label_tr=self.stage_label_tr,
            progress=self.progress,
            elapsed_sec=self.elapsed_sec(),
            estimated_remaining_sec=est_rem,
            peak_gpu_memory_mb=self.peak_gpu_memory_mb,
            error=self.error,
            missing_dependencies=self.missing_dependencies,
        )

    def to_summary(self) -> JobSummaryResponse:
        return JobSummaryResponse(
            job_id=self.job_id,
            upload_id=self.upload_id,
            workflow_id=self.workflow_id,
            workflow_name=self.workflow_name,
            status=self.status,  # type: ignore[arg-type]
            stage=self.stage,
            progress=self.progress,
            elapsed_sec=self.elapsed_sec(),
            inference_time_sec=self.inference_time_sec,
            total_processing_time_sec=self.total_processing_time_sec,
            peak_gpu_memory_mb=self.peak_gpu_memory_mb,
            error=self.error,
            missing_dependencies=self.missing_dependencies,
            mesh_available=self.mesh_available,
            weights_available=self.weights_available,
            texture_available=self.texture_available,
        )


def _generate_synthetic_skin_texture(uvs: np.ndarray, vertices: np.ndarray, faces: np.ndarray, resolution: int = 1024) -> np.ndarray:
    """
    Create a realistic painted studio-portrait skin texture directly in UV space for the
    1-click Sample Demo Head (natural skin warmth, eyebrows, iris/sclera, lips, subtle nose shading).
    """
    H = W = resolution
    # Base coordinate grid in UV space (u in [0..1], v in [0..1] top=1)
    u = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    v = np.linspace(1.0, 0.0, H, dtype=np.float32)[:, None]

    # Warm olive-peach clinical skin base with subtle cheek flush and cranial hair shading
    r = np.full((H, W), 216.0, dtype=np.float32)
    g = np.full((H, W), 174.0, dtype=np.float32)
    b = np.full((H, W), 152.0, dtype=np.float32)

    # Soft subtle skin pore micro-texture
    rng = np.random.default_rng(42)
    micro = rng.normal(0.0, 2.2, size=(H, W)).astype(np.float32)
    r += micro
    g += micro * 0.85
    b += micro * 0.75

    # Helper Gaussian in UV space
    def g2(u0: float, v0: float, su: float, sv: float) -> np.ndarray:
        return np.exp(-0.5 * (((u - u0) / su) ** 2 + ((v - v0) / sv) ** 2))

    # Cranial hair / scalp outside facial oval
    hair_top = np.clip((v - 0.72) / 0.14, 0.0, 1.0)
    hair_sides = np.clip((np.abs(u - 0.5) - 0.27) / 0.08, 0.0, 1.0)
    hair_mask = np.clip(np.maximum(hair_top, hair_sides * np.clip((v - 0.34) / 0.12, 0.0, 1.0)), 0.0, 1.0)
    r = r * (1 - hair_mask) + 56.0 * hair_mask
    g = g * (1 - hair_mask) + 42.0 * hair_mask
    b = b * (1 - hair_mask) + 34.0 * hair_mask

    # Subtle cheek warmth & under-chin shadow
    cheek = g2(0.415, 0.49, 0.04, 0.035) + g2(0.585, 0.49, 0.04, 0.035)
    r += 14.0 * cheek
    g -= 3.0 * cheek
    b -= 5.0 * cheek

    # Nasal bridge highlight & subtle alar crease shading
    bridge_hi = g2(0.50, 0.49, 0.014, 0.065)
    r += 10.0 * bridge_hi
    g += 9.0 * bridge_hi
    b += 8.0 * bridge_hi
    nostrils = g2(0.483, 0.415, 0.008, 0.006) + g2(0.517, 0.415, 0.008, 0.006)
    r -= 78.0 * nostrils
    g -= 74.0 * nostrils
    b -= 68.0 * nostrils

    # Eyebrows
    brow_r = g2(0.435, 0.625, 0.034, 0.008)
    brow_l = g2(0.565, 0.625, 0.034, 0.008)
    brow = np.clip(brow_r + brow_l, 0.0, 1.0)
    r = r * (1 - 0.72 * brow) + 52.0 * 0.72 * brow
    g = g * (1 - 0.72 * brow) + 38.0 * 0.72 * brow
    b = b * (1 - 0.72 * brow) + 30.0 * 0.72 * brow

    # Eyes: sclera + iris + pupil
    for eu in (0.436, 0.564):
        ev = 0.578
        sclera = np.clip(g2(eu, ev, 0.021, 0.009) * 1.4, 0.0, 1.0)
        r = r * (1 - sclera) + 238.0 * sclera
        g = g * (1 - sclera) + 236.0 * sclera
        b = b * (1 - sclera) + 234.0 * sclera

        iris = np.clip(g2(eu, ev, 0.0105, 0.0082) * 1.9, 0.0, 1.0)
        r = r * (1 - iris) + 74.0 * iris
        g = g * (1 - iris) + 56.0 * iris
        b = b * (1 - iris) + 40.0 * iris

        pupil = np.clip(g2(eu, ev, 0.0045, 0.0040) * 2.5, 0.0, 1.0)
        r = r * (1 - pupil) + 18.0 * pupil
        g = g * (1 - pupil) + 16.0 * pupil
        b = b * (1 - pupil) + 16.0 * pupil

    # Natural lips + mouth line
    lip = np.clip(g2(0.50, 0.34, 0.038, 0.015) * 1.1, 0.0, 1.0)
    r = r * (1 - 0.55 * lip) + 178.0 * 0.55 * lip
    g = g * (1 - 0.55 * lip) + 96.0 * 0.55 * lip
    b = b * (1 - 0.55 * lip) + 92.0 * 0.55 * lip

    lip_line = g2(0.50, 0.338, 0.036, 0.0022)
    r -= 55.0 * lip_line
    g -= 48.0 * lip_line
    b -= 44.0 * lip_line

    tex = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(
        np.uint8
    )
    return tex


class ReconstructionManager:
    """Orchestrates asynchronous reconstruction jobs, SSE updates, artifacts, and sample demo mode."""

    def __init__(
        self,
        settings: Settings | None = None,
        registry: ModelRegistry | None = None,
        validator: ModelValidator | None = None,
        gpu_manager: GPUMemoryManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.registry = registry or get_registry()
        self.validator = validator or ModelValidator(self.settings, self.registry)
        self.gpu_manager = gpu_manager or get_gpu_manager()
        self._jobs: dict[str, JobState] = {}
        self._lock = threading.RLock()
        self._last_benchmark_by_workflow: dict[str, tuple[float, float]] = {}
        self.artifact_lock = threading.RLock()
        self._active_jobs: dict[str, threading.Thread] = {}
        self._restore_jobs()
        self._load_benchmarks()

    def _benchmarks_path(self) -> Path:
        base = getattr(self.settings, "workspace_dir", None)
        return (Path(base) if base is not None else self.settings.jobs_dir.parent) / "workflow_benchmarks.json"

    def _load_benchmarks(self) -> None:
        # 1. Seed from any completed restored jobs (newest finished_at wins per workflow)
        completed = sorted(
            (j for j in self._jobs.values() if j.status == "completed" and j.total_processing_time_sec is not None),
            key=lambda j: j.finished_at or 0.0,
        )
        by_wf: dict[str, tuple[float, float, float]] = {}
        for j in completed:
            vram = float(j.peak_gpu_memory_mb or 0.0)
            by_wf[j.workflow_id] = (round(float(j.total_processing_time_sec), 2), round(vram, 1), float(j.finished_at or 0.0))

        # 2. Merge persisted benchmarks file (keeps metrics even after jobs are deleted)
        path = self._benchmarks_path()
        if path.is_file():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    for wid, rec in saved.items():
                        if not isinstance(rec, dict):
                            continue
                        t_sec = rec.get("time_sec")
                        v_mb = rec.get("vram_mb")
                        ts = float(rec.get("updated_at") or 0.0)
                        if t_sec is None or v_mb is None:
                            continue
                        prev = by_wf.get(wid)
                        if prev is None or ts >= prev[2]:
                            by_wf[wid] = (round(float(t_sec), 2), round(float(v_mb), 1), ts)
            except (OSError, ValueError, TypeError):
                logger.warning("Could not load workflow benchmarks from %s", path, exc_info=True)

        with self._lock:
            self._last_benchmark_by_workflow = {wid: (t_sec, v_mb) for wid, (t_sec, v_mb, _) in by_wf.items()}

    def _save_benchmark(self, workflow_id: str, time_sec: float, vram_mb: float) -> None:
        t_val = round(float(time_sec), 2)
        v_val = round(float(vram_mb), 1)
        now = time.time()
        with self._lock:
            self._last_benchmark_by_workflow[workflow_id] = (t_val, v_val)
            path = self._benchmarks_path()
            payload: dict[str, dict[str, float]] = {}
            if path.is_file():
                try:
                    existing = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(existing, dict):
                        payload.update(existing)
                except (OSError, ValueError):
                    pass
            payload[workflow_id] = {"time_sec": t_val, "vram_mb": v_val, "updated_at": now}
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                tmp.replace(path)
            except OSError:
                logger.warning("Could not persist workflow benchmarks to %s", path, exc_info=True)

    @staticmethod
    def _persist_job(job: JobState) -> None:
        assert job.job_dir is not None
        manifest = job.job_dir / "job.json"
        data = job.to_summary().model_dump(exclude={"elapsed_sec"})
        data.update(
            created_at=job.created_at, started_at=job.started_at, finished_at=job.finished_at,
            stage_label_en=job.stage_label_en, stage_label_tr=job.stage_label_tr,
            upload_link_known=job.upload_link_known,
        )
        temp = manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(data), encoding="utf-8")
        temp.replace(manifest)

    def _restore_jobs(self) -> None:
        required_files = ("mesh_data.npz", "weights_data.npz", "metadata.json", "texture.png", "original.glb")
        for directory in self.settings.jobs_dir.glob("*"):
            if not directory.is_dir() or not JOB_ID_PATTERN.fullmatch(directory.name):
                continue
            manifest = directory / "job.json"
            has_artifacts = all((directory / name).is_file() for name in required_files)
            try:
                if manifest.is_file():
                    fields = json.loads(manifest.read_text(encoding="utf-8"))
                    job = JobState(**fields, job_dir=directory)
                    if job.status in ("queued", "running") or (job.status == "completed" and not has_artifacts):
                        job.status = "failed"
                        job.stage = "error"
                        job.error = "Reconstruction was interrupted or its files are incomplete."
                        job.finished_at = time.time()
                        job.mesh_available = job.weights_available = job.texture_available = False
                        self._persist_job(job)
                elif has_artifacts:
                    # Older completed jobs have mesh metadata, but usually lack an upload ID.
                    saved = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
                    metadata = saved.get("metadata", {})
                    upload_id = saved.get("upload_id") or metadata.get("upload_id")
                    job = JobState(
                        job_id=directory.name, upload_id=upload_id,
                        workflow_id=metadata.get("workflow_id", "unknown"),
                        workflow_name=metadata.get("workflow_name", "Recovered reconstruction"),
                        status="completed", stage="glb_export", progress=100, job_dir=directory,
                        started_at=directory.stat().st_mtime,
                        finished_at=directory.stat().st_mtime,
                        inference_time_sec=metadata.get("inference_time_sec"),
                        mesh_available=True, weights_available=True, texture_available=True,
                        upload_link_known=bool(upload_id) or metadata.get("input_views") == 0,
                    )
                else:
                    continue
                self._jobs[job.job_id] = job
            except (OSError, ValueError, TypeError):
                logger.warning("Could not restore reconstruction %s", directory.name, exc_info=True)

    def get_job(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def get_last_metrics(self, workflow_id: str) -> tuple[float, float] | None:
        return self._last_benchmark_by_workflow.get(workflow_id)

    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue | None:
        job = self.get_job(job_id)
        if not job:
            return None
        q: asyncio.Queue = asyncio.Queue()
        with self._lock:
            job.subscribers.append((loop, q))
        # Immediately seed current state
        q.put_nowait(job.to_progress_event())
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        job = self.get_job(job_id)
        if not job:
            return
        with self._lock:
            job.subscribers = [(lp, sub) for (lp, sub) in job.subscribers if sub is not q]

    def _emit_stage(
        self,
        job: JobState,
        stage: str,
        progress: int,
        label_en: str,
        label_tr: str,
        status: str | None = None,
    ) -> None:
        if job.cancel_requested and status != "cancelled":
            raise JobCancelledError("Reconstruction cancelled by user.")
        job.stage = stage
        job.progress = progress
        job.stage_label_en = label_en
        job.stage_label_tr = label_tr
        if status is not None:
            job.status = status

        if status in ("completed", "failed", "cancelled"):
            self._persist_job(job)

        evt = job.to_progress_event()
        with self._lock:
            subs = list(job.subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, evt)
            except RuntimeError:
                pass

    def cancel_job(self, job_id: str) -> bool:
        with self.artifact_lock, self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job.status in ("queued", "running"):
                job.cancel_requested = True
                job.finished_at = time.time()
                self._emit_stage(
                    job, "cancelled", job.progress, "Reconstruction cancelled",
                    "Rekonstrüksiyon iptal edildi", status="cancelled",
                )
            return True

    def start_reconstruction(
        self,
        upload_id: str,
        workflow_id: str = "mediapipe_mv_fusion",
        backbone_id: str | None = None,
        fitting_id: str | None = None,
        texture_resolution: int = 2048,
        max_input_images: int = 16,
        allow_baseline_fallback: bool = False,
        settings: dict[str, Any] | None = None,
    ) -> JobState:
        # Validate per-workflow tunables up front so a bad value is a 422, not a failed job.
        geometry_overrides, model_options = resolve_settings(workflow_id, settings)
        wf_spec = self.registry.get_workflow(workflow_id)
        wf_name = wf_spec["name"] if wf_spec else workflow_id
        if workflow_id == "custom_experimental" and backbone_id and fitting_id:
            wf_name = f"Experimental: {backbone_id} + {fitting_id}"

        job_id = uuid.uuid4().hex[:12]
        job_dir = self.settings.jobs_dir / job_id
        job = JobState(
            job_id=job_id,
            upload_id=upload_id,
            workflow_id=workflow_id,
            workflow_name=wf_name,
            status="queued",
            stage="queued",
            progress=0,
            job_dir=job_dir,
        )
        with self.artifact_lock:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", upload_id) or not (
                self.settings.uploads_dir / upload_id / "upload_meta.json"
            ).is_file():
                raise FileNotFoundError(f"Upload session '{upload_id}' not found.")
            job_dir.mkdir(parents=True)
            self._persist_job(job)
            with self._lock:
                self._jobs[job_id] = job
            worker = threading.Thread(
                target=self._run_job_thread,
                args=(job, upload_id, workflow_id, backbone_id, fitting_id,
                      texture_resolution, max_input_images, allow_baseline_fallback,
                      geometry_overrides, model_options),
                daemon=True,
            )
            with self._lock:
                self._active_jobs[job_id] = worker
                worker.start()
        return job

    def wait_for_job(self, job_id: str, timeout: float | None = None) -> bool:
        with self._lock:
            worker = self._active_jobs.get(job_id)
        if worker is None:
            return True
        worker.join(timeout)
        return not worker.is_alive()

    def _run_job_thread(
        self,
        job: JobState,
        upload_id: str,
        workflow_id: str,
        backbone_id: str | None,
        fitting_id: str | None,
        texture_resolution: int,
        max_input_images: int,
        allow_baseline_fallback: bool,
        geometry_overrides: dict[str, Any] | None = None,
        model_options: dict[str, Any] | None = None,
    ) -> None:
        geometry_overrides = dict(geometry_overrides or {})
        model_options = dict(model_options or {})
        try:
            with self._lock:
                if job.cancel_requested:
                    raise JobCancelledError()
                job.started_at = time.time()
                job.status = "running"
            recon_cfg = self.registry.get_reconstruction_config()
            # 1. Input validation (5%)
            self._emit_stage(job, *STAGE_MILESTONES[0])
            upload_dir = self.settings.uploads_dir / upload_id
            meta_file = upload_dir / "upload_meta.json"
            if not meta_file.exists():
                raise ValueError(f"Upload session '{upload_id}' not found.")
            upload_meta = json.loads(meta_file.read_text(encoding="utf-8"))

            views_raw: list[dict[str, Any]] = []
            photo_slots = upload_meta.get("images", {})
            if len(photo_slots) > MAX_UPLOAD_PHOTOS:
                raise ValueError(f"A session supports up to {MAX_UPLOAD_PHOTOS} photos.")
            for slot, info in photo_slots.items():
                img_path = Path(info["path"])
                loaded = load_and_check_image(img_path)
                if not loaded.valid_format:
                    continue
                lms = extract_landmarks(loaded.rgb)
                if not lms.usable_for_reconstruction:
                    continue
                pose = estimate_head_pose(lms, loaded.width, loaded.height)
                blur = compute_sharpness_laplacian(loaded.rgb, lms.bbox)
                views_raw.append(
                    {
                        "view_id": slot,
                        "slot": slot,
                        "path": img_path,
                        "rgb": loaded.rgb,
                        "width": loaded.width,
                        "height": loaded.height,
                        "yaw": pose.yaw if pose else 0.0,
                        "pitch": pose.pitch if pose else 0.0,
                        "roll": pose.roll if pose else 0.0,
                        "blur_score": blur,
                        "landmarks": lms,
                    }
                )

            # 2. Video frame extraction (10%). Photos are optional: a head-turn video alone is enough.
            self._emit_stage(job, *STAGE_MILESTONES[1])
            video_info = upload_meta.get("video")
            if video_info and Path(video_info["path"]).exists():
                max_extra = max(0, max_input_images - len(views_raw))
                if max_extra > 0:
                    frames_dir = job.job_dir / "video_frames"  # type: ignore[operator]
                    selected_frames, _ = extract_best_video_frames(
                        Path(video_info["path"]),
                        frames_dir,
                        recon_cfg,
                        max_extra_frames=max_extra,
                        sample_fps=self.settings.video_sample_fps,
                    )
                    for idx, vf in enumerate(selected_frames):
                        views_raw.append(
                            {
                                "view_id": f"video_{idx:02d}",
                                "slot": "video",
                                "path": vf.image_path,
                                "rgb": vf.rgb,
                                "width": int(vf.rgb.shape[1]),
                                "height": int(vf.rgb.shape[0]),
                                "yaw": vf.yaw,
                                "pitch": vf.pitch,
                                "roll": vf.roll,
                                "blur_score": vf.score,
                                "landmarks": vf.landmarks,
                            }
                        )

            if len(views_raw) < 1:
                raise ValueError(
                    "No photo or video frame has reliable facial landmarks. "
                    "Upload a clearer photo, or a video that starts facing the camera."
                )

            views_raw = [views_raw[i] for i in select_view_indices(views_raw, len(views_raw))]

            # 3. Model dependency validation (15%)
            self._emit_stage(job, *STAGE_MILESTONES[2])
            ModelDownloader(self.settings, self.registry, validator=self.validator).ensure_auto_downloadable(
                "mediapipe_face_landmarker"
            )

            with self.gpu_manager.inference_session():
                try:
                    # 4. Model loading (20%)
                    self._emit_stage(job, *STAGE_MILESTONES[3])

                    # 5. AI Reconstruction (50%)
                    self._emit_stage(job, *STAGE_MILESTONES[4])
                    recon_res = self._execute_workflow(
                        workflow_id=workflow_id,
                        workflow_name=job.workflow_name,
                        views_raw=views_raw,
                        backbone_id=backbone_id,
                        fitting_id=fitting_id,
                        allow_baseline_fallback=allow_baseline_fallback,
                        model_options=model_options,
                    )
                finally:
                    job.peak_gpu_memory_mb = self.gpu_manager.last_peak_vram_mb
            job.inference_time_sec = recon_res.inference_time

            # 6. Mesh processing: alignment, scaling, validation (65%)
            self._emit_stage(job, *STAGE_MILESTONES[5])
            geometry_cfg = {**recon_cfg.get("geometry", {}), **geometry_overrides}
            if geometry_cfg.get("full_head_completion", True) and workflow_id not in ("sample_demo",):
                # Shared stage for every model: the model's own face geometry becomes evidence for a
                # fitted HRN full-head 3DMM (ears/skull/neck) + parsing-gated multi-band texture.
                try:
                    from backend.reconstruction.full_head import complete_result_with_full_head, full_head_available
                except ImportError as exc:  # torch missing (CPU-only/test envs)
                    complete_result_with_full_head, full_head_available = None, lambda: False
                    logger.warning("Full-head completion unavailable: %s", exc)
                if complete_result_with_full_head is not None and full_head_available():
                    with self.gpu_manager.inference_session():
                        recon_res = complete_result_with_full_head(
                            recon_res, views_raw, texture_size=texture_resolution,
                            use_evidence=bool(geometry_cfg.get("use_model_evidence", True)),
                            evidence_weight=float(geometry_cfg.get("model_evidence_weight", 0.05)),
                            hair_iters=int(geometry_cfg.get("hair_volume_iters", 250)),
                            offset_iters=int(geometry_cfg.get("offset_iters", 400)),
                            cheek_jaw_narrowing_pct=float(geometry_cfg.get("cheek_jaw_narrowing_pct", 0.0)),
                        )
                else:
                    logger.warning("Skipping full-head completion (HRN head assets or torch not available).")
                with self._lock:
                    if job.cancel_requested:
                        raise JobCancelledError()
            template = load_canonical_head(prefer_flame=("flame" in recon_res.topology_id))
            lm_idx = recon_res.landmark_indices or template.landmark_indices
            lms_dict = {name: recon_res.vertices[index] for name, index in lm_idx.items()}
            verts_aligned, lms_aligned, _ = align_head_to_canonical_axes(recon_res.vertices, lms_dict)
            known_scale = recon_res.scale_to_mm if recon_res.units != "mm" else None
            verts_mm, lms_mm, applied_scale, calibrated = calibrate_scale_to_mm(
                verts_aligned,
                lms_aligned,
                known_scale_to_mm=known_scale,
                default_ipd_mm=float(recon_cfg.get("geometry", {}).get("default_ipd_mm", 63.0)),
            )

            verts_clean, faces_clean, normals_clean, uvs_clean, mesh_stats = clean_and_validate_mesh(
                verts_mm,
                recon_res.faces,
                recon_res.uv_coordinates,
                keep_topology_fixed=True,
            )

            # Align camera extrinsics into newly aligned/scaled coordinate frame if needed
            cameras = list(recon_res.camera_views or [])
            # Some GPU geometry backbones sample keyframes. Project every usable photo
            # into the final texture, including views outside that geometry subset.
            camera_ids = {cam.view_id for cam in cameras}
            cameras.extend(camera_for_view(template, v) for v in views_raw if v["view_id"] not in camera_ids)
            if cameras:
                # Re-solve exact camera extrinsics against finalized aligned millimeter mesh
                anchor_keys = [
                    "glabella",
                    "nasion",
                    "dorsum_mid",
                    "nose_tip",
                    "subnasale",
                    "alar_right",
                    "alar_left",
                    "eye_right_outer",
                    "eye_right_inner",
                    "eye_left_inner",
                    "eye_left_outer",
                    "mouth_right",
                    "mouth_left",
                    "chin",
                ]
                pts_3d = np.array([lms_mm[k] for k in anchor_keys], dtype=np.float64)
                for cam in cameras:
                    pts_2d = np.array([cam.landmarks.key_points_px[k][:2] for k in anchor_keys], dtype=np.float64)
                    ok, rvec, tvec = cv2.solvePnP(
                        pts_3d,
                        pts_2d,
                        cam.K,
                        np.zeros((4, 1), dtype=np.float64),
                        flags=cv2.SOLVEPNP_EPNP,
                    )
                    if ok:
                        rvec, tvec = cv2.solvePnPRefineLM(
                            pts_3d, pts_2d, cam.K, np.zeros((4, 1), dtype=np.float64), rvec, tvec
                        )
                        R_new, _ = cv2.Rodrigues(rvec)
                        t_new = tvec.reshape(3)
                        proj = (R_new @ pts_3d.T).T + t_new[None, :]
                        if np.median(proj[:, 2]) >= 0 and np.linalg.det(R_new) > 0.0:
                            cam.R = R_new
                            cam.t = t_new
                            uv = (cam.K @ proj.T).T
                            uv = uv[:, :2] / np.maximum(uv[:, 2:], 1e-6)
                            cam.reproj_error_px = float(np.linalg.norm(uv - pts_2d, axis=1).mean())

            # 7. Texture generation (85%)
            self._emit_stage(job, *STAGE_MILESTONES[6])
            from backend.texture.blending import build_multiview_texture

            if recon_res.texture is not None:
                tex_rgb = recon_res.texture
                if recon_res.observed_mask is not None:
                    obs_mask = recon_res.observed_mask
                    tex_coverage = float(recon_res.full_head_report.get("texture_observed_ratio", 1.0))
                else:
                    obs_mask = np.full(tex_rgb.shape[:2], 255, dtype=np.uint8)
                    tex_coverage = 1.0
                uv_final = uvs_clean if uvs_clean is not None else template.uvs
            else:
                tex_res = build_multiview_texture(
                    vertices=verts_clean,
                    normals=normals_clean,
                    faces=faces_clean,
                    uvs=uvs_clean if uvs_clean is not None else template.uvs,
                    cameras=cameras,
                    resolution=texture_resolution,
                    cos_power=float(recon_cfg.get("texture", {}).get("visibility_cos_power", 3.0)),
                )
                tex_rgb = tex_res.texture_rgb
                obs_mask = tex_res.observed_mask
                tex_coverage = tex_res.coverage_ratio
                uv_final = tex_res.uvs

            # 8. Deformation masks & baseline measurements (95%)
            self._emit_stage(job, *STAGE_MILESTONES[7])
            weights_payload = compute_nose_weights_payload(verts_clean, lms_mm)
            base_measurements = compute_anatomical_measurements(verts_clean, verts_clean, lm_idx)

            # 9. Persist mesh, weights, texture, GLB & metadata (100%)
            self._save_job_artifacts(
                job=job,
                vertices=verts_clean,
                normals=normals_clean,
                faces=faces_clean,
                uvs=uv_final,
                texture_rgb=tex_rgb,
                observed_mask=obs_mask,
                landmarks_3d=lms_mm,
                landmark_indices=lm_idx,
                weights_payload=weights_payload,
                topology_id=recon_res.topology_id,
                scale_to_mm=applied_scale,
                calibrated=calibrated,
                metadata={
                    "job_id": job.job_id,
                    "workflow_id": workflow_id,
                    "workflow_name": job.workflow_name,
                    "model_name": recon_res.model_name,
                    "topology_id": recon_res.topology_id,
                    "input_views": len(views_raw),
                    "landmark_sources": {view["view_id"]: view["landmarks"].source for view in views_raw},
                    "has_video": bool(video_info),
                    "texture_resolution": int(tex_rgb.shape[0]),
                    "texture_coverage_ratio": tex_coverage,
                    "mesh_stats": {
                        "vertex_count": mesh_stats.vertex_count,
                        "triangle_count": mesh_stats.triangle_count,
                        "invalid_triangles": mesh_stats.invalid_triangles,
                        "completeness_score": mesh_stats.completeness_score,
                        "watertight": mesh_stats.watertight,
                    },
                    "baseline_measurements": base_measurements,
                    "inference_time_sec": recon_res.inference_time,
                    "mean_reprojection_error_px": round(
                        float(np.mean([c.reproj_error_px for c in cameras])) if cameras else 0.0, 3
                    ),
                    "scale": {"unit": "mm", "calibrated": calibrated, "ipd_assumed_mm": 63.0},
                    "licenses": self._collect_licenses(workflow_id),
                    "full_head": recon_res.full_head_report,
                    # user-chosen tunables for this job (defaults apply to anything not listed)
                    "settings": {**geometry_overrides, **model_options},
                },
            )

            job.finished_at = time.time()
            job.total_processing_time_sec = round(job.finished_at - job.started_at, 3)
            job.peak_gpu_memory_mb = max(recon_res.peak_gpu_memory_mb, job.peak_gpu_memory_mb)
            self._save_benchmark(
                workflow_id,
                job.total_processing_time_sec,
                job.peak_gpu_memory_mb,
            )
            with self.artifact_lock, self._lock:
                self._emit_stage(
                    job,
                    STAGE_MILESTONES[8][0],
                    100,
                    STAGE_MILESTONES[8][2],
                    STAGE_MILESTONES[8][3],
                    status="completed",
                )
                self._active_jobs.pop(job.job_id, None)

        except JobCancelledError:
            job.status = "cancelled"
            job.finished_at = time.time()
        except MissingModelDependencyError as exc:
            if job.cancel_requested:
                return
            job.status = "failed"
            job.finished_at = time.time()
            job.error = str(exc)
            job.missing_dependencies = exc.missing_items
            self._emit_stage(
                job,
                "dependency_error",
                job.progress,
                "Missing model checkpoints or repository",
                "Eksik model ağırlığı veya bağımlılık",
                status="failed",
            )
        except Exception as exc:
            if job.cancel_requested:
                return
            logger.exception("Reconstruction job %s failed", job.job_id)
            job.status = "failed"
            job.finished_at = time.time()
            job.error = str(exc)
            self._emit_stage(
                job,
                "error",
                job.progress,
                f"Reconstruction failed: {exc}",
                f"Rekonstrüksiyon başarısız: {exc}",
                status="failed",
            )
        finally:
            with self._lock:
                self._active_jobs.pop(job.job_id, None)
            release_host_memory()

    def _execute_workflow(
        self,
        workflow_id: str,
        workflow_name: str,
        views_raw: list[dict[str, Any]],
        backbone_id: str | None,
        fitting_id: str | None,
        allow_baseline_fallback: bool,
        model_options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        opts = dict(model_options or {})
        try:
            if workflow_id == "mediapipe_mv_fusion":
                adapter = ADAPTER_CLASSES["mediapipe_mv"](self.settings, self.validator, self.gpu_manager)
                return adapter.run(views_raw, workflow_name=workflow_name, options=opts)

            if workflow_id == "custom_experimental":
                if not backbone_id or not fitting_id:
                    raise ValueError("Custom experimental workflow requires both backbone_id and fitting_id.")
                if backbone_id == "mediapipe_mv" and fitting_id == "canonical_nose_rbf":
                    adapter = ADAPTER_CLASSES["mediapipe_mv"](self.settings, self.validator, self.gpu_manager)
                    return adapter.run(views_raw, workflow_name=workflow_name, options=opts)
                wf = HybridBackboneFittingWorkflow(self.settings, self.validator, self.gpu_manager)
                wf.workflow_id = workflow_id
                wf.workflow_name = workflow_name
                wf.backbone_id = backbone_id
                wf.fitting_id = fitting_id
                return wf.execute(views_raw, options=opts)

            if workflow_id in HYBRID_WORKFLOW_CLASSES:
                wf_cls = HYBRID_WORKFLOW_CLASSES[workflow_id]
                wf = wf_cls(self.settings, self.validator, self.gpu_manager)
                return wf.execute(views_raw, options=opts)

            direct_map = {
                "uvfacefusion": "uvfacefusion",
                "vggtface": "vggtface",
                "pixel3dmm_flame": "pixel3dmm",
                "maxine": "maxine",
                "hrn_head": "hrn_head",
                "mv_hrn": "mv_hrn",
                "flame_realdenseface": "realdenseface",
                "topos": "topos",
            }
            adapter_key = direct_map.get(workflow_id, workflow_id)
            if adapter_key in ADAPTER_CLASSES:
                adapter = ADAPTER_CLASSES[adapter_key](self.settings, self.validator, self.gpu_manager)
                return adapter.run(views_raw, workflow_name=workflow_name, options=opts)

            raise ValueError(f"Unknown workflow id '{workflow_id}'.")

        except MissingModelDependencyError:
            if allow_baseline_fallback:
                logger.warning(
                    "Falling back to built-in mediapipe_mv_fusion because allow_baseline_fallback=True"
                )
                adapter = ADAPTER_CLASSES["mediapipe_mv"](self.settings, self.validator, self.gpu_manager)
                return adapter.run(views_raw, workflow_name=f"{workflow_name} (Built-in Fallback)")
            raise

    def _collect_licenses(self, workflow_id: str) -> list[dict[str, Any]]:
        wf = self.registry.get_workflow(workflow_id)
        if not wf:
            return []
        deps = self.registry.resolve_transitive_dependencies(wf.get("dependencies", []))
        items = []
        for mid in deps:
            m = self.registry.get_model(mid)
            if m:
                items.append(
                    {
                        "id": mid,
                        "name": m.get("name", mid),
                        "license": m.get("license", "Unknown"),
                        "commercial_use": bool(m.get("commercial_use", False)),
                    }
                )
        return items

    def _save_job_artifacts(
        self,
        job: JobState,
        vertices: np.ndarray,
        normals: np.ndarray,
        faces: np.ndarray,
        uvs: np.ndarray,
        texture_rgb: np.ndarray,
        observed_mask: np.ndarray,
        landmarks_3d: dict[str, np.ndarray],
        landmark_indices: dict[str, int],
        weights_payload: dict[str, Any],
        topology_id: str,
        scale_to_mm: float,
        calibrated: bool,
        metadata: dict[str, Any],
    ) -> None:
        jdir = job.job_dir
        assert jdir is not None
        jdir.mkdir(parents=True, exist_ok=True)

        # Save compact binary arrays for fast serving & exact deformation
        np.savez_compressed(
            jdir / "mesh_data.npz",
            vertices=vertices.astype(np.float32),
            normals=normals.astype(np.float32),
            faces=faces.astype(np.int32),
            uvs=uvs.astype(np.float32),
        )
        np.savez_compressed(
            jdir / "weights_data.npz",
            midline_deviation_x=np.asarray(weights_payload["midline_deviation_x"], dtype=np.float32),
            **{f"w_{k}": np.asarray(v, dtype=np.float32) for k, v in weights_payload["weights"].items()},
        )

        # Save texture & internal observed mask PNGs
        Image.fromarray(texture_rgb, mode="RGB").save(jdir / "texture.png", format="PNG")
        Image.fromarray(observed_mask, mode="L").save(jdir / "observed_mask.png", format="PNG")

        # Save original GLB immediately
        export_glb(jdir / "original.glb", vertices, faces, uvs, texture_rgb, normals=normals)

        # Save JSON metadata & anchors
        mesh_meta = {
            "job_id": job.job_id,
            "upload_id": job.upload_id,
            "topology_id": topology_id,
            "vertex_count": int(len(vertices)),
            "triangle_count": int(len(faces)),
            "scale_to_mm": float(scale_to_mm),
            "calibrated": calibrated,
            "landmarks_3d": {k: np.asarray(v).tolist() for k, v in landmarks_3d.items()},
            "landmark_indices": landmark_indices,
            "anchors": weights_payload["anchors"],
            "metadata": metadata,
        }
        (jdir / "metadata.json").write_text(json.dumps(mesh_meta, indent=2), encoding="utf-8")

        job.mesh_available = True
        job.weights_available = True
        job.texture_available = True

    def create_sample_demo_job(self) -> JobState:
        """Create an immediate working textured 3D head job with all 12 deformation masks for instant demoing."""
        t0 = time.perf_counter()
        created_at = time.time()
        job_id = f"demo_{uuid.uuid4().hex[:8]}"
        jdir = self.settings.jobs_dir / job_id
        jdir.mkdir(parents=True, exist_ok=True)

        template = load_canonical_head(prefer_flame=True)
        verts = template.vertices.copy()

        # Give the sample subject a realistic mild dorsal hump (~2.2mm) & slight tip droop so edits shine!
        nose_tip = verts[template.landmark_indices["nose_tip"]]
        dorsum_mid = verts[template.landmark_indices["dorsum_mid"]]
        hump_dist = np.linalg.norm(verts - dorsum_mid[None, :], axis=1)
        hump_bump = 2.4 * np.exp(-0.5 * (hump_dist / 10.5) ** 2) * (verts[:, 2] > 85.0)
        verts[:, 2] += hump_bump.astype(np.float32)

        verts, faces, normals, uvs, stats = clean_and_validate_mesh(
            verts, template.faces, template.uvs, keep_topology_fixed=True
        )
        lms = {k: verts[idx] for k, idx in template.landmark_indices.items()}
        uvs_clean = uvs if uvs is not None else template.uvs
        tp_dir = getattr(self.settings, "third_party_dir", get_settings().third_party_dir)
        flame_tex_path = tp_dir / "pixel3dmm" / "assets" / "head_template_color_tex.png"
        if template.topology_id == "flame_full_uv" and flame_tex_path.exists():
            with Image.open(flame_tex_path) as im_tex:
                tex_rgb = np.asarray(im_tex.convert("RGB").resize((1024, 1024), Image.BILINEAR), dtype=np.uint8)
        else:
            tex_rgb = _generate_synthetic_skin_texture(uvs_clean, verts, faces, resolution=1024)
        obs_mask = np.full(tex_rgb.shape[:2], 255, dtype=np.uint8)
        weights_payload = compute_nose_weights_payload(verts, lms)
        base_meas = compute_anatomical_measurements(verts, verts, template.landmark_indices)

        job = JobState(
            job_id=job_id,
            upload_id=None,
            workflow_id="mediapipe_mv_fusion",
            workflow_name="NoseLab Sample Clinical Head (Demo)",
            status="completed",
            stage="glb_export",
            stage_label_en="Sample 3D head ready",
            stage_label_tr="Örnek 3D kafa hazır",
            progress=100,
            started_at=created_at,
            finished_at=time.time(),
            inference_time_sec=round(time.perf_counter() - t0, 3),
            total_processing_time_sec=round(time.perf_counter() - t0, 3),
            peak_gpu_memory_mb=0.0,
            job_dir=jdir,
        )
        self._save_job_artifacts(
            job=job,
            vertices=verts,
            normals=normals,
            faces=faces,
            uvs=uvs_clean,
            texture_rgb=tex_rgb,
            observed_mask=obs_mask,
            landmarks_3d=lms,
            landmark_indices=template.landmark_indices,
            weights_payload=weights_payload,
            topology_id=template.topology_id,
            scale_to_mm=1.0,
            calibrated=False,
            metadata={
                "job_id": job_id,
                "workflow_id": "mediapipe_mv_fusion",
                "workflow_name": job.workflow_name,
                "model_name": "Canonical Anatomical Sample Head",
                "topology_id": template.topology_id,
                "input_views": 0,
                "has_video": False,
                "texture_resolution": 1024,
                "texture_coverage_ratio": 1.0,
                "mesh_stats": {
                    "vertex_count": stats.vertex_count,
                    "triangle_count": stats.triangle_count,
                    "invalid_triangles": stats.invalid_triangles,
                    "completeness_score": stats.completeness_score,
                    "watertight": stats.watertight,
                },
                "baseline_measurements": base_meas,
                "inference_time_sec": job.inference_time_sec,
                "scale": {"unit": "mm", "calibrated": False, "ipd_assumed_mm": 63.0},
                "licenses": [{"id": "noselab", "name": "NoseLab Canonical Sample", "license": "MIT", "commercial_use": True}],
            },
        )
        self._persist_job(job)
        with self._lock:
            self._jobs[job_id] = job
        return job

    def load_mesh_payload(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if not job or not job.job_dir or not job.mesh_available:
            raise FileNotFoundError(f"Mesh not available for job '{job_id}'.")
        npz = np.load(job.job_dir / "mesh_data.npz")
        meta = json.loads((job.job_dir / "metadata.json").read_text(encoding="utf-8"))
        verts = npz["vertices"]
        normals = npz["normals"]
        uvs = npz["uvs"]
        faces = npz["faces"]
        return {
            "job_id": job_id,
            "topology_id": meta["topology_id"],
            "vertex_count": int(len(verts)),
            "triangle_count": int(len(faces)),
            "scale_to_mm": float(meta["scale_to_mm"]),
            "calibrated": bool(meta["calibrated"]),
            "positions": np.round(verts.reshape(-1), 4).tolist(),
            "normals": np.round(normals.reshape(-1), 4).tolist(),
            "uvs": np.round(uvs.reshape(-1), 5).tolist(),
            "indices": faces.reshape(-1).astype(int).tolist(),
            "landmarks_3d": meta["landmarks_3d"],
            "landmark_indices": meta["landmark_indices"],
            "texture_url": f"/api/jobs/{job_id}/texture",
            "observed_mask_url": f"/api/jobs/{job_id}/observed-mask",
            "metadata": meta["metadata"],
        }

    def load_weights_payload(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if not job or not job.job_dir or not job.weights_available:
            raise FileNotFoundError(f"Weights not available for job '{job_id}'.")
        npz = np.load(job.job_dir / "weights_data.npz")
        meta = json.loads((job.job_dir / "metadata.json").read_text(encoding="utf-8"))
        tools = load_tool_specs()
        weights = {t.id: np.round(npz[f"w_{t.id}"], 4).tolist() for t in tools}
        return {
            "job_id": job_id,
            "topology_id": meta["topology_id"],
            "vertex_count": int(meta["vertex_count"]),
            "tools": [t.model_dump() for t in tools],
            "weights": weights,
            "anchors": meta["anchors"],
            "midline_deviation_x": np.round(npz["midline_deviation_x"], 4).tolist(),
        }

    def delete_job_and_data(self, job_id: str) -> bool:
        """Remove a subject's upload and completed jobs that reference it."""
        if not JOB_ID_PATTERN.fullmatch(job_id):
            return False
        with self.artifact_lock:
            job = self.get_job(job_id)
            if job is None and not (self.settings.jobs_dir / job_id).is_dir():
                return False

            upload_id = job.upload_id if job else None
            with self._lock:
                related = {job_id}
                if upload_id:
                    related.update(j.job_id for j in self._jobs.values() if j.upload_id == upload_id)
                if related.intersection(self._active_jobs):
                    raise JobBusyError("A reconstruction is still using these photos. Wait for it to finish before deleting.")

            if upload_id and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", upload_id):
                upload_dir = self.settings.uploads_dir / upload_id
                if upload_dir.is_dir():
                    shutil.rmtree(upload_dir)
            for related_id in sorted(related, key=lambda value: value == job_id):
                out_dir = self.settings.outputs_dir / related_id
                if out_dir.is_dir():
                    shutil.rmtree(out_dir)
                job_dir = self.settings.jobs_dir / related_id
                if job_dir.is_dir():
                    shutil.rmtree(job_dir)
                with self._lock:
                    self._jobs.pop(related_id, None)
            return True


_manager: ReconstructionManager | None = None
_manager_lock = threading.Lock()


def get_reconstruction_manager() -> ReconstructionManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = ReconstructionManager()
        return _manager
