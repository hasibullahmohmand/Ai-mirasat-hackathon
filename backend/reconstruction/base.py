"""Standardized reconstruction interfaces, result dataclass, and subprocess worker runner."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import Settings, get_settings
from backend.model_manager.loader import GPUMemoryManager, get_gpu_manager
from backend.model_manager.validator import ModelValidator


@dataclass
class ReconstructionResult:
    vertices: np.ndarray
    faces: np.ndarray

    uv_coordinates: np.ndarray | None
    uv_faces: np.ndarray | None
    texture: np.ndarray | None

    point_maps: np.ndarray | None
    confidence_maps: np.ndarray | None

    camera_intrinsics: list | None
    camera_extrinsics: list | None

    landmarks_3d: dict | None

    topology_id: str
    coordinate_system: str
    units: str
    scale_to_mm: float | None

    model_name: str
    workflow_name: str

    inference_time: float
    total_processing_time: float
    peak_gpu_memory_mb: float

    # Optional precomputed calibrated CameraViews for shared texture/refinement stages
    camera_views: list[Any] = field(default_factory=list)
    landmark_indices: dict[str, int] = field(default_factory=dict)
    point_map_view_ids: tuple[str, ...] = ()
    # The model's own geometry (aligned to the head frame) before any template registration.
    raw_geometry: np.ndarray | None = None
    # 255 where the texture comes from a photograph, 0 where it was estimated/completed.
    observed_mask: np.ndarray | None = None
    # Diagnostics from the shared full-head stage (fit residuals, evidence agreement, timings).
    full_head_report: dict[str, Any] = field(default_factory=dict)


class MissingModelDependencyError(RuntimeError):
    """Raised when required checkpoints, SDKs, or third-party repositories are missing."""

    def __init__(self, message: str, missing_items: list[dict[str, str]] | None = None) -> None:
        super().__init__(message)
        self.missing_items = missing_items or []


class SubprocessWorkerRunner:
    """
    Executes model inference inside an isolated third_party/<repo>/.venv if present,
    communicating via temporary JSON + NPZ payloads.
    """

    @staticmethod
    def find_isolated_python(repo_dir: Path) -> Path | None:
        for candidate in (
            repo_dir / ".venv" / "bin" / "python",
            repo_dir / "venv" / "bin" / "python",
        ):
            if candidate.exists() and candidate.is_file():
                return candidate
        return None

    @staticmethod
    def has_repo_code(repo_dir: Path) -> bool:
        if not repo_dir.exists() or not repo_dir.is_dir():
            return False
        # Ignore empty placeholder directories
        return any(p.suffix == ".py" for p in repo_dir.rglob("*.py"))

    @staticmethod
    def run_worker(
        python_exe: Path,
        worker_script: Path,
        payload: dict[str, Any],
        timeout_sec: int = 300,
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="noselab_worker_") as tmp:
            tmp_dir = Path(tmp)
            in_json = tmp_dir / "input.json"
            out_json = tmp_dir / "output.json"
            in_json.write_text(json.dumps(payload), encoding="utf-8")

            proc = subprocess.run(
                [str(python_exe), str(worker_script), "--input", str(in_json), "--output", str(out_json)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Isolated worker '{worker_script.name}' failed (exit {proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout.strip()}"
                )
            if not out_json.exists():
                raise RuntimeError(f"Worker '{worker_script.name}' did not write output JSON.")
            return json.loads(out_json.read_text(encoding="utf-8"))


class BaseReconstructionAdapter(ABC):
    """Common interface implemented by every reconstruction model adapter."""

    model_id: str = ""
    display_name: str = ""

    def __init__(
        self,
        settings: Settings | None = None,
        validator: ModelValidator | None = None,
        gpu_manager: GPUMemoryManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.validator = validator or ModelValidator(self.settings)
        self.gpu_manager = gpu_manager or get_gpu_manager()

    def ensure_ready(self) -> None:
        """Verify checkpoints, hardware, and third-party repo presence before inference."""
        if not self.model_id:
            return
        status = self.validator.validate_model(self.model_id)
        missing_items: list[dict[str, str]] = []
        if not status.available:
            for cp in status.checkpoints:
                if not cp.valid:
                    missing_items.append(
                        {
                            "model_id": self.model_id,
                            "filename": cp.filename,
                            "target_path": cp.resolved_path,
                            "url": cp.download_page or cp.url or "",
                            "reason": cp.message,
                        }
                    )
            for dep in status.missing_dependencies:
                dep_st = self.validator.validate_model(dep)
                for cp in dep_st.checkpoints:
                    if not cp.valid:
                        missing_items.append(
                            {
                                "model_id": dep,
                                "filename": cp.filename,
                                "target_path": cp.resolved_path,
                                "url": cp.download_page or cp.url or "",
                                "reason": cp.message,
                            }
                        )
            raise MissingModelDependencyError(
                status.instructions or f"Model '{self.model_id}' is not ready locally.",
                missing_items=missing_items,
            )

        spec = self.validator.registry.get_model(self.model_id) or {}
        tp_rel = spec.get("third_party_dir")
        if tp_rel:
            tp_dir = self.settings.project_root / tp_rel
            if not SubprocessWorkerRunner.has_repo_code(tp_dir):
                repo_url = spec.get("repository", "")
                missing_items.append(
                    {
                        "model_id": self.model_id,
                        "filename": tp_rel,
                        "target_path": str(tp_dir),
                        "url": repo_url,
                        "reason": f"Clone upstream repository into {tp_dir}: git clone {repo_url} {tp_dir}",
                    }
                )
                raise MissingModelDependencyError(
                    f"Checkpoints found, but upstream repository code is not cloned in '{tp_dir}'.",
                    missing_items=missing_items,
                )

    @abstractmethod
    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        """Run model inference and return a standardized ReconstructionResult."""


class BaseWorkflow(ABC):
    """Interface for direct and hybrid reconstruction workflows."""

    workflow_id: str = ""
    workflow_name: str = ""

    def __init__(
        self,
        settings: Settings | None = None,
        validator: ModelValidator | None = None,
        gpu_manager: GPUMemoryManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.validator = validator or ModelValidator(self.settings)
        self.gpu_manager = gpu_manager or get_gpu_manager()

    @abstractmethod
    def execute(
        self,
        views: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        """Execute workflow stages and return standardized ReconstructionResult."""

    def _timed_result(self, start_t: float, result: ReconstructionResult) -> ReconstructionResult:
        result.total_processing_time = round(time.perf_counter() - start_t, 3)
        result.peak_gpu_memory_mb = max(
            result.peak_gpu_memory_mb, self.gpu_manager.last_peak_vram_mb
        )
        return result
