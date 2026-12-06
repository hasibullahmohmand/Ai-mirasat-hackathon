"""Shared execution helper for external AI model adapters (in-process GPU or isolated venv worker)."""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from backend.geometry.canonical_head import load_canonical_head
from backend.geometry.nose_refinement import refine_nose_from_multiview
from backend.geometry.registration import register_multiview_to_head
from backend.geometry.topology import register_arbitrary_mesh_to_canonical
from backend.reconstruction.base import (
    BaseReconstructionAdapter,
    MissingModelDependencyError,
    ReconstructionResult,
    SubprocessWorkerRunner,
)


class ExternalModelAdapterBase(BaseReconstructionAdapter):
    """
    Base class for all 11 external AI reconstruction/backbone/fitting adapters.
    - Strictly checks model checkpoints, dependencies, native SDKs, and third_party repo presence.
    - Executes inference inside GPUMemoryManager (bf16 autocast, inference_mode, peak VRAM tracking),
      supporting isolated per-repo virtualenvs via `third_party/<repo>/rhino_worker.py` or
      direct Python entrypoints when compatible.
    """

    third_party_folder: str = ""
    entrypoint_module: str = ""
    entrypoint_callable: str = "run_inference"
    is_metric_scale: bool = False
    default_topology_id: str = "noselab_canonical_v1"

    def _run_external_inference(
        self,
        views: list[dict[str, Any]],
        options: dict[str, Any],
    ) -> dict[str, Any]:
        """Run isolated subprocess worker or in-process third_party inference."""
        self.ensure_ready()
        repo_dir = (
            self.settings.project_root / "third_party" / self.third_party_folder
            if self.third_party_folder
            else None
        )
        ckpt_paths = [
            cp.resolved_path
            for cp in self.validator.validate_model(self.model_id).checkpoints
            if cp.valid
        ]
        image_paths = [str(v["path"]) for v in views if v.get("path")]

        # 1. Isolated per-repo Python venv if incompatible dependencies exist
        if repo_dir is not None:
            iso_py = SubprocessWorkerRunner.find_isolated_python(repo_dir)
            worker_script = repo_dir / "rhino_worker.py"
            if iso_py is not None and worker_script.exists():
                return SubprocessWorkerRunner.run_worker(
                    iso_py,
                    worker_script,
                    {
                        "model_id": self.model_id,
                        "model_root": str(self.settings.model_root),
                        "checkpoints": ckpt_paths,
                        "images": image_paths,
                        "options": options,
                    },
                )

        # 2. In-process execution with GPUMemoryManager
        if repo_dir is not None and str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        def _load_fn(device: Any, dtype: Any) -> Any:
            if self.entrypoint_module:
                try:
                    mod = importlib.import_module(self.entrypoint_module)
                    return mod
                except Exception as exc:
                    raise MissingModelDependencyError(
                        f"Model '{self.model_id}' weights exist, but Python entrypoint "
                        f"'{self.entrypoint_module}' could not be imported: {exc}",
                        missing_items=[
                            {
                                "model_id": self.model_id,
                                "filename": self.entrypoint_module,
                                "target_path": str(repo_dir or self.settings.third_party_dir),
                                "url": (self.validator.registry.get_model(self.model_id) or {}).get(
                                    "repository", ""
                                ),
                                "reason": f"Import failed: {exc}",
                            }
                        ],
                    ) from exc
            return {"checkpoints": ckpt_paths, "device": str(device), "dtype": str(dtype)}

        def _infer(loaded: Any):
            if hasattr(loaded, self.entrypoint_callable):
                fn = getattr(loaded, self.entrypoint_callable)
                if torch is not None and self.gpu_manager.cuda_available:
                    with torch.autocast(
                        device_type="cuda",
                        dtype=self.gpu_manager.dtype,
                        enabled=True,
                    ):
                        return fn(
                            image_paths=image_paths,
                            checkpoints=ckpt_paths,
                            model_root=str(self.settings.model_root),
                            device=str(self.gpu_manager.device),
                            dtype=str(self.gpu_manager.dtype),
                            options=options,
                        )
                return fn(
                    image_paths=image_paths,
                    checkpoints=ckpt_paths,
                    model_root=str(self.settings.model_root),
                    device=str(self.gpu_manager.device),
                    dtype=str(self.gpu_manager.dtype),
                    options=options,
                )

            raise MissingModelDependencyError(
                f"Adapter '{self.model_id}' requires an inference entrypoint ('{self.entrypoint_module}.{self.entrypoint_callable}' "
                f"or '{repo_dir}/rhino_worker.py') to execute third-party weights.",
                missing_items=[
                    {
                        "model_id": self.model_id,
                        "filename": f"{self.third_party_folder}/rhino_worker.py",
                        "target_path": str(repo_dir or self.settings.third_party_dir),
                        "url": (self.validator.registry.get_model(self.model_id) or {}).get("repository", ""),
                        "reason": "Third-party wrapper script or package not installed in environment.",
                    }
                ],
            )

        return self.gpu_manager.run_model(self.model_id, _load_fn, _infer)

    def _standardize_output(
        self,
        raw: dict[str, Any],
        views: list[dict[str, Any]],
        workflow_name: str,
        inference_time: float,
    ) -> ReconstructionResult:
        template = load_canonical_head(prefer_flame=True)
        verts_reg, lms_3d, cameras, _ = register_multiview_to_head(template, views)

        raw_verts = raw.get("vertices")
        raw_points = raw.get("point_maps")
        point_map_view_ids = tuple(raw.get("point_map_view_ids", ()))
        # External workers return one map per input, in request order, unless they
        # report an explicit subset. An unlabeled subset is ambiguous.
        if raw_points is not None and np.ndim(raw_points) == 4 and not point_map_view_ids:
            if len(raw_points) == len(views):
                point_map_view_ids = tuple(view["view_id"] for view in views)
        if raw_verts is not None:
            src_verts = np.asarray(raw_verts, dtype=np.float32)
            verts_final = register_arbitrary_mesh_to_canonical(src_verts, template, fitted_vertices=verts_reg)
        elif raw_points is not None:
            pts = np.asarray(raw_points, dtype=np.float32).reshape(-1, 3)
            verts_final, lms_3d = refine_nose_from_multiview(
                verts_reg, lms_3d, template, cameras, dense_points_3d=pts
            )
        else:
            verts_final = verts_reg

        raw_tex = raw.get("texture")
        tex_arr = np.asarray(raw_tex, dtype=np.uint8) if raw_tex is not None else None
        scale_val = raw.get("scale_to_mm")
        return ReconstructionResult(
            vertices=verts_final,
            faces=template.faces.copy(),
            uv_coordinates=template.uvs.copy(),
            uv_faces=template.uv_faces.copy(),
            texture=tex_arr,
            point_map_view_ids=point_map_view_ids,
            point_maps=np.asarray(raw_points, dtype=np.float32) if raw_points is not None else None,
            confidence_maps=np.asarray(raw["confidence_maps"], dtype=np.float32)
            if raw.get("confidence_maps") is not None
            else None,
            camera_intrinsics=raw.get("camera_intrinsics") or [c.K.tolist() for c in cameras],
            camera_extrinsics=raw.get("camera_extrinsics")
            or [{"R": c.R.tolist(), "t": c.t.tolist()} for c in cameras],
            landmarks_3d={k: v.tolist() for k, v in lms_3d.items()},
            topology_id=template.topology_id,
            coordinate_system="noselab_right_handed_y_up_z_front",
            units="mm",
            scale_to_mm=float(scale_val) if scale_val is not None else (1000.0 if self.is_metric_scale else None),
            model_name=self.display_name,
            workflow_name=workflow_name,
            inference_time=round(inference_time, 3),
            total_processing_time=round(inference_time, 3),
            peak_gpu_memory_mb=self.gpu_manager.last_peak_vram_mb,
            camera_views=cameras,
            landmark_indices=dict(template.landmark_indices),
        )

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        t0 = time.perf_counter()
        raw = self._run_external_inference(views, options or {})
        dt = time.perf_counter() - t0
        return self._standardize_output(raw, views, workflow_name, dt)
