"""Built-in fast Multi-View Photometric & Nose Silhouette Reconstruction adapter."""

from __future__ import annotations

import time
from typing import Any

from backend.geometry.canonical_head import load_canonical_head
from backend.geometry.nose_refinement import refine_nose_from_multiview
from backend.geometry.registration import register_multiview_to_head
from backend.reconstruction.base import BaseReconstructionAdapter, ReconstructionResult


class MediaPipeMultiViewAdapter(BaseReconstructionAdapter):
    """
    Reconstructs a personalized 3D head directly from multi-view MediaPipe 478 landmarks,
    calibrated PnP bundle cameras, RBF anatomical surface registration, and profile
    dorsal silhouette edge refinement. Runs in <10 seconds with zero external checkpoints.
    """

    model_id = "mediapipe_face_landmarker"
    display_name = "NoseLab Multi-View Photometric + Nose Silhouette"

    def ensure_ready(self) -> None:
        # Photo validation and reconstruction require measured MediaPipe landmarks.
        return

    def run(
        self,
        views: list[dict[str, Any]],
        workflow_name: str,
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        opts = options or {}
        t0 = time.perf_counter()
        prefer_flame = bool(opts.get("prefer_flame", True))
        template = load_canonical_head(prefer_flame=prefer_flame)

        dense_points = opts.get("dense_points_3d")
        verts_reg, lms_3d, cameras, mean_err = register_multiview_to_head(template, views)
        verts_refined, lms_refined = refine_nose_from_multiview(
            verts_reg,
            lms_3d,
            template,
            cameras,
            dense_points_3d=dense_points,
        )

        inference_sec = round(time.perf_counter() - t0, 3)

        intrinsics = [cam.K.tolist() for cam in cameras]
        extrinsics = [
            {"R": cam.R.tolist(), "t": cam.t.tolist(), "reproj_error_px": cam.reproj_error_px}
            for cam in cameras
        ]

        return ReconstructionResult(
            vertices=verts_refined,
            faces=template.faces.copy(),
            uv_coordinates=template.uvs.copy(),
            uv_faces=template.uv_faces.copy(),
            texture=None,  # Generated cleanly in the shared multi-view texture stage
            point_maps=dense_points,
            confidence_maps=None,
            camera_intrinsics=intrinsics,
            camera_extrinsics=extrinsics,
            landmarks_3d={k: v.tolist() for k, v in lms_refined.items()},
            topology_id=template.topology_id,
            coordinate_system="noselab_right_handed_y_up_z_front",
            units="mm",
            scale_to_mm=1.0,
            model_name=self.display_name,
            workflow_name=workflow_name,
            inference_time=inference_sec,
            total_processing_time=inference_sec,
            peak_gpu_memory_mb=0.0,
            camera_views=cameras,
            landmark_indices=dict(template.landmark_indices),
        )
