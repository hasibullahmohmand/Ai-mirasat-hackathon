"""Hybrid and direct reconstruction workflows."""

from __future__ import annotations

import time
from typing import Any

from backend.reconstruction.adapters import ADAPTER_CLASSES
from backend.reconstruction.base import BaseWorkflow, ReconstructionResult


class HybridBackboneFittingWorkflow(BaseWorkflow):
    """
    Two-stage experimental hybrid workflow:
    1) Execute geometry backbone adapter to generate dense point maps & camera poses.
    2) Unload backbone VRAM, then execute compatible facial fitting adapter (or canonical RBF).
    """

    backbone_id: str = ""
    fitting_id: str = ""

    def execute(
        self,
        views: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
    ) -> ReconstructionResult:
        t0 = time.perf_counter()
        opts = dict(options or {})

        backbone_cls = ADAPTER_CLASSES.get(self.backbone_id)
        if backbone_cls is None:
            raise ValueError(f"Unknown geometry backbone adapter '{self.backbone_id}'.")

        backbone_adapter = backbone_cls(self.settings, self.validator, self.gpu_manager)
        backbone_res = backbone_adapter.run(views, workflow_name=self.workflow_name, options=opts)

        fitting_opts = dict(opts)
        if backbone_res.point_maps is not None:
            fitting_opts["point_maps_grid"] = backbone_res.point_maps
            fitting_opts["point_map_view_ids"] = backbone_res.point_map_view_ids
            fitting_opts["dense_points_3d"] = backbone_res.point_maps
        if backbone_res.confidence_maps is not None:
            fitting_opts["confidence_maps"] = backbone_res.confidence_maps
        if backbone_res.camera_intrinsics is not None:
            fitting_opts["camera_intrinsics"] = backbone_res.camera_intrinsics
        if backbone_res.camera_extrinsics is not None:
            fitting_opts["camera_extrinsics"] = backbone_res.camera_extrinsics
        if backbone_res.scale_to_mm is not None:
            fitting_opts["scale_to_mm"] = backbone_res.scale_to_mm
        fitting_opts["backbone_peak_vram_mb"] = backbone_res.peak_gpu_memory_mb

        fitting_key = "mediapipe_mv" if self.fitting_id == "canonical_nose_rbf" else self.fitting_id
        fitting_cls = ADAPTER_CLASSES.get(fitting_key)
        if fitting_cls is None:
            raise ValueError(f"Unknown facial fitting adapter '{self.fitting_id}'.")

        fitting_adapter = fitting_cls(self.settings, self.validator, self.gpu_manager)
        final_res = fitting_adapter.run(views, workflow_name=self.workflow_name, options=fitting_opts)
        # Keep the backbone's dense geometry as evidence for the shared full-head stage.
        if final_res.point_maps is None and backbone_res.point_maps is not None:
            final_res.point_maps = backbone_res.point_maps
            final_res.confidence_maps = backbone_res.confidence_maps
            final_res.point_map_view_ids = backbone_res.point_map_view_ids
        final_res.inference_time = round(backbone_res.inference_time + final_res.inference_time, 3)
        final_res.peak_gpu_memory_mb = max(
            float(backbone_res.peak_gpu_memory_mb or 0.0),
            float(final_res.peak_gpu_memory_mb or 0.0),
        )
        if backbone_res.scale_to_mm is not None and final_res.scale_to_mm is None:
            final_res.scale_to_mm = backbone_res.scale_to_mm
        return self._timed_result(t0, final_res)


from backend.reconstruction.workflows.da3_pixel3dmm import DA3Pixel3DMMWorkflow
from backend.reconstruction.workflows.dvlt_gnm import DVLTGNMWorkflow
from backend.reconstruction.workflows.dvlt_maxine import DVLTMaxineWorkflow
from backend.reconstruction.workflows.dvlt_pixel3dmm import DVLTPixel3DMMWorkflow
from backend.reconstruction.workflows.mapanything_gnm import MapAnythingGNMWorkflow
from backend.reconstruction.workflows.omega_pixel3dmm import OmegaPixel3DMMWorkflow
from backend.reconstruction.workflows.vggt_gnm import VGGTGNMWorkflow

HYBRID_WORKFLOW_CLASSES = {
    "dvlt_pixel3dmm": DVLTPixel3DMMWorkflow,
    "dvlt_maxine": DVLTMaxineWorkflow,
    "vggt_gnm": VGGTGNMWorkflow,
    "dvlt_gnm": DVLTGNMWorkflow,
    "mapanything_gnm": MapAnythingGNMWorkflow,
    "omega_pixel3dmm": OmegaPixel3DMMWorkflow,
    "da3_pixel3dmm": DA3Pixel3DMMWorkflow,
}

__all__ = [
    "HybridBackboneFittingWorkflow",
    "HYBRID_WORKFLOW_CLASSES",
    "DVLTPixel3DMMWorkflow",
    "DVLTMaxineWorkflow",
    "VGGTGNMWorkflow",
    "DVLTGNMWorkflow",
    "MapAnythingGNMWorkflow",
    "OmegaPixel3DMMWorkflow",
    "DA3Pixel3DMMWorkflow",
]
