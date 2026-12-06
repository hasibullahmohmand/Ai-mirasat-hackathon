"""Shared mesh processing, alignment, registration, nose refinement, head completion, and validation."""

from backend.geometry.alignment import align_head_to_canonical_axes
from backend.geometry.canonical_head import CanonicalHeadTemplate, load_canonical_head
from backend.geometry.head_completion import complete_missing_head_regions
from backend.geometry.mesh_validation import MeshValidationStats, clean_and_validate_mesh, compute_vertex_normals
from backend.geometry.nose_refinement import refine_nose_from_multiview
from backend.geometry.registration import CameraView, register_multiview_to_head
from backend.geometry.scaling import calibrate_scale_to_mm
from backend.geometry.topology import register_arbitrary_mesh_to_canonical

__all__ = [
    "CanonicalHeadTemplate",
    "load_canonical_head",
    "align_head_to_canonical_axes",
    "calibrate_scale_to_mm",
    "CameraView",
    "register_multiview_to_head",
    "refine_nose_from_multiview",
    "complete_missing_head_regions",
    "register_arbitrary_mesh_to_canonical",
    "MeshValidationStats",
    "clean_and_validate_mesh",
    "compute_vertex_normals",
]
