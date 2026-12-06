"""Pydantic schemas for uploads, reconstruction jobs, deformation, measurements, and exports."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


MAX_UPLOAD_PHOTOS = 10


class LocalizedMessage(BaseModel):
    code: str
    severity: Literal["info", "warning", "error"]
    en: str
    tr: str


class PoseEstimate(BaseModel):
    yaw: float
    pitch: float
    roll: float


class ImageValidationResult(BaseModel):
    slot: str
    filename: str
    valid: bool
    face_detected: bool
    landmark_source: str | None = None
    width: int
    height: int
    blur_score: float
    brightness: float
    face_coverage: float
    pose: PoseEstimate | None = None
    messages: list[LocalizedMessage] = Field(default_factory=list)
    preview_url: str | None = None


class VideoValidationResult(BaseModel):
    filename: str
    valid: bool
    duration_sec: float
    fps: float
    total_frames: int
    extracted_candidates: int
    selected_frames: int
    covered_yaw_angles: list[float] = Field(default_factory=list)
    messages: list[LocalizedMessage] = Field(default_factory=list)


class UploadValidationResponse(BaseModel):
    upload_id: str
    valid_for_reconstruction: bool
    mandatory_complete: bool
    has_video: bool
    total_usable_views: int
    images: list[ImageValidationResult] = Field(default_factory=list)
    video: VideoValidationResult | None = None
    messages: list[LocalizedMessage] = Field(default_factory=list)


class ReconstructRequest(BaseModel):
    upload_id: str
    workflow_id: str = "mediapipe_mv_fusion"
    backbone_id: str | None = None
    fitting_id: str | None = None
    texture_resolution: int = Field(default=2048, ge=512, le=4096)
    max_input_images: int = Field(default=16, ge=1, le=32)
    allow_baseline_fallback: bool = False
    # Per-workflow tunables (see backend/reconstruction/workflow_settings.py); validated server-side.
    settings: dict[str, float | int | bool] = Field(default_factory=dict)


class JobProgressEvent(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    stage: str
    stage_label_en: str
    stage_label_tr: str
    progress: int = Field(ge=0, le=100)
    elapsed_sec: float
    estimated_remaining_sec: float | None = None
    peak_gpu_memory_mb: float = 0.0
    error: str | None = None
    missing_dependencies: list[dict[str, str]] = Field(default_factory=list)


class JobSummaryResponse(BaseModel):
    job_id: str
    upload_id: str | None = None
    workflow_id: str
    workflow_name: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    stage: str
    progress: int
    elapsed_sec: float
    inference_time_sec: float | None = None
    total_processing_time_sec: float | None = None
    peak_gpu_memory_mb: float = 0.0
    error: str | None = None
    missing_dependencies: list[dict[str, str]] = Field(default_factory=list)
    mesh_available: bool = False
    weights_available: bool = False
    texture_available: bool = False


class NoseToolSpec(BaseModel):
    id: str
    order: int
    name_en: str
    name_tr: str
    unit: str
    min: float
    max: float
    step: float
    default: float
    priority: Literal["mandatory", "additional"]
    reference_view: str
    secondary_view: str | None = None
    symmetric: bool
    description_en: str
    description_tr: str


class MeshPayloadResponse(BaseModel):
    job_id: str
    topology_id: str
    vertex_count: int
    triangle_count: int
    scale_to_mm: float
    calibrated: bool
    positions: list[float]  # flattened float list in mm (centered at head origin)
    normals: list[float]
    uvs: list[float]
    indices: list[int]
    landmarks_3d: dict[str, list[float]]
    landmark_indices: dict[str, int] = Field(default_factory=dict)
    texture_url: str | None = None
    observed_mask_url: str | None = None
    metadata: dict


class WeightsPayloadResponse(BaseModel):
    job_id: str
    topology_id: str
    vertex_count: int
    tools: list[NoseToolSpec]
    weights: dict[str, list[float]]
    anchors: dict[str, list[float]]
    midline_deviation_x: list[float]


class ExportRequest(BaseModel):
    changes: dict[str, float] = Field(default_factory=dict)
    calibrated: bool = False
    custom_ipd_mm: float | None = Field(default=None, ge=45.0, le=80.0)
    comparison_sheet_png_base64: str | None = None
    view_snapshots_base64: dict[str, str] | None = None


class ExportFileEntry(BaseModel):
    name: str
    label_en: str
    label_tr: str
    size_bytes: int
    download_url: str


class ExportResponse(BaseModel):
    job_id: str
    export_id: str
    files: list[ExportFileEntry]
    bundle_zip_url: str | None = None
    measurements: dict
