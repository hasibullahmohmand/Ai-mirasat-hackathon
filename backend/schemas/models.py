"""Pydantic schemas for models, workflows, and health endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


CheckpointStatusType = Literal[
    "ready",
    "auto_downloadable",
    "missing",
    "requires_manual_download",
    "requires_auth",
    "invalid",
]

ModelAvailabilityType = Literal[
    "ready",
    "auto_downloadable",
    "missing_checkpoints",
    "requires_manual_download",
    "requires_auth",
    "invalid_checkpoint",
    "incompatible_hardware",
    "missing_dependency",
]


class CheckpointStatus(BaseModel):
    filename: str
    path: str
    resolved_path: str
    exists: bool
    valid: bool
    size_mb: float | None = None
    actual_size_mb: float | None = None
    url: str | None = None
    download_page: str | None = None
    required: bool = True
    auto_downloadable: bool = False
    requires_auth: bool = False
    requires_manual: bool = False
    status: CheckpointStatusType
    message: str


class ModelStatus(BaseModel):
    model_id: str
    available: bool
    status: ModelAvailabilityType
    hardware_compatible: bool
    hardware_message: str | None = None
    missing_dependencies: list[str] = Field(default_factory=list)
    checkpoints: list[CheckpointStatus] = Field(default_factory=list)
    instructions: str | None = None


class ModelInfo(BaseModel):
    id: str
    name: str
    provider: str
    type: str
    repository: str | None = None
    third_party_dir: str | None = None
    device: str = "cuda"
    min_vram_mb: int = 0
    license: str = "Unknown"
    commercial_use: bool = False
    notes: str | None = None
    dependencies: list[str] = Field(default_factory=list)
    requires_native_sdk: str | None = None
    status: ModelStatus


class WorkflowInfo(BaseModel):
    id: str
    order: int
    name: str
    provider: str
    category: Literal["direct", "geometry", "hybrid"]
    priority: Literal["S", "A"]
    experimental: bool = False
    backbone_id: str | None = None
    fitting_id: str | None = None
    purpose_en: str
    purpose_tr: str
    dependencies: list[str] = Field(default_factory=list)
    supported_inputs: list[str] = Field(default_factory=list)
    estimated_time_sec: int = 30
    estimated_vram_mb: int = 2000
    topology_id: str = "noselab_canonical_v1"
    ready: bool
    auto_downloadable: bool
    missing_models: list[str] = Field(default_factory=list)
    status_summary: str
    last_measured_time_sec: float | None = None
    last_measured_vram_mb: float | None = None
    settings: list[dict[str, Any]] = Field(default_factory=list)


class ExperimentalCompatibility(BaseModel):
    backbones: list[dict[str, str]]
    fittings: list[dict[str, str]]


class WorkflowsResponse(BaseModel):
    workflows: list[WorkflowInfo]
    experimental_options: ExperimentalCompatibility


class DownloadRequest(BaseModel):
    force: bool = False


class DownloadProgressResponse(BaseModel):
    model_id: str
    status: Literal["started", "completed", "already_ready", "manual_required", "error"]
    message: str
    downloaded_files: list[str] = Field(default_factory=list)
    manual_instructions: list[dict[str, str]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    cuda_available: bool
    gpu_name: str | None = None
    gpu_vram_total_mb: float | None = None
    gpu_vram_free_mb: float | None = None
    cuda_version: str | None = None
    torch_version: str
    device_selected: str
    precision_selected: str
    model_root: str
    model_root_configured: str
    model_root_using_fallback: bool
    model_root_hint: str | None = None
    disk_free_gb: float
    ready_workflows: int
    total_workflows: int
