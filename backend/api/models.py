"""Health, model registry, checkpoint download, and workflow catalog endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.config import get_settings
from backend.model_manager.cache import ModelCache
from backend.model_manager.downloader import ModelDownloader
from backend.model_manager.loader import get_gpu_manager
from backend.model_manager.validator import ModelValidator
from backend.reconstruction.manager import get_reconstruction_manager
from backend.reconstruction.workflow_settings import settings_for
from backend.schemas.models import (
    DownloadProgressResponse,
    DownloadRequest,
    HealthResponse,
    ModelInfo,
    ModelStatus,
    WorkflowInfo,
    WorkflowsResponse,
)

router = APIRouter(prefix="/api", tags=["models"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    settings = get_settings()
    gpu = get_gpu_manager().hardware_summary()
    cache = ModelCache(settings)
    validator = ModelValidator(settings=settings, cache=cache)
    workflows, _ = validator.list_workflow_infos()
    ready_count = sum(1 for w in workflows if w.ready)
    mroot, using_fb, hint = settings.model_root_info

    return HealthResponse(
        status="ok",
        cuda_available=gpu["cuda_available"],
        gpu_name=gpu["gpu_name"],
        gpu_vram_total_mb=gpu["gpu_vram_total_mb"],
        gpu_vram_free_mb=gpu["gpu_vram_free_mb"],
        cuda_version=gpu["cuda_version"],
        torch_version=gpu["torch_version"],
        device_selected=gpu["device_selected"],
        precision_selected=gpu["precision_selected"],
        model_root=str(mroot),
        model_root_configured=settings.model_root_configured,
        model_root_using_fallback=using_fb,
        model_root_hint=hint,
        disk_free_gb=cache.disk_free_gb(),
        ready_workflows=ready_count,
        total_workflows=len(workflows),
    )


@router.get("/models", response_model=list[ModelInfo])
def list_models() -> list[ModelInfo]:
    return ModelValidator().list_model_infos()


@router.get("/models/{model_id}", response_model=ModelInfo)
def get_model(model_id: str) -> ModelInfo:
    validator = ModelValidator()
    for m in validator.list_model_infos():
        if m.id == model_id:
            return m
    raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")


@router.get("/models/{model_id}/status", response_model=ModelStatus)
def get_model_status(model_id: str) -> ModelStatus:
    validator = ModelValidator()
    if not validator.registry.get_model(model_id):
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
    return validator.validate_model(model_id)


@router.post("/models/{model_id}/download", response_model=DownloadProgressResponse)
def download_model(model_id: str, body: DownloadRequest | None = None) -> DownloadProgressResponse:
    validator = ModelValidator()
    if not validator.registry.get_model(model_id):
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
    force = bool(body.force) if body else False
    return ModelDownloader(validator=validator).download_model(model_id, force=force)


@router.get("/workflows", response_model=WorkflowsResponse)
def list_workflows() -> WorkflowsResponse:
    validator = ModelValidator()
    workflows, opts = validator.list_workflow_infos()
    mgr = get_reconstruction_manager()
    for w in workflows:
        w.settings = settings_for(w.id)
        measured = mgr.get_last_metrics(w.id)
        if measured:
            w.last_measured_time_sec, w.last_measured_vram_mb = measured
    return WorkflowsResponse(workflows=workflows, experimental_options=opts)


@router.get("/workflows/{workflow_id}", response_model=WorkflowInfo)
def get_workflow(workflow_id: str) -> WorkflowInfo:
    validator = ModelValidator()
    wf = validator.registry.get_workflow(workflow_id)
    if not wf:
        raise HTTPException(status_code=404, detail=f"Workflow '{workflow_id}' not found.")
    info = validator.validate_workflow(wf)
    info.settings = settings_for(workflow_id)
    measured = get_reconstruction_manager().get_last_metrics(workflow_id)
    if measured:
        info.last_measured_time_sec, info.last_measured_vram_mb = measured
    return info
