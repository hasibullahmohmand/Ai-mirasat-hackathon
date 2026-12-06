"""Reconstruction job start and instant sample head endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.reconstruction.manager import get_reconstruction_manager
from backend.schemas.reconstruction import JobSummaryResponse, ReconstructRequest

router = APIRouter(prefix="/api", tags=["reconstruction"])


@router.post("/reconstruct", response_model=JobSummaryResponse)
def start_reconstruction(req: ReconstructRequest) -> JobSummaryResponse:
    mgr = get_reconstruction_manager()
    try:
        job = mgr.start_reconstruction(
            upload_id=req.upload_id,
            workflow_id=req.workflow_id,
            backbone_id=req.backbone_id,
            fitting_id=req.fitting_id,
            texture_resolution=req.texture_resolution,
            max_input_images=req.max_input_images,
            allow_baseline_fallback=req.allow_baseline_fallback,
            settings=req.settings,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:  # unknown / invalid workflow setting
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return job.to_summary()


@router.post("/demo/sample", response_model=JobSummaryResponse)
def create_sample_demo() -> JobSummaryResponse:
    """Create an immediate textured sample head job for instant UI & slider testing."""
    job = get_reconstruction_manager().create_sample_demo_job()
    return job.to_summary()
