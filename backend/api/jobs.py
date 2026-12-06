"""Job status, SSE real-time progress, cancellation, mesh/weights retrieval, and privacy deletion."""

from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from backend.reconstruction.manager import JobBusyError, get_reconstruction_manager
from backend.schemas.reconstruction import (
    JobSummaryResponse,
    MeshPayloadResponse,
    WeightsPayloadResponse,
)

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobSummaryResponse)
def get_job_status(job_id: str) -> JobSummaryResponse:
    job = get_reconstruction_manager().get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job.to_summary()


@router.get("/{job_id}/progress")
async def stream_job_progress(job_id: str) -> StreamingResponse:
    mgr = get_reconstruction_manager()
    job = mgr.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    loop = asyncio.get_running_loop()
    queue = mgr.subscribe(job_id, loop)
    if queue is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    async def event_stream() -> AsyncIterator[str]:
        try:
            while True:
                try:
                    evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                    payload = evt.model_dump_json()
                    yield f"event: progress\ndata: {payload}\n\n"
                    if evt.status in ("completed", "failed", "cancelled"):
                        break
                except asyncio.TimeoutError:
                    # Send heartbeat keepalive with current status
                    current = mgr.get_job(job_id)
                    if not current:
                        break
                    yield f"event: progress\ndata: {current.to_progress_event().model_dump_json()}\n\n"
                    if current.status in ("completed", "failed", "cancelled"):
                        break
        finally:
            mgr.unsubscribe(job_id, queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    ok = get_reconstruction_manager().cancel_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return {"cancelled": True, "job_id": job_id}


@router.get("/{job_id}/mesh", response_model=MeshPayloadResponse)
def get_job_mesh(job_id: str) -> MeshPayloadResponse:
    try:
        payload = get_reconstruction_manager().load_mesh_payload(job_id)
        return MeshPayloadResponse(**payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{job_id}/weights", response_model=WeightsPayloadResponse)
def get_job_weights(job_id: str) -> WeightsPayloadResponse:
    try:
        payload = get_reconstruction_manager().load_weights_payload(job_id)
        return WeightsPayloadResponse(**payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{job_id}/metadata")
def get_job_metadata(job_id: str) -> dict:
    job = get_reconstruction_manager().get_job(job_id)
    if not job or not job.job_dir or not (job.job_dir / "metadata.json").exists():
        raise HTTPException(status_code=404, detail=f"Metadata not found for job '{job_id}'.")
    return json.loads((job.job_dir / "metadata.json").read_text(encoding="utf-8"))


@router.get("/{job_id}/texture")
def get_job_texture(job_id: str) -> FileResponse:
    job = get_reconstruction_manager().get_job(job_id)
    if not job or not job.job_dir or not (job.job_dir / "texture.png").exists():
        raise HTTPException(status_code=404, detail=f"Texture not found for job '{job_id}'.")
    return FileResponse(job.job_dir / "texture.png", media_type="image/png")


@router.get("/{job_id}/observed-mask")
def get_job_observed_mask(job_id: str) -> FileResponse:
    job = get_reconstruction_manager().get_job(job_id)
    if not job or not job.job_dir or not (job.job_dir / "observed_mask.png").exists():
        raise HTTPException(status_code=404, detail=f"Observed mask not found for job '{job_id}'.")
    return FileResponse(job.job_dir / "observed_mask.png", media_type="image/png")


@router.delete("/{job_id}")
def delete_job(job_id: str) -> dict:
    manager = get_reconstruction_manager()
    with manager.artifact_lock:
        job = manager.get_job(job_id)
        try:
            deleted = manager.delete_job_and_data(job_id)
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail="Could not delete all personal data. Retry deletion.") from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return {"deleted": True, "job_id": job_id, "upload_link_known": bool(job and job.upload_link_known)}
