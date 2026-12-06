"""Photo and video upload endpoints with MediaPipe/OpenCV quality & pose validation."""

from __future__ import annotations

import fcntl
import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.config import Settings, get_settings
from backend.model_manager.registry import get_registry
from backend.preprocessing.face_detection import load_and_check_image
from backend.preprocessing.head_pose import estimate_head_pose, validate_slot_pose
from backend.preprocessing.image_quality import assess_image_quality
from backend.preprocessing.landmarks import extract_landmarks
from backend.preprocessing.video_frames import extract_best_video_frames
from backend.schemas.reconstruction import (
    MAX_UPLOAD_PHOTOS,
    ImageValidationResult,
    LocalizedMessage,
    UploadValidationResponse,
    VideoValidationResult,
)

router = APIRouter(prefix="/api/uploads", tags=["uploads"])


def validate_upload_session(upload_id: str, settings: Settings | None = None) -> UploadValidationResponse:
    settings = settings or get_settings()
    recon_cfg = get_registry().get_reconstruction_config()
    upload_dir = settings.uploads_dir / upload_id
    meta_path = upload_dir / "upload_meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail=f"Upload session '{upload_id}' not found.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    image_results: list[ImageValidationResult] = []
    poses_by_slot: dict[str, float] = {}
    usable_slots: set[str] = set()

    for slot, entry in meta["images"].items():
        fpath = Path(entry["path"])
        loaded = load_and_check_image(fpath)
        if not loaded.valid_format:
            image_results.append(
                ImageValidationResult(
                    slot=slot,
                    filename=entry["filename"],
                    valid=False,
                    face_detected=False,
                    width=0,
                    height=0,
                    blur_score=0.0,
                    brightness=0.0,
                    face_coverage=0.0,
                    messages=[
                        LocalizedMessage(
                            code="invalid_image_format",
                            severity="error",
                            en=loaded.error_en or "Invalid image file.",
                            tr=loaded.error_tr or "Geçersiz görüntü dosyası.",
                        )
                    ],
                )
            )
            continue

        lms = extract_landmarks(loaded.rgb)
        pose = estimate_head_pose(lms, loaded.width, loaded.height) if lms.usable_for_reconstruction else None
        pose_msgs = validate_slot_pose(slot, pose, recon_cfg)
        res = assess_image_quality(
            slot=slot,
            filename=entry["filename"],
            rgb=loaded.rgb,
            landmarks=lms,
            pose=pose,
            pose_messages=pose_msgs,
            recon_cfg=recon_cfg,
            preview_url=f"/api/uploads/{upload_id}/preview/{slot}?v={fpath.stem}",
        )
        image_results.append(res)
        if res.valid:
            usable_slots.add(slot)
            if pose is not None:
                poses_by_slot[slot] = pose.yaw

    video_res: VideoValidationResult | None = None
    has_video = False
    video_entry = meta.get("video")
    if video_entry and Path(video_entry["path"]).exists():
        has_video = True
        frames_dir = upload_dir / "video_preview_frames"
        _, video_res = extract_best_video_frames(
            Path(video_entry["path"]),
            frames_dir,
            recon_cfg,
            max_extra_frames=settings.max_input_images,
            sample_fps=settings.video_sample_fps,
        )

    session_msgs: list[LocalizedMessage] = []
    video_usable = bool(video_res and video_res.valid)
    video_yaws = video_res.covered_yaw_angles if video_usable and video_res else []
    # A head-turn video that covers the front and both ~45° sides replaces the three guided photos.
    video_covers_mandatory = (
        any(abs(y) <= 15.0 for y in video_yaws)
        and any(y >= 30.0 for y in video_yaws)
        and any(y <= -30.0 for y in video_yaws)
    )
    mandatory_complete = {"front", "right_45", "left_45"} <= usable_slots or video_covers_mandatory
    if not usable_slots and not video_usable:
        session_msgs.append(
            LocalizedMessage(
                code="no_usable_photos",
                severity="error",
                en="Add a photo with a clearly visible face, or a short head-turn video, to start reconstruction.",
                tr="Başlamak için yüzün net göründüğü bir fotoğraf ya da kısa bir baş çevirme videosu ekleyin.",
            )
        )

    # Check whether right_45 and left_45 accidentally face the same side
    if "right_45" in poses_by_slot and "left_45" in poses_by_slot:
        yr, yl = poses_by_slot["right_45"], poses_by_slot["left_45"]
        if abs(yr) >= 12.0 and abs(yl) >= 12.0 and (yr * yl > 0):
            session_msgs.append(
                LocalizedMessage(
                    code="same_side_diagonals",
                    severity="warning",
                    en="Right 45° and Left 45° photos appear turned in the same direction. Please check you did not upload the same side twice.",
                    tr="Sağ 45° ve Sol 45° fotoğraflar aynı yöne dönük görünüyor. Aynı tarafı iki kez yüklemediğinizden emin olun.",
                )
            )

    total_usable = len(usable_slots) + (video_res.selected_frames if video_res else 0)
    return UploadValidationResponse(
        upload_id=upload_id,
        valid_for_reconstruction=bool(usable_slots) or video_usable,
        mandatory_complete=mandatory_complete,
        has_video=has_video,
        total_usable_views=total_usable,
        images=image_results,
        video=video_res,
        messages=session_msgs,
    )


@router.post("", response_model=UploadValidationResponse)
def upload_media(
    upload_id: str | None = Form(default=None, pattern=r"^[A-Za-z0-9_-]{1,128}$"),
    front: UploadFile | None = File(default=None),
    right_45: UploadFile | None = File(default=None),
    left_45: UploadFile | None = File(default=None),
    right_90: UploadFile | None = File(default=None),
    left_90: UploadFile | None = File(default=None),
    video: UploadFile | None = File(default=None),
    photos: list[UploadFile] = File(default=[]),
    replace_photo: str | None = Form(default=None),
) -> UploadValidationResponse:
    sid = upload_id or uuid.uuid4().hex[:12]
    guided_photos = {
        "front": front,
        "right_45": right_45,
        "left_45": left_45,
        "right_90": right_90,
        "left_90": left_90,
    }
    named = {slot: file for slot, file in guided_photos.items() if file and file.filename}
    limit_error = f"A session supports up to {MAX_UPLOAD_PHOTOS} photos."
    if len(named) + len(photos) > MAX_UPLOAD_PHOTOS:
        raise HTTPException(status_code=422, detail=limit_error)

    upload_dir = get_settings().uploads_dir / sid
    upload_dir.mkdir(parents=True, exist_ok=True)
    meta_path = upload_dir / "upload_meta.json"
    # Serialize the count check and manifest update across concurrent requests/workers.
    with (upload_dir / ".upload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
            "upload_id": sid, "images": {}, "video": None,
        }
        images = meta["images"]
        if replace_photo is not None:
            if replace_photo not in images or replace_photo in named or len(photos) != 1:
                raise HTTPException(status_code=422, detail="Select one photo to replace an existing image.")
            named[replace_photo] = photos[0]
        else:
            for photo in photos:
                named[f"photo_{uuid.uuid4().hex}"] = photo
        if len(images.keys() | named.keys()) > MAX_UPLOAD_PHOTOS:
            raise HTTPException(status_code=422, detail=limit_error)

        media = dict(named)
        if video and video.filename:
            media["video"] = video
        staged = []
        replaced = []
        try:
            for slot, upload in media.items():
                ext = Path(upload.filename or "").suffix.lower()
                dest = upload_dir / f"{slot}_{uuid.uuid4().hex}{ext}"
                staged.append(dest)
                with dest.open("wb") as output:
                    shutil.copyfileobj(upload.file, output)
                target = meta if slot == "video" else images
                if target.get(slot):
                    replaced.append(Path(target[slot]["path"]))
                target[slot] = {"filename": upload.filename, "path": str(dest)}
            temp_meta = meta_path.with_suffix(".tmp")
            temp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            temp_meta.replace(meta_path)
        except Exception:
            for path in staged:
                path.unlink(missing_ok=True)
            raise
        for path in replaced:
            path.unlink(missing_ok=True)
        return validate_upload_session(sid)


@router.post("/validate", response_model=UploadValidationResponse)
async def validate_uploads(upload_id: str = Form(...)) -> UploadValidationResponse:
    return validate_upload_session(upload_id)


@router.get("/{upload_id}/preview/{slot}")
def get_upload_preview(upload_id: str, slot: str) -> FileResponse:
    settings = get_settings()
    meta_path = settings.uploads_dir / upload_id / "upload_meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Upload session not found.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    entry = meta.get("images", {}).get(slot)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Slot '{slot}' not found.")
    fpath = Path(entry["path"])
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Image file not found.")
    return FileResponse(fpath)


@router.delete("/{upload_id}")
def delete_upload_session(upload_id: str) -> dict[str, Any]:
    settings = get_settings()
    upload_dir = settings.uploads_dir / upload_id
    if not upload_dir.exists():
        raise HTTPException(status_code=404, detail="Upload session not found.")
    shutil.rmtree(upload_dir, ignore_errors=True)
    return {"deleted": True, "upload_id": upload_id}
