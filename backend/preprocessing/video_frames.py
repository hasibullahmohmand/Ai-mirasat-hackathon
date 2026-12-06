"""Video frame selection for head-turn videos (MediaPipe landmarks + OpenCV quality scoring).

Pipeline
1. Decode every frame. Within each short window (``native_fps / sample_fps`` frames) keep only the
   sharpest one, measured inside the last detected face box. Motion blur peaks in the middle of a
   head turn, so the sharpest frame of a window is often not the frame a fixed stride would hit.
2. Run MediaPipe 478-landmark detection on that frame only, then estimate head pose.
3. Score each candidate: face sharpness (relative to frames at a similar angle), open eyes, closed
   mouth, head tilt close to the video's typical tilt, exposure, and no cropping at the frame edge.
4. Pick the best frame near each target yaw, then fill the rest with well-separated good frames.
5. Decode the selected frames again (so full-resolution pixels are kept only for those) and save them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.preprocessing.head_pose import estimate_head_pose
from backend.preprocessing.landmarks import LandmarkResult, extract_landmarks
from backend.schemas.reconstruction import LocalizedMessage, VideoValidationResult

# MediaPipe face-mesh indices (subject's right eye = image left).
_RIGHT_EYE = {"corners": (33, 133), "lids": ((160, 144), (158, 153))}
_LEFT_EYE = {"corners": (362, 263), "lids": ((385, 380), (387, 373))}
_MOUTH_INNER = (13, 14)
_MOUTH_CORNERS = (78, 308)

BLINK_EAR = 0.15  # eye aspect ratio below this = eyes closed
OPEN_MOUTH_MAR = 0.12  # inner-lip gap / mouth width above this = talking / open mouth
MAX_DETECTIONS = 300  # bounds MediaPipe calls for long videos (window widens instead of truncating)
MIN_YAW_SPACING = 8.0


@dataclass
class SelectedVideoFrame:
    frame_index: int
    timestamp_sec: float
    yaw: float
    pitch: float
    roll: float
    score: float
    rgb: np.ndarray
    landmarks: LandmarkResult
    image_path: Path | None = None


@dataclass
class _Candidate:
    frame_index: int
    yaw: float
    pitch: float
    roll: float
    sharpness: float
    eye_ratio: float
    mouth_ratio: float
    brightness: float
    coverage: float
    truncated: bool
    landmarks: LandmarkResult
    quality: float = 0.0
    flags: list[str] = field(default_factory=list)


def _crop_sharpness(gray: np.ndarray, bbox: tuple[int, int, int, int] | None) -> float:
    """Variance of Laplacian on the (slightly expanded) face crop, resized to a fixed size."""
    h, w = gray.shape[:2]
    crop = gray
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        if x2 > x1 + 20 and y2 > y1 + 20:
            mx, my = int((x2 - x1) * 0.1), int((y2 - y1) * 0.1)
            crop = gray[max(0, y1 - my) : min(h, y2 + my), max(0, x1 - mx) : min(w, x2 + mx)]
    if crop.size == 0:
        crop = gray
    # Fixed working size keeps the measure comparable across frames and resolutions.
    side = 256.0 / float(max(crop.shape[:2]))
    crop = cv2.resize(crop, (max(16, int(crop.shape[1] * side)), max(16, int(crop.shape[0] * side))),
                      interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def _dist(px: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(px[a, :2] - px[b, :2]))


def _eye_ratio(px: np.ndarray) -> float:
    """Eye aspect ratio of the more visible eye (the far eye is foreshortened on turned heads)."""
    best_width, ratio = 0.0, 0.0
    for eye in (_RIGHT_EYE, _LEFT_EYE):
        width = _dist(px, *eye["corners"])
        if width > best_width:
            best_width = width
            ratio = sum(_dist(px, a, b) for a, b in eye["lids"]) / (2.0 * max(width, 1e-6))
    return ratio


def _mouth_ratio(px: np.ndarray) -> float:
    return _dist(px, *_MOUTH_INNER) / max(_dist(px, *_MOUTH_CORNERS), 1e-6)


def _brightness(gray: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = bbox
    crop = gray[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
    return float(crop.mean()) if crop.size else float(gray.mean())


def _is_truncated(bbox: tuple[int, int, int, int], w: int, h: int) -> bool:
    x1, y1, x2, y2 = bbox
    margin = 2
    return x1 <= margin or y1 <= margin or x2 >= w - margin or y2 >= h - margin


def _invalid_result(name: str, code: str, en: str, tr: str, **stats: Any) -> VideoValidationResult:
    return VideoValidationResult(
        filename=name,
        valid=False,
        duration_sec=stats.get("duration_sec", 0.0),
        fps=stats.get("fps", 0.0),
        total_frames=stats.get("total_frames", 0),
        extracted_candidates=stats.get("extracted_candidates", 0),
        selected_frames=0,
        messages=[LocalizedMessage(code=code, severity="warning", en=en, tr=tr)],
    )


def _open_capture(video_path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(video_path))
    # Phone videos store rotation as metadata; make sure frames come out upright.
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def _score_candidates(cands: list[_Candidate]) -> None:
    """Assign a quality in ~[0, 2] to each candidate. Sharpness is judged against frames at a similar
    yaw, because profile crops have less texture than frontal ones even when perfectly sharp."""
    pitches = np.array([c.pitch for c in cands])
    rolls = np.array([c.roll for c in cands])
    covs = np.array([c.coverage for c in cands])
    med_pitch, med_roll = float(np.median(pitches)), float(np.median(rolls))
    med_cov = float(np.median(covs)) or 1e-6
    yaws = np.array([c.yaw for c in cands])
    sharp = np.array([c.sharpness for c in cands])

    for i, c in enumerate(cands):
        near = sharp[np.abs(yaws - c.yaw) <= 15.0]
        ref = float(np.median(near)) if near.size else float(np.median(sharp))
        q = float(np.clip(c.sharpness / max(ref, 1e-6), 0.0, 2.0))

        if c.eye_ratio < BLINK_EAR:
            q *= 0.15
            c.flags.append("blink")
        if c.mouth_ratio > OPEN_MOUTH_MAR:
            q *= 0.5
            c.flags.append("mouth_open")
        # Consistent head tilt across frames matters more than absolute tilt (camera height varies).
        q *= max(0.3, 1.0 - abs(c.pitch - med_pitch) / 25.0)
        q *= max(0.4, 1.0 - abs(c.roll - med_roll) / 30.0)
        if c.brightness < 45.0 or c.brightness > 225.0:
            q *= 0.5
            c.flags.append("exposure")
        if c.truncated:
            q *= 0.6
            c.flags.append("cropped")
        q *= float(np.clip(c.coverage / med_cov, 0.6, 1.15))
        c.quality = round(q, 4)


def _select(cands: list[_Candidate], target_yaws: list[float], limit: int) -> list[_Candidate]:
    if limit <= 0 or not cands:
        return []
    targets = sorted(set(target_yaws), key=abs)  # frontal anchor first
    sorted_targets = sorted(targets)
    good_floor = 0.35 * float(np.median([c.quality for c in cands]))
    chosen: list[_Candidate] = []
    used: set[int] = set()

    for t in targets:
        if len(chosen) >= limit:
            break
        k = sorted_targets.index(t)
        gaps = [abs(t - sorted_targets[j]) for j in (k - 1, k + 1) if 0 <= j < len(sorted_targets)]
        tol = float(np.clip(min(gaps) / 2.0 if gaps else 15.0, 7.5, 15.0))
        pool = [
            c for c in cands
            if c.frame_index not in used and abs(c.yaw - t) <= tol
            and all(abs(c.yaw - s.yaw) >= MIN_YAW_SPACING * 0.5 for s in chosen)
        ]
        if not pool:
            continue
        best = max(pool, key=lambda c: c.quality * math.exp(-0.7 * ((c.yaw - t) / tol) ** 2))
        if best.quality < good_floor and any(c.quality >= good_floor for c in pool):
            best = max((c for c in pool if c.quality >= good_floor), key=lambda c: c.quality)
        chosen.append(best)
        used.add(best.frame_index)

    # Fill remaining slots: widest yaw gap first, then quality.
    while len(chosen) < limit:
        pool = [c for c in cands if c.frame_index not in used and c.quality >= good_floor]
        if not pool:
            break

        def sep(c: _Candidate) -> float:
            return min((abs(c.yaw - s.yaw) for s in chosen), default=180.0)

        pool = [c for c in pool if sep(c) >= MIN_YAW_SPACING]
        if not pool:
            break
        best = max(pool, key=lambda c: (round(sep(c) / 10.0), c.quality))
        chosen.append(best)
        used.add(best.frame_index)
    return chosen


def extract_best_video_frames(
    video_path: Path,
    output_dir: Path,
    recon_cfg: dict[str, Any],
    max_extra_frames: int = 10,
    sample_fps: float | None = None,
) -> tuple[list[SelectedVideoFrame], VideoValidationResult]:
    """Select sharp, open-eyed, angularly diverse frames from a head-turn video."""
    cfg = recon_cfg.get("preprocessing", {})
    fps_target = float(sample_fps or cfg.get("video_sample_fps", 10.0))
    target_yaws = [float(a) for a in cfg.get("target_yaw_angles", [-90, -60, -45, -30, 0, 30, 45, 60, 90])]
    name = video_path.name

    cap = _open_capture(video_path)
    if not cap.isOpened():
        return [], _invalid_result(
            name, "video_open_failed",
            "Could not open the video file. Try MP4 (H.264) or MOV.",
            "Video dosyası açılamadı. MP4 (H.264) veya MOV deneyin.",
        )

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if native_fps <= 0.1 or native_fps > 240.0:
        native_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    window = max(1, int(round(native_fps / max(0.5, fps_target))))
    if total_frames > 0:
        window = max(window, math.ceil(total_frames / MAX_DETECTIONS))

    # Pass 1: sharpest frame per window -> MediaPipe -> candidate.
    candidates: list[_Candidate] = []
    last_bbox: tuple[int, int, int, int] | None = None
    best: tuple[float, int, np.ndarray, np.ndarray] | None = None  # (sharpness, index, bgr, gray)
    frame_idx = 0

    def flush() -> None:
        nonlocal last_bbox
        if best is None:
            return
        _, idx, bgr, gray = best
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        lms = extract_landmarks(rgb)
        if not (lms.usable_for_reconstruction and lms.face_coverage >= 0.03):
            return
        pose = estimate_head_pose(lms, w, h)
        if pose is None:
            return
        last_bbox = lms.bbox
        px = lms.landmarks_px
        candidates.append(_Candidate(
            frame_index=idx, yaw=float(pose.yaw), pitch=float(pose.pitch), roll=float(pose.roll),
            sharpness=_crop_sharpness(gray, lms.bbox), eye_ratio=_eye_ratio(px), mouth_ratio=_mouth_ratio(px),
            brightness=_brightness(gray, lms.bbox), coverage=float(lms.face_coverage),
            truncated=_is_truncated(lms.bbox, w, h), landmarks=lms,
        ))

    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        s = _crop_sharpness(gray, last_bbox)
        if best is None or s > best[0]:
            best = (s, frame_idx, bgr, gray)
        frame_idx += 1
        if frame_idx % window == 0:
            flush()
            best = None
    flush()
    cap.release()

    total_frames = frame_idx or total_frames
    duration_sec = round(total_frames / native_fps, 2)
    stats = {"duration_sec": duration_sec, "fps": round(native_fps, 2), "total_frames": total_frames,
             "extracted_candidates": len(candidates)}
    if not candidates:
        return [], _invalid_result(
            name, "video_no_faces",
            "No clear face was found in the video. Film the face filling the frame, in even light.",
            "Videoda net bir yüz bulunamadı. Yüz kadrajı dolduracak şekilde, eşit ışıkta çekin.",
            **stats,
        )

    _score_candidates(candidates)
    chosen = _select(candidates, target_yaws, max_extra_frames)

    # Pass 2: decode only the chosen frames at full resolution.
    wanted = {c.frame_index: c for c in chosen}
    frames: dict[int, np.ndarray] = {}
    cap = _open_capture(video_path)
    idx = 0
    last_wanted = max(wanted) if wanted else -1
    while idx <= last_wanted:
        if idx in wanted:
            ok, bgr = cap.read()
            if not ok:
                break
            frames[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif not cap.grab():
            break
        idx += 1
    cap.release()

    selected: list[SelectedVideoFrame] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for c in sorted((c for c in chosen if c.frame_index in frames), key=lambda c: c.yaw):
        rgb = frames[c.frame_index]
        frame = SelectedVideoFrame(
            frame_index=c.frame_index, timestamp_sec=round(c.frame_index / native_fps, 2),
            yaw=c.yaw, pitch=c.pitch, roll=c.roll, score=c.quality, rgb=rgb, landmarks=c.landmarks,
        )
        fpath = output_dir / f"video_frame_{len(selected):02d}_yaw_{int(round(c.yaw))}.jpg"
        cv2.imwrite(str(fpath), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        frame.image_path = fpath
        selected.append(frame)

    yaws = [f.yaw for f in selected]
    messages = [LocalizedMessage(
        code="video_ok", severity="info",
        en=f"Selected {len(selected)} sharp frames from a {duration_sec:.1f} s video "
           f"(yaw {min(yaws):+.0f}° to {max(yaws):+.0f}°).",
        tr=f"{duration_sec:.1f} sn videodan {len(selected)} net kare seçildi "
           f"(dönüş {min(yaws):+.0f}° ile {max(yaws):+.0f}° arası).",
    )] if selected else []
    if selected and min(abs(y) for y in yaws) > 15.0:
        messages.append(LocalizedMessage(
            code="video_no_frontal", severity="warning",
            en="No frontal frame found. Start the video looking straight at the camera.",
            tr="Önden bir kare bulunamadı. Videoya kameraya düz bakarak başlayın.",
        ))
    if selected and max(yaws) < 30.0:
        messages.append(LocalizedMessage(
            code="video_missing_right", severity="warning",
            en="The head never turns far to the subject's right. Turn at least 45° each way.",
            tr="Baş kişinin sağına yeterince dönmüyor. Her iki yöne en az 45° dönün.",
        ))
    if selected and min(yaws) > -30.0:
        messages.append(LocalizedMessage(
            code="video_missing_left", severity="warning",
            en="The head never turns far to the subject's left. Turn at least 45° each way.",
            tr="Baş kişinin soluna yeterince dönmüyor. Her iki yöne en az 45° dönün.",
        ))
    blinks = sum("blink" in c.flags for c in candidates)
    if blinks > len(candidates) // 2:
        messages.append(LocalizedMessage(
            code="video_many_blinks", severity="warning",
            en="Eyes are closed in many frames. Keep the eyes open while turning.",
            tr="Birçok karede gözler kapalı. Dönerken gözleri açık tutun.",
        ))

    return selected, VideoValidationResult(
        filename=name,
        valid=bool(selected),
        duration_sec=duration_sec,
        fps=round(native_fps, 2),
        total_frames=total_frames,
        extracted_candidates=len(candidates),
        selected_frames=len(selected),
        covered_yaw_angles=[round(y, 1) for y in yaws],
        messages=messages,
    )
