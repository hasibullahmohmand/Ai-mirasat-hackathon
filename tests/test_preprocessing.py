"""Tests for image quality validation, pose checks, and video frame selection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from backend.model_manager.registry import ModelRegistry
from backend.preprocessing.face_detection import load_and_check_image
from backend.preprocessing.head_pose import validate_slot_pose
from backend.preprocessing.image_quality import compute_sharpness_laplacian
from backend.preprocessing.video_frames import extract_best_video_frames
from backend.schemas.reconstruction import PoseEstimate


def test_image_sharpness_and_loading(tmp_path: Path) -> None:
    sharp_img = np.zeros((480, 480, 3), dtype=np.uint8)
    cv2.rectangle(sharp_img, (120, 100), (360, 380), (220, 185, 165), -1)
    cv2.circle(sharp_img, (190, 210), 16, (30, 30, 30), -1)
    cv2.circle(sharp_img, (290, 210), 16, (30, 30, 30), -1)
    cv2.line(sharp_img, (240, 210), (240, 290), (140, 90, 75), 5)

    blurry_img = cv2.GaussianBlur(sharp_img, (25, 25), 9.0)

    sharp_score = compute_sharpness_laplacian(sharp_img)
    blur_score = compute_sharpness_laplacian(blurry_img)
    assert sharp_score > blur_score * 3.0

    p = tmp_path / "test.png"
    cv2.imwrite(str(p), cv2.cvtColor(sharp_img, cv2.COLOR_RGB2BGR))
    loaded = load_and_check_image(p)
    assert loaded.valid_format is True
    assert loaded.width == 480 and loaded.height == 480


def test_pose_validation_warnings() -> None:
    cfg = ModelRegistry().get_reconstruction_config()
    msgs_front_bad = validate_slot_pose("front", PoseEstimate(yaw=42.0, pitch=0.0, roll=0.0), cfg)
    assert any(m.code == "pose_front_yaw" for m in msgs_front_bad)

    msgs_diag_bad = validate_slot_pose("right_45", PoseEstimate(yaw=3.0, pitch=0.0, roll=0.0), cfg)
    assert any("too_frontal" in m.code for m in msgs_diag_bad)

    msgs_diag_ok = validate_slot_pose("right_45", PoseEstimate(yaw=44.0, pitch=2.0, roll=0.0), cfg)
    assert len(msgs_diag_ok) == 0


def test_video_frame_extraction_handles_empty_gracefully(tmp_path: Path) -> None:
    cfg = ModelRegistry().get_reconstruction_config()
    # Create short blank video -> gracefully returns 0 selected faces without crashing
    vid_path = tmp_path / "short.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(10):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    frames, res = extract_best_video_frames(vid_path, tmp_path / "frames", cfg, max_extra_frames=5)
    assert frames == []
    assert res.valid is False


def _fake_candidate(idx: int, yaw: float, sharp: float = 100.0, eye: float = 0.3, mouth: float = 0.02):
    from backend.preprocessing.video_frames import _Candidate

    return _Candidate(
        frame_index=idx, yaw=yaw, pitch=5.0, roll=0.0, sharpness=sharp, eye_ratio=eye, mouth_ratio=mouth,
        brightness=120.0, coverage=0.15, truncated=False, landmarks=None,  # type: ignore[arg-type]
    )


def test_video_selection_rejects_blinks_and_prefers_sharp_frames() -> None:
    from backend.preprocessing.video_frames import _score_candidates, _select

    cands = [
        _fake_candidate(0, 0.0, sharp=300.0, eye=0.05),  # sharpest frontal frame, but eyes closed
        _fake_candidate(1, 2.0, sharp=200.0),
        _fake_candidate(2, 44.0, sharp=40.0),  # motion-blurred
        _fake_candidate(3, 46.0, sharp=160.0),
        _fake_candidate(4, -45.0, sharp=150.0, mouth=0.3),  # talking
        _fake_candidate(5, -43.0, sharp=120.0),
    ]
    _score_candidates(cands)
    chosen = {c.frame_index for c in _select(cands, [-45, 0, 45], limit=3)}
    assert chosen == {1, 3, 5}


def test_video_selection_keeps_angular_spacing() -> None:
    from backend.preprocessing.video_frames import MIN_YAW_SPACING, _score_candidates, _select

    cands = [_fake_candidate(i, yaw) for i, yaw in enumerate(np.arange(-60, 61, 2.0))]
    _score_candidates(cands)
    chosen = sorted(c.yaw for c in _select(cands, [-60, -45, -30, 0, 30, 45, 60], limit=12))
    assert chosen[0] <= -55 and chosen[-1] >= 55
    assert any(abs(y) <= 2 for y in chosen)
    assert all(b - a >= MIN_YAW_SPACING * 0.5 for a, b in zip(chosen, chosen[1:]))
