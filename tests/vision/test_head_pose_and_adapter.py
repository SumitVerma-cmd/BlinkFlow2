"""Synthetic tests for head-pose estimation, neutral calibration, and VisionAdapter."""

from __future__ import annotations

from datetime import timedelta
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from blinkflow.config import BlinkFlowConfig, WebcamConfig
from blinkflow.models import EyeActivity, HeadPose, SensorStatus, utc_now
from blinkflow.vision.adapter import VisionAdapter
from blinkflow.vision.eye_analyzer import EyeAnalyzer
from blinkflow.vision.face_tracker import (
    FaceTracker,
    _euler_deg_to_rotation_matrix,
)
from blinkflow.vision.webcam import WebcamCapture
from tests.vision.conftest import (
    FakeLandmarkerResult,
    build_synthetic_face_landmarks,
)
from tests.vision.test_face_tracker import FakeLandmarker
from tests.vision.test_webcam import FakeVideoCapture


def _make_transform_matrix(
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
    *,
    scale: float = 1.0,
    translation: tuple[float, float, float] = (0.5, -1.2, -45.0),
) -> np.ndarray:
    """Build a MediaPipe-compatible 4x4 row-major facial transformation matrix."""
    rot = _euler_deg_to_rotation_matrix(pitch_deg, yaw_deg, roll_deg)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot * scale
    mat[:3, 3] = np.array(translation, dtype=np.float64)
    return mat


def _create_dummy_model(tmp_path: Path) -> Path:
    path = tmp_path / "face_landmarker.task"
    path.write_bytes(b"dummy-tflite-task-bytes")
    return path


@pytest.mark.parametrize(
    ("pitch", "yaw", "roll", "expected_dev"),
    [
        (0.0, 0.0, 0.0, 0.0),
        (20.0, 0.0, 0.0, 20.0),
        (0.0, -25.0, 0.0, 25.0),
        (0.0, 0.0, 12.0, 12.0),
    ],
)
def test_head_pose_from_synthetic_scaled_transformation_matrices(
    tmp_path: Path,
    pitch: float,
    yaw: float,
    roll: float,
    expected_dev: float,
) -> None:
    model_path = _create_dummy_model(tmp_path)
    landmarks = build_synthetic_face_landmarks()
    # Include scale != 1.0 and translation to verify scale normalization.
    matrix = _make_transform_matrix(pitch, yaw, roll, scale=2.5)
    fake = FakeLandmarker(
        results=[FakeLandmarkerResult([landmarks], [], [matrix])]
    )
    tracker = FaceTracker(model_path, landmarker_factory=lambda _opts: fake)
    assert tracker.initialize() == SensorStatus.ACTIVE

    out = tracker.process_frame(np.zeros((480, 640, 3), dtype=np.uint8), utc_now())
    pose = out.head_pose
    assert isinstance(pose, HeadPose)
    assert pose.status == SensorStatus.ACTIVE
    assert out.has_transformation_matrix is True
    assert pose.pitch_deg == pytest.approx(pitch, abs=1e-3)
    assert pose.yaw_deg == pytest.approx(yaw, abs=1e-3)
    assert pose.roll_deg == pytest.approx(roll, abs=1e-3)
    assert pose.posture_deviation_deg == pytest.approx(expected_dev, abs=1e-3)
    assert pose.confidence > 0.8
    tracker.close()


def test_neutral_position_calibration_and_relative_deviation(tmp_path: Path) -> None:
    model_path = _create_dummy_model(tmp_path)
    landmarks = build_synthetic_face_landmarks()

    # Simulate a desk webcam angled slightly below eye level: neutral pose is
    # (pitch=10, yaw=-5, roll=2) with small frame jitter during 3 calibration frames.
    calib_matrices = [
        _make_transform_matrix(9.5, -5.5, 2.0),
        _make_transform_matrix(10.0, -5.0, 2.0),
        _make_transform_matrix(10.5, -4.5, 2.0),
    ]
    # Frame 4: user sits at neutral (10, -5, 2) -> relative deviation ~ 0 deg.
    at_neutral = _make_transform_matrix(10.0, -5.0, 2.0)
    # Frame 5: user turns 20 deg yaw in their neutral head frame.
    r_neutral = _euler_deg_to_rotation_matrix(10.0, -5.0, 2.0)
    r_turned = r_neutral @ _euler_deg_to_rotation_matrix(0.0, 20.0, 0.0)
    turned_matrix = np.eye(4, dtype=np.float64)
    turned_matrix[:3, :3] = r_turned

    results = [
        FakeLandmarkerResult([landmarks], [], [m])
        for m in (*calib_matrices, at_neutral, turned_matrix)
    ]
    fake = FakeLandmarker(results=results)
    tracker = FaceTracker(
        model_path,
        neutral_calibration_frames=3,
        landmarker_factory=lambda _opts: fake,
    )
    assert tracker.initialize() == SensorStatus.ACTIVE
    assert tracker.is_neutral_calibrated is False
    assert tracker.neutral_calibration_progress == 0.0

    t0 = utc_now()
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)

    tracker.process_frame(rgb, t0)
    assert tracker.is_neutral_calibrated is False
    assert tracker.neutral_calibration_progress == pytest.approx(1.0 / 3.0)

    tracker.process_frame(rgb, t0 + timedelta(milliseconds=50))
    assert tracker.neutral_calibration_progress == pytest.approx(2.0 / 3.0)

    out_calib_done = tracker.process_frame(rgb, t0 + timedelta(milliseconds=100))
    assert tracker.is_neutral_calibrated is True
    assert tracker.neutral_calibration_progress == 1.0
    assert out_calib_done.head_pose.posture_deviation_deg == pytest.approx(0.0, abs=0.8)

    neutral_ref = tracker.get_neutral_pose()
    assert neutral_ref is not None
    assert neutral_ref.pitch_deg == pytest.approx(10.0, abs=0.5)
    assert neutral_ref.yaw_deg == pytest.approx(-5.0, abs=0.5)
    assert neutral_ref.roll_deg == pytest.approx(2.0, abs=0.5)

    out_neutral = tracker.process_frame(rgb, t0 + timedelta(milliseconds=150))
    assert out_neutral.head_pose.pitch_deg == pytest.approx(0.0, abs=0.3)
    assert out_neutral.head_pose.yaw_deg == pytest.approx(0.0, abs=0.3)
    assert out_neutral.head_pose.roll_deg == pytest.approx(0.0, abs=0.3)
    assert out_neutral.head_pose.posture_deviation_deg == pytest.approx(0.0, abs=0.3)

    out_turned = tracker.process_frame(rgb, t0 + timedelta(milliseconds=200))
    assert out_turned.head_pose.pitch_deg == pytest.approx(0.0, abs=0.4)
    assert out_turned.head_pose.yaw_deg == pytest.approx(20.0, abs=0.4)
    assert out_turned.head_pose.roll_deg == pytest.approx(0.0, abs=0.4)
    assert out_turned.head_pose.posture_deviation_deg == pytest.approx(20.0, abs=0.4)

    tracker.reset_neutral_calibration()
    assert tracker.is_neutral_calibrated is False
    assert tracker.get_neutral_pose() is None
    tracker.close()


def test_explicit_neutral_pose_and_invalid_matrix_fallback(tmp_path: Path) -> None:
    model_path = _create_dummy_model(tmp_path)
    landmarks = build_synthetic_face_landmarks()

    bad_matrix = np.eye(4, dtype=np.float64)
    bad_matrix[0, 0] = float("nan")
    singular_matrix = np.zeros((4, 4), dtype=np.float64)

    fake = FakeLandmarker(
        results=[
            FakeLandmarkerResult([landmarks], [], [bad_matrix]),
            FakeLandmarkerResult([landmarks], [], [singular_matrix]),
            FakeLandmarkerResult([], [], []),
        ]
    )
    tracker = FaceTracker(model_path, landmarker_factory=lambda _opts: fake)
    assert tracker.initialize() == SensorStatus.ACTIVE

    with pytest.raises(ValueError):
        tracker.start_neutral_calibration(0)
    with pytest.raises(ValueError):
        tracker.set_neutral_pose(200.0, 0.0, 0.0)

    tracker.set_neutral_pose(5.0, -3.0, 1.0)
    assert tracker.is_neutral_calibrated is True

    t0 = utc_now()
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    # Invalid matrices fall back cleanly to PnP without crashing.
    out_nan_mat = tracker.process_frame(rgb, t0)
    assert out_nan_mat.has_transformation_matrix is False
    assert out_nan_mat.head_pose.status == SensorStatus.ACTIVE
    assert out_nan_mat.head_pose.confidence > 0.0

    out_sing_mat = tracker.process_frame(rgb, t0 + timedelta(milliseconds=50))
    assert out_sing_mat.has_transformation_matrix is False
    assert out_sing_mat.head_pose.status == SensorStatus.ACTIVE

    # Missing face produces unavailable HeadPose with None angles and 0 confidence.
    out_missing = tracker.process_frame(rgb, t0 + timedelta(milliseconds=100))
    assert out_missing.head_pose.status == SensorStatus.FACE_NOT_DETECTED
    assert out_missing.head_pose.pitch_deg is None
    assert out_missing.head_pose.yaw_deg is None
    assert out_missing.head_pose.roll_deg is None
    assert out_missing.head_pose.posture_deviation_deg is None
    assert out_missing.head_pose.confidence == 0.0
    tracker.close()


def test_vision_adapter_lifecycle_poll_failures_and_privacy(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        VisionAdapter("not_a_config")  # type: ignore[arg-type]

    model_path = _create_dummy_model(tmp_path)
    cfg = BlinkFlowConfig(
        webcam=WebcamConfig(face_landmarker_model_path=model_path)
    )

    # Failure 1: Unavailable camera -> start returns UNAVAILABLE.
    closed_cap = FakeVideoCapture(opened=False)
    adapter_no_cam = VisionAdapter(
        cfg,
        webcam=WebcamCapture(cfg.webcam, capture_factory=lambda _idx: closed_cap),
        face_tracker=FaceTracker(model_path, landmarker_factory=lambda _opts: FakeLandmarker()),
    )
    assert adapter_no_cam.start() == SensorStatus.UNAVAILABLE
    assert adapter_no_cam.get_status() == SensorStatus.UNAVAILABLE

    # Failure 2: Missing .task file -> start returns UNAVAILABLE AND releases webcam!
    open_cap_for_missing_model = FakeVideoCapture(opened=True)
    missing_model_cfg = BlinkFlowConfig(
        webcam=WebcamConfig(face_landmarker_model_path=tmp_path / "missing.task")
    )
    adapter_no_model = VisionAdapter(
        missing_model_cfg,
        webcam=WebcamCapture(
            missing_model_cfg.webcam,
            capture_factory=lambda _idx: open_cap_for_missing_model,
        ),
    )
    assert adapter_no_model.start() == SensorStatus.UNAVAILABLE
    assert open_cap_for_missing_model.released is True

    # Happy path + dropped frame + runtime error recovery + idempotent stop.
    bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    landmarks = build_synthetic_face_landmarks()
    pose_matrix = _make_transform_matrix(5.0, -10.0, 1.0)
    fake_cap = FakeVideoCapture(opened=True, frames=[(True, bgr), (False, None)])
    fake_landmarker = FakeLandmarker(
        results=[FakeLandmarkerResult([landmarks], [], [pose_matrix])]
    )

    adapter = VisionAdapter(
        cfg,
        webcam=WebcamCapture(cfg.webcam, capture_factory=lambda _idx: fake_cap),
        face_tracker=FaceTracker(
            model_path,
            landmarker_factory=lambda _opts: fake_landmarker,
        ),
        eye_analyzer=EyeAnalyzer(cfg.vision, cfg.windows),
    )

    assert adapter.start() == SensorStatus.ACTIVE
    assert adapter.get_status() == SensorStatus.ACTIVE

    eye1, pose1, status1 = adapter.poll()
    assert status1 == SensorStatus.ACTIVE
    assert isinstance(eye1, EyeActivity)
    assert isinstance(pose1, HeadPose)
    assert pose1.pitch_deg == pytest.approx(5.0, abs=1e-3)
    assert pose1.yaw_deg == pytest.approx(-10.0, abs=1e-3)
    assert pose1.roll_deg == pytest.approx(1.0, abs=1e-3)

    # Dropped frame handled gracefully without raising.
    eye2, pose2, status2 = adapter.poll()
    assert status2 == SensorStatus.ACTIVE
    assert eye2.ear_mean is None
    assert pose2.pitch_deg is None

    # Unexpected exception in webcam read_frame -> poll returns ERROR safely.
    def boom() -> Any:
        raise RuntimeError("Unexpected driver fault")

    adapter._webcam.read_frame = boom  # type: ignore[method-assign]
    eye_err, pose_err, status_err = adapter.poll()
    assert status_err == SensorStatus.ERROR
    assert eye_err.status == SensorStatus.ERROR
    assert pose_err.status == SensorStatus.ERROR

    adapter.stop()
    adapter.stop()
    assert adapter.get_status() == SensorStatus.DISABLED
    assert fake_cap.released is True
    assert fake_landmarker.closed is True

    # No image/video files written on disk.
    media_exts = {".png", ".jpg", ".jpeg", ".bmp", ".avi", ".mp4", ".npy"}
    written_media = [p for p in tmp_path.rglob("*") if p.suffix.lower() in media_exts]
    assert written_media == []
