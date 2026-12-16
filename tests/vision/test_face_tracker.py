"""Hardware-independent unit tests for ``blinkflow.vision.face_tracker``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
from typing import Any

from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import face_landmarker as mp_face_landmarker
import numpy as np
import pytest

from blinkflow.models import SensorStatus, utc_now
from blinkflow.vision.face_tracker import (
    EyeBlendshapes,
    FaceTracker,
    FaceTrackingOutput,
)
from tests.vision.conftest import (
    FakeCategory,
    FakeLandmarkerResult,
    build_synthetic_face_landmarks,
)


class FakeLandmarker:
    """Mock MediaPipe FaceLandmarker supporting VIDEO and IMAGE modes."""

    def __init__(self, results: list[Any] | None = None) -> None:
        self._results = list(results) if results is not None else []
        self.video_timestamps_ms: list[int] = []
        self.closed = False
        self.raise_on_detect: Exception | None = None

    def detect_for_video(self, _mp_image: Any, timestamp_ms: int) -> Any:
        self.video_timestamps_ms.append(timestamp_ms)
        if self.raise_on_detect is not None:
            raise self.raise_on_detect
        if self._results:
            return self._results.pop(0)
        return FakeLandmarkerResult([], [], [])

    def detect(self, _mp_image: Any) -> Any:
        if self.raise_on_detect is not None:
            raise self.raise_on_detect
        if self._results:
            return self._results.pop(0)
        return FakeLandmarkerResult([], [], [])

    def close(self) -> None:
        self.closed = True


def _create_dummy_model_file(tmp_path: Path, *, empty: bool = False) -> Path:
    model_path = tmp_path / "face_landmarker.task"
    model_path.write_bytes(b"" if empty else b"dummy-tflite-task-bytes")
    return model_path


def _rgb_frame(height: int = 480, width: int = 640) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_face_tracker_constructor_and_timestamp_validation(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        FaceTracker("assets/face_landmarker.task")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FaceTracker(tmp_path / "m.task", min_face_detection_confidence=1.5)
    with pytest.raises(ValueError):
        FaceTracker(tmp_path / "m.task", min_tracking_confidence=float("nan"))

    tracker = FaceTracker(tmp_path / "m.task")
    naive = datetime(2026, 12, 16, 12, 0, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        tracker.process_frame(_rgb_frame(), naive)


def test_missing_or_empty_model_asset_returns_unavailable(tmp_path: Path) -> None:
    missing = FaceTracker(tmp_path / "missing.task")
    assert missing.initialize() == SensorStatus.UNAVAILABLE
    assert missing.get_status() == SensorStatus.UNAVAILABLE

    empty_file = _create_dummy_model_file(tmp_path, empty=True)
    empty_tracker = FaceTracker(empty_file)
    assert empty_tracker.initialize() == SensorStatus.UNAVAILABLE


def test_transformation_matrix_fallback_and_init_error(tmp_path: Path) -> None:
    model_path = _create_dummy_model_file(tmp_path)
    seen_flags: list[bool] = []
    fake_landmarker = FakeLandmarker()

    def fallback_factory(options: Any) -> FakeLandmarker:
        seen_flags.append(bool(options.output_facial_transformation_matrixes))
        if options.output_facial_transformation_matrixes:
            raise RuntimeError("Transformation matrix not supported by model")
        return fake_landmarker

    tracker = FaceTracker(model_path, landmarker_factory=fallback_factory)
    assert tracker.initialize() == SensorStatus.ACTIVE
    assert seen_flags == [True, False]
    tracker.close()
    assert fake_landmarker.closed is True

    def failing_factory(_options: Any) -> Any:
        raise RuntimeError("Corrupt model archive")

    bad_tracker = FaceTracker(model_path, landmarker_factory=failing_factory)
    assert bad_tracker.initialize() == SensorStatus.ERROR


def test_face_unavailable_returns_face_not_detected(tmp_path: Path) -> None:
    model_path = _create_dummy_model_file(tmp_path)
    fake = FakeLandmarker(results=[FakeLandmarkerResult([], [], [])])
    tracker = FaceTracker(model_path, landmarker_factory=lambda _opts: fake)
    assert tracker.initialize() == SensorStatus.ACTIVE

    ts = utc_now()
    out = tracker.process_frame(_rgb_frame(), ts)
    assert isinstance(out, FaceTrackingOutput)
    assert out.timestamp == ts
    assert out.status == SensorStatus.FACE_NOT_DETECTED
    assert out.left_eye_landmarks is None
    assert out.right_eye_landmarks is None
    assert out.eye_blendshapes is None
    assert out.head_pose.status == SensorStatus.FACE_NOT_DETECTED
    assert out.head_pose.pitch_deg is None
    assert out.head_pose.yaw_deg is None
    assert out.head_pose.roll_deg is None
    assert out.confidence == 0.0
    assert tracker.get_latest_features() == out
    tracker.close()


def test_missing_or_nan_or_low_visibility_landmarks_handled_safely(
    tmp_path: Path,
) -> None:
    model_path = _create_dummy_model_file(tmp_path)

    # Case 1: Incomplete landmark vector (< required indices).
    incomplete_landmarks = build_synthetic_face_landmarks(count=100)
    # Case 2: NaN coordinate in left eye landmark 385.
    nan_landmarks = build_synthetic_face_landmarks()
    nan_landmarks[385].y = float("nan")
    # Case 3: Low visibility on right eye landmark 158 (< min_landmark_visibility=0.3).
    occluded_landmarks = build_synthetic_face_landmarks()
    for idx in (33, 160, 158, 133, 153, 144):
        occluded_landmarks[idx].visibility = 0.1

    fake = FakeLandmarker(
        results=[
            FakeLandmarkerResult([incomplete_landmarks], [], []),
            FakeLandmarkerResult([nan_landmarks], [], []),
            FakeLandmarkerResult([occluded_landmarks], [], []),
        ]
    )
    tracker = FaceTracker(model_path, landmarker_factory=lambda _opts: fake)
    assert tracker.initialize() == SensorStatus.ACTIVE

    t0 = utc_now()
    out_incomplete = tracker.process_frame(_rgb_frame(), t0)
    assert out_incomplete.status == SensorStatus.OCCLUDED
    assert out_incomplete.left_eye_landmarks is None
    assert out_incomplete.right_eye_landmarks is None
    assert out_incomplete.confidence == 0.0

    out_nan = tracker.process_frame(_rgb_frame(), t0 + timedelta(milliseconds=50))
    assert out_nan.status == SensorStatus.OCCLUDED
    assert out_nan.left_eye_landmarks is None
    assert out_nan.right_eye_landmarks is not None

    out_low_vis = tracker.process_frame(_rgb_frame(), t0 + timedelta(milliseconds=100))
    assert out_low_vis.status == SensorStatus.OCCLUDED
    assert out_low_vis.right_eye_landmarks is None
    assert out_low_vis.left_eye_landmarks is not None

    tracker.close()


def test_extracts_landmarks_eye_blendshapes_and_head_pose_from_matrix(
    tmp_path: Path,
) -> None:
    model_path = _create_dummy_model_file(tmp_path)
    landmarks = build_synthetic_face_landmarks()

    # Construct a known 15 deg yaw around Y axis in 4x4 transformation matrix.
    yaw_rad = math.radians(15.0)
    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 0] = math.cos(yaw_rad)
    matrix[0, 2] = math.sin(yaw_rad)
    matrix[2, 0] = -math.sin(yaw_rad)
    matrix[2, 2] = math.cos(yaw_rad)

    blendshapes = [
        FakeCategory(
            index=int(mp_face_landmarker.Blendshapes.EYE_BLINK_LEFT),
            score=0.82,
            category_name="eyeBlinkLeft",
        ),
        FakeCategory(
            index=int(mp_face_landmarker.Blendshapes.EYE_BLINK_RIGHT),
            score=0.79,
            category_name="eyeBlinkRight",
        ),
        # Test index-based fallback when category_name is omitted.
        FakeCategory(
            index=int(mp_face_landmarker.Blendshapes.EYE_SQUINT_LEFT),
            score=0.31,
            category_name=None,
        ),
        FakeCategory(
            index=int(mp_face_landmarker.Blendshapes.EYE_WIDE_RIGHT),
            score=0.05,
            category_name="eyeWideRight",
        ),
    ]

    fake = FakeLandmarker(
        results=[FakeLandmarkerResult([landmarks], [blendshapes], [matrix])]
    )
    tracker = FaceTracker(model_path, landmarker_factory=lambda _opts: fake)
    assert tracker.initialize() == SensorStatus.ACTIVE

    ts = utc_now()
    out = tracker.process_frame(_rgb_frame(), ts)
    assert out.status == SensorStatus.ACTIVE
    assert out.left_eye_landmarks is not None and len(out.left_eye_landmarks) == 6
    assert out.right_eye_landmarks is not None and len(out.right_eye_landmarks) == 6
    assert out.has_transformation_matrix is True

    assert isinstance(out.eye_blendshapes, EyeBlendshapes)
    assert out.eye_blendshapes.eye_blink_left == pytest.approx(0.82)
    assert out.eye_blendshapes.eye_blink_right == pytest.approx(0.79)
    assert out.eye_blendshapes.eye_squint_left == pytest.approx(0.31)
    assert out.eye_blendshapes.eye_wide_right == pytest.approx(0.05)
    assert out.eye_blendshapes.eye_look_up_left is None

    assert out.head_pose.status == SensorStatus.ACTIVE
    assert out.head_pose.pitch_deg == pytest.approx(0.0, abs=1e-4)
    assert out.head_pose.yaw_deg == pytest.approx(15.0, abs=1e-4)
    assert out.head_pose.roll_deg == pytest.approx(0.0, abs=1e-4)
    assert out.head_pose.posture_deviation_deg == pytest.approx(15.0, abs=1e-4)
    assert out.confidence > 0.8
    assert tracker.get_latest_features() == out

    tracker.close()
    assert tracker.get_status() == SensorStatus.DISABLED


def test_pnp_pose_fallback_and_monotonic_video_timestamps(tmp_path: Path) -> None:
    model_path = _create_dummy_model_file(tmp_path)
    landmarks = build_synthetic_face_landmarks()
    fake = FakeLandmarker(
        results=[
            FakeLandmarkerResult([landmarks], [], []),
            FakeLandmarkerResult([landmarks], [], []),
            FakeLandmarkerResult([landmarks], [], []),
        ]
    )
    tracker = FaceTracker(
        model_path,
        running_mode=mp_vision.RunningMode.VIDEO,
        landmarker_factory=lambda _opts: fake,
    )
    assert tracker.initialize() == SensorStatus.ACTIVE

    t0 = utc_now()
    # Second timestamp equal, third timestamp slightly earlier -> must still increase.
    out1 = tracker.process_frame(_rgb_frame(), t0)
    tracker.process_frame(_rgb_frame(), t0)
    tracker.process_frame(_rgb_frame(), t0 - timedelta(milliseconds=5))

    assert len(fake.video_timestamps_ms) == 3
    assert fake.video_timestamps_ms[0] < fake.video_timestamps_ms[1] < fake.video_timestamps_ms[2]

    # When transformation matrix is empty, solvePnP fallback still yields finite HeadPose.
    assert out1.has_transformation_matrix is False
    assert out1.head_pose.status == SensorStatus.ACTIVE
    assert out1.head_pose.pitch_deg is not None
    assert out1.head_pose.yaw_deg is not None
    assert out1.head_pose.roll_deg is not None

    tracker.close()
    tracker.close()
    assert fake.closed is True


def test_face_tracker_writes_no_files_on_disk(tmp_path: Path) -> None:
    model_path = _create_dummy_model_file(tmp_path)
    landmarks = build_synthetic_face_landmarks()
    fake = FakeLandmarker(results=[FakeLandmarkerResult([landmarks], [], [])])
    tracker = FaceTracker(model_path, landmarker_factory=lambda _opts: fake)
    assert tracker.initialize() == SensorStatus.ACTIVE

    before_files = set(tmp_path.rglob("*"))
    tracker.process_frame(_rgb_frame(), utc_now())
    tracker.close()
    after_files = set(tmp_path.rglob("*"))

    assert before_files == after_files
