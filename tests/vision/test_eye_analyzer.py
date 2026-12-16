"""Hardware-independent synthetic tests for ``blinkflow.vision.eye_analyzer``."""

from __future__ import annotations

from datetime import datetime, timedelta
import math
from pathlib import Path
from typing import Any

from mediapipe.tasks.python.vision import face_landmarker as mp_face_landmarker
import numpy as np
import pytest

from blinkflow.config import AnalysisWindowConfig, VisionProcessingConfig
from blinkflow.models import EyeActivity, SensorStatus, utc_now
from blinkflow.vision.eye_analyzer import EyeAnalyzer
from blinkflow.vision.face_tracker import EyeBlendshapes, FaceTracker
from tests.vision.conftest import (
    FakeCategory,
    FakeLandmarkerResult,
    build_synthetic_face_landmarks,
)


def _make_eye_landmarks(ear: float, *, center_x: float = 0.5) -> tuple[tuple[float, float], ...]:
    """Generate a 6-point normalized eye contour whose exact EAR equals ``ear``."""
    width = 0.10
    half_w = width * 0.5
    half_h = (ear * width) * 0.5
    quarter_w = width * 0.25
    cy = 0.42
    return (
        (center_x - half_w, cy),
        (center_x - quarter_w, cy - half_h),
        (center_x + quarter_w, cy - half_h),
        (center_x + half_w, cy),
        (center_x + quarter_w, cy + half_h),
        (center_x - quarter_w, cy + half_h),
    )


def _feed_ear_sequence(
    analyzer: EyeAnalyzer,
    ear_values: list[float | None],
    *,
    start_ts: datetime,
    step_ms: int = 80,
) -> list[EyeActivity]:
    """Feed a synthetic EAR timeline at fixed millisecond steps."""
    outputs: list[EyeActivity] = []
    for idx, ear in enumerate(ear_values):
        ts = start_ts + timedelta(milliseconds=idx * step_ms)
        if ear is None:
            out = analyzer.analyze(None, None, ts, SensorStatus.FACE_NOT_DETECTED)
        else:
            left = _make_eye_landmarks(ear, center_x=0.60)
            right = _make_eye_landmarks(ear, center_x=0.40)
            out = analyzer.analyze(left, right, ts, SensorStatus.ACTIVE)
        outputs.append(out)
    return outputs


def test_eye_analyzer_validation_and_reset() -> None:
    vcfg = VisionProcessingConfig()
    wcfg = AnalysisWindowConfig()

    with pytest.raises(TypeError):
        EyeAnalyzer("bad", wcfg)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        EyeAnalyzer(vcfg, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EyeAnalyzer(vcfg, wcfg, min_closed_frames=1)

    analyzer = EyeAnalyzer(vcfg, wcfg)
    naive = datetime(2026, 12, 16, 12, 0, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        analyzer.analyze(None, None, naive, SensorStatus.ACTIVE)

    t0 = utc_now()
    analyzer.analyze(_make_eye_landmarks(0.30), _make_eye_landmarks(0.30), t0, SensorStatus.ACTIVE)
    analyzer.reset()
    out = analyzer.analyze(None, None, t0 + timedelta(seconds=1), SensorStatus.FACE_NOT_DETECTED)
    assert out.blink_count is None
    assert out.blink_rate_per_min is None
    assert out.perclos is None


def test_no_blinks_steady_open_eyes() -> None:
    analyzer = EyeAnalyzer(VisionProcessingConfig(), AnalysisWindowConfig())
    t0 = utc_now()
    # 5 seconds at 80 ms/frame (~12.5 FPS) with steady open EAR = 0.30.
    outputs = _feed_ear_sequence(analyzer, [0.30] * 65, start_ts=t0, step_ms=80)

    assert all(out.status == SensorStatus.ACTIVE for out in outputs)
    assert all(out.blink_detected is False for out in outputs)
    last = outputs[-1]
    assert last.ear_left == pytest.approx(0.30, abs=1e-3)
    assert last.ear_right == pytest.approx(0.30, abs=1e-3)
    assert last.ear_mean == pytest.approx(0.30, abs=1e-3)
    assert last.blink_count == 0
    assert last.blink_rate_per_min == 0.0
    assert last.mean_blink_duration_ms is None
    assert last.perclos == 0.0
    assert last.confidence == pytest.approx(1.0)


def test_one_blink_detected_with_accurate_duration_and_rate() -> None:
    analyzer = EyeAnalyzer(VisionProcessingConfig(), AnalysisWindowConfig())
    t0 = utc_now()

    # 25 open frames (2.0s), then 3 closed frames (240ms), then 25 open frames.
    seq = [0.30] * 25 + [0.10, 0.09, 0.11] + [0.30] * 25
    outputs = _feed_ear_sequence(analyzer, seq, start_ts=t0, step_ms=80)

    blink_frames = [idx for idx, out in enumerate(outputs) if out.blink_detected is True]
    assert len(blink_frames) == 1

    last = outputs[-1]
    assert last.blink_count == 1
    assert last.mean_blink_duration_ms is not None
    assert 60.0 <= last.mean_blink_duration_ms <= 500.0
    assert last.blink_rate_per_min is not None and last.blink_rate_per_min > 0.0
    assert last.perclos is not None and 0.0 < last.perclos < 0.2


def test_multiple_blinks_and_rolling_window_eviction() -> None:
    vcfg = VisionProcessingConfig(processing_fps=12.0)
    wcfg = AnalysisWindowConfig(blink_rate_window_sec=10.0, perclos_window_sec=10.0)
    analyzer = EyeAnalyzer(vcfg, wcfg)
    t0 = utc_now()

    # Build 3 distinct blinks inside a 6-second sequence (at ~1.2s, ~3.2s, ~5.2s).
    seq: list[float] = []
    for _ in range(3):
        seq.extend([0.30] * 15)
        seq.extend([0.10, 0.09, 0.10])
        seq.extend([0.30] * 7)
    # 75 frames * 80 ms = 6.0 seconds (< 10s rolling window).
    outputs = _feed_ear_sequence(analyzer, seq, start_ts=t0, step_ms=80)

    assert sum(1 for out in outputs if out.blink_detected is True) == 3
    assert outputs[-1].blink_count == 3
    # 3 blinks over ~5.92s -> ~30.4 blinks/min.
    assert outputs[-1].blink_rate_per_min == pytest.approx(3.0 * 60.0 / (74 * 0.08), rel=0.05)

    # Advance 11 seconds with open eyes -> all 3 earlier blinks age out of the 10s window.
    later_start = t0 + timedelta(seconds=6, milliseconds=80)
    later = _feed_ear_sequence(analyzer, [0.30] * 140, start_ts=later_start, step_ms=80)
    assert later[-1].blink_count == 0
    assert later[-1].blink_rate_per_min == 0.0
    assert later[-1].mean_blink_duration_ms is None


def test_noisy_measurements_single_frame_spike_and_boundary_jitter_ignored() -> None:
    analyzer = EyeAnalyzer(VisionProcessingConfig(), AnalysisWindowConfig())
    t0 = utc_now()

    # Single isolated frame drop to 0.05 must NOT count as a blink.
    isolated_spike = [0.30] * 15 + [0.05] + [0.30] * 15
    spike_outputs = _feed_ear_sequence(analyzer, isolated_spike, start_ts=t0, step_ms=80)
    assert all(out.blink_detected is False for out in spike_outputs)
    assert spike_outputs[-1].blink_count == 0

    # Oscillating threshold jitter around 0.21 should not trigger multiple false blinks.
    analyzer.reset()
    jitter = [0.30] * 10 + [0.205, 0.218, 0.206, 0.219, 0.207, 0.220] + [0.30] * 15
    jitter_outputs = _feed_ear_sequence(analyzer, jitter, start_ts=t0, step_ms=80)
    assert sum(1 for out in jitter_outputs if out.blink_detected is True) <= 1

    # Prolonged closure (> max_blink_duration_ms=500ms) is not counted as a brief blink.
    analyzer.reset()
    prolonged = [0.30] * 10 + [0.10] * 10 + [0.30] * 10  # 10*80ms = 800ms closed
    prolonged_outputs = _feed_ear_sequence(analyzer, prolonged, start_ts=t0, step_ms=80)
    assert all(out.blink_detected is False for out in prolonged_outputs)
    assert prolonged_outputs[-1].blink_count == 0
    assert prolonged_outputs[-1].perclos is not None and prolonged_outputs[-1].perclos > 0.2


def test_missing_measurements_and_interrupted_closure_handled_safely() -> None:
    analyzer = EyeAnalyzer(VisionProcessingConfig(), AnalysisWindowConfig())
    t0 = utc_now()

    # Initial missing frames produce None metrics and zero confidence.
    out_missing = analyzer.analyze(None, None, t0, SensorStatus.FACE_NOT_DETECTED)
    assert out_missing.status == SensorStatus.FACE_NOT_DETECTED
    assert out_missing.ear_mean is None
    assert out_missing.blink_detected is None
    assert out_missing.blink_count is None
    assert out_missing.confidence == 0.0

    # Start a closure, then drop frames for > max_blink_duration_ms (1.2s), then reopen.
    seq: list[float | None] = [0.30] * 15 + [0.10, 0.10] + [None] * 15 + [0.30] * 10
    outputs = _feed_ear_sequence(analyzer, seq, start_ts=t0 + timedelta(seconds=1), step_ms=80)

    # Interrupted gap must NOT fabricate a blink on recovery.
    assert sum(1 for out in outputs if out.blink_detected is True) == 0
    assert outputs[-1].status == SensorStatus.ACTIVE
    assert outputs[-1].confidence > 0.5

    # Camera unavailable clears active state and reports unavailable status.
    out_unavail = analyzer.analyze(
        None,
        None,
        t0 + timedelta(seconds=10),
        SensorStatus.UNAVAILABLE,
    )
    assert out_unavail.status == SensorStatus.UNAVAILABLE
    assert out_unavail.ear_mean is None
    assert out_unavail.confidence == 0.0


def test_unreliable_nan_and_partial_occluded_eye_measurements() -> None:
    analyzer = EyeAnalyzer(VisionProcessingConfig(), AnalysisWindowConfig())
    t0 = utc_now()

    # NaN coordinate in left eye, valid right eye -> partial occlusion, no NaNs emitted.
    nan_left = (
        (0.56, 0.42),
        (0.59, float("nan")),
        (0.62, 0.40),
        (0.65, 0.42),
        (0.62, 0.44),
        (0.59, 0.44),
    )
    valid_right = _make_eye_landmarks(0.28, center_x=0.40)
    out_partial = analyzer.analyze(nan_left, valid_right, t0, SensorStatus.ACTIVE)

    assert out_partial.status == SensorStatus.OCCLUDED
    assert out_partial.ear_left is None
    assert out_partial.ear_right == pytest.approx(0.28, abs=1e-3)
    assert out_partial.ear_mean == pytest.approx(0.28, abs=1e-3)
    assert 0.0 < out_partial.confidence <= 0.65

    # Degenerate zero-width landmarks on both eyes -> None EAR and zero confidence.
    degenerate = ((0.5, 0.5),) * 6
    out_degen = analyzer.analyze(
        degenerate,
        degenerate,
        t0 + timedelta(milliseconds=80),
        SensorStatus.ACTIVE,
    )
    assert out_degen.status == SensorStatus.OCCLUDED
    assert out_degen.ear_left is None
    assert out_degen.ear_right is None
    assert out_degen.ear_mean is None
    assert out_degen.confidence == 0.0


def test_integration_with_face_tracker_and_mediapipe_blendshapes(tmp_path: Path) -> None:
    model_path = tmp_path / "face_landmarker.task"
    model_path.write_bytes(b"dummy-tflite-task-bytes")

    open_landmarks = build_synthetic_face_landmarks()
    # Closed eye landmarks (upper and lower lids nearly touching).
    closed_landmarks = build_synthetic_face_landmarks()
    for idx in (385, 387, 373, 380, 160, 158, 153, 144):
        closed_landmarks[idx].y = 0.421

    open_blends = [
        FakeCategory(
            index=int(mp_face_landmarker.Blendshapes.EYE_BLINK_LEFT),
            score=0.04,
            category_name="eyeBlinkLeft",
        ),
        FakeCategory(
            index=int(mp_face_landmarker.Blendshapes.EYE_BLINK_RIGHT),
            score=0.05,
            category_name="eyeBlinkRight",
        ),
    ]
    closed_blends = [
        FakeCategory(
            index=int(mp_face_landmarker.Blendshapes.EYE_BLINK_LEFT),
            score=0.88,
            category_name="eyeBlinkLeft",
        ),
        FakeCategory(
            index=int(mp_face_landmarker.Blendshapes.EYE_BLINK_RIGHT),
            score=0.86,
            category_name="eyeBlinkRight",
        ),
    ]

    results = (
        [FakeLandmarkerResult([open_landmarks], [open_blends], [np.eye(4)])] * 15
        + [FakeLandmarkerResult([closed_landmarks], [closed_blends], [np.eye(4)])] * 3
        + [FakeLandmarkerResult([open_landmarks], [open_blends], [np.eye(4)])] * 15
    )

    class _SeqFakeLandmarker:
        def __init__(self, items: list[Any]) -> None:
            self._items = list(items)

        def detect_for_video(self, _img: Any, _ts_ms: int) -> Any:
            return self._items.pop(0)

        def close(self) -> None:
            return None

    tracker = FaceTracker(
        model_path,
        landmarker_factory=lambda _opts: _SeqFakeLandmarker(results),
    )
    assert tracker.initialize() == SensorStatus.ACTIVE
    analyzer = EyeAnalyzer(VisionProcessingConfig(), AnalysisWindowConfig())

    t0 = utc_now()
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    activities: list[EyeActivity] = []
    for idx in range(len(results)):
        ts = t0 + timedelta(milliseconds=idx * 80)
        tracking = tracker.process_frame(rgb, ts)
        activities.append(analyzer.analyze_tracking(tracking))

    tracker.close()

    assert sum(1 for act in activities if act.blink_detected is True) == 1
    assert activities[-1].blink_count == 1
    assert activities[-1].status == SensorStatus.ACTIVE
    assert activities[-1].confidence > 0.7
    assert math.isfinite(activities[-1].ear_mean or 0.0)
