"""Validation and contract tests for ``blinkflow.models``."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from blinkflow.models import (
    BehaviouralAnalysis,
    BehaviouralState,
    BreakAction,
    BreakRecommendation,
    BreakUrgency,
    CalibrationStatus,
    EyeActivity,
    HeadPose,
    PersonalBaseline,
    SensorSnapshot,
    SensorStatus,
    SessionStatus,
    SessionSummary,
    TypingActivity,
    utc_now,
)


def test_utc_now_is_timezone_aware_utc() -> None:
    now = utc_now()
    assert now.tzinfo == timezone.utc
    assert now.utcoffset() == timedelta(0)


def test_unavailable_measurements_default_to_none_not_zero() -> None:
    ts = utc_now()

    eye = EyeActivity(timestamp=ts)
    assert eye.status == SensorStatus.UNAVAILABLE
    assert eye.ear_left is None
    assert eye.ear_right is None
    assert eye.ear_mean is None
    assert eye.blink_detected is None
    assert eye.blink_count is None
    assert eye.blink_rate_per_min is None
    assert eye.mean_blink_duration_ms is None
    assert eye.perclos is None
    assert eye.confidence == 0.0

    pose = HeadPose(timestamp=ts)
    assert pose.status == SensorStatus.UNAVAILABLE
    assert pose.pitch_deg is None
    assert pose.yaw_deg is None
    assert pose.roll_deg is None
    assert pose.posture_deviation_deg is None
    assert pose.confidence == 0.0

    typing = TypingActivity(timestamp=ts)
    assert typing.consent_granted is False
    assert typing.status == SensorStatus.NO_CONSENT
    assert typing.window_duration_sec is None
    assert typing.key_events_count is None
    assert typing.active_typing_sec is None
    assert typing.mean_iki_ms is None
    assert typing.iki_std_ms is None
    assert typing.typing_rate_keys_per_min is None
    assert typing.pause_duration_sec is None
    assert typing.confidence == 0.0

    snapshot = SensorSnapshot(timestamp=ts)
    assert snapshot.eye_activity is None
    assert snapshot.head_pose is None
    assert snapshot.typing_activity is None
    assert snapshot.confidence == 0.0

    baseline = PersonalBaseline(baseline_id="default", updated_at=ts)
    assert baseline.status == CalibrationStatus.UNINITIALIZED
    assert baseline.baseline_blink_rate_per_min is None
    assert baseline.baseline_ear is None
    assert baseline.baseline_iki_ms is None
    assert baseline.confidence == 0.0

    analysis = BehaviouralAnalysis(timestamp=ts)
    assert analysis.state == BehaviouralState.INSUFFICIENT_DATA
    assert analysis.focus_load_score is None
    assert analysis.blink_rate_ratio is None
    assert analysis.posture_drift_deg is None
    assert analysis.typing_cadence_ratio is None
    assert analysis.confidence == 0.0


def test_valid_populated_models_and_immutability() -> None:
    ts = utc_now()
    eye = EyeActivity(
        timestamp=ts,
        status=SensorStatus.ACTIVE,
        ear_left=0.28,
        ear_right=0.29,
        ear_mean=0.285,
        blink_detected=False,
        blink_count=12,
        blink_rate_per_min=15.0,
        mean_blink_duration_ms=140.0,
        perclos=0.05,
        confidence=0.92,
    )
    pose = HeadPose(
        timestamp=ts,
        status=SensorStatus.ACTIVE,
        pitch_deg=-4.5,
        yaw_deg=2.0,
        roll_deg=1.0,
        posture_deviation_deg=5.0,
        confidence=0.88,
    )
    typing = TypingActivity(
        timestamp=ts,
        consent_granted=True,
        status=SensorStatus.ACTIVE,
        window_duration_sec=60.0,
        key_events_count=120,
        active_typing_sec=42.5,
        mean_iki_ms=210.0,
        iki_std_ms=45.0,
        typing_rate_keys_per_min=120.0,
        pause_duration_sec=3.0,
        confidence=0.95,
    )
    snapshot = SensorSnapshot(
        timestamp=ts,
        eye_activity=eye,
        head_pose=pose,
        typing_activity=typing,
        camera_status=SensorStatus.ACTIVE,
        typing_status=SensorStatus.ACTIVE,
        confidence=0.9,
    )
    baseline = PersonalBaseline(
        baseline_id="user-1",
        updated_at=ts,
        status=CalibrationStatus.CALIBRATED,
        sample_count=300,
        baseline_blink_rate_per_min=16.5,
        baseline_ear=0.29,
        baseline_head_pitch_deg=-3.0,
        baseline_head_yaw_deg=0.5,
        baseline_head_roll_deg=0.0,
        baseline_iki_ms=200.0,
        confidence=0.91,
    )
    analysis = BehaviouralAnalysis(
        timestamp=ts,
        state=BehaviouralState.TYPICAL,
        focus_load_score=0.35,
        blink_rate_ratio=0.91,
        posture_drift_deg=2.5,
        typing_cadence_ratio=1.05,
        continuous_screen_sec=900.0,
        contributing_signals=("eye_activity", "head_pose", "typing_activity"),
        confidence=0.89,
    )
    rec = BreakRecommendation(
        timestamp=ts,
        urgency=BreakUrgency.ADVISORY,
        should_notify=True,
        recommended_break_sec=20,
        reason_code="prolonged_focus",
        message="Consider looking 20 feet away for 20 seconds.",
        cooldown_remaining_sec=0.0,
        action_state=BreakAction.PENDING,
        confidence=0.85,
    )
    summary = SessionSummary(
        session_id="sess-001",
        started_at=ts,
        ended_at=ts + timedelta(minutes=30),
        status=SessionStatus.COMPLETED,
        camera_enabled=True,
        typing_consent_enabled=True,
        total_duration_sec=1800.0,
        active_monitoring_sec=1750.0,
        mean_blink_rate_per_min=15.2,
        mean_ear=0.28,
        mean_posture_deviation_deg=4.2,
        mean_iki_ms=205.0,
        breaks_suggested=1,
        breaks_accepted=1,
        breaks_snoozed=0,
        breaks_dismissed=0,
        confidence=0.9,
    )

    assert snapshot.eye_activity == eye
    assert baseline.sample_count == 300
    assert analysis.contributing_signals[0] == "eye_activity"
    assert rec.urgency == BreakUrgency.ADVISORY
    assert summary.status == SessionStatus.COMPLETED

    with pytest.raises(FrozenInstanceError):
        eye.blink_count = 99  # type: ignore[misc]


def test_naive_timestamp_rejected_and_non_utc_normalized() -> None:
    naive = datetime(2026, 12, 16, 12, 0, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        EyeActivity(timestamp=naive)

    ist = timezone(timedelta(hours=5, minutes=30))
    aware_ist = datetime(2026, 12, 16, 16, 30, 0, tzinfo=ist)
    pose = HeadPose(timestamp=aware_ist)
    assert pose.timestamp.tzinfo == timezone.utc
    assert pose.timestamp == datetime(2026, 12, 16, 11, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_rejected(bad_value: float) -> None:
    ts = utc_now()
    with pytest.raises(ValueError, match="finite"):
        EyeActivity(timestamp=ts, confidence=bad_value)
    with pytest.raises(ValueError, match="finite"):
        HeadPose(timestamp=ts, pitch_deg=bad_value)
    with pytest.raises(ValueError, match="finite"):
        BehaviouralAnalysis(timestamp=ts, focus_load_score=bad_value)


def test_range_and_type_validation() -> None:
    ts = utc_now()

    with pytest.raises(ValueError):
        EyeActivity(timestamp=ts, confidence=1.2)
    with pytest.raises(ValueError):
        EyeActivity(timestamp=ts, ear_mean=-0.1)
    with pytest.raises(TypeError):
        EyeActivity(timestamp=ts, blink_count=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        EyeActivity(timestamp=ts, confidence=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HeadPose(timestamp=ts, yaw_deg=181.0)
    with pytest.raises(ValueError):
        HeadPose(timestamp=ts, posture_deviation_deg=-1.0)
    with pytest.raises(ValueError):
        PersonalBaseline(baseline_id="   ", updated_at=ts)
    with pytest.raises(TypeError):
        BehaviouralAnalysis(
            timestamp=ts,
            contributing_signals=["eye_activity"],  # type: ignore[arg-type]
        )


def test_typing_activity_consent_and_window_invariants() -> None:
    ts = utc_now()

    with pytest.raises(ValueError, match="consent_granted is False"):
        TypingActivity(
            timestamp=ts,
            consent_granted=False,
            key_events_count=0,
        )

    with pytest.raises(ValueError, match="consent_granted is False"):
        TypingActivity(
            timestamp=ts,
            consent_granted=False,
            confidence=0.5,
        )

    with pytest.raises(ValueError, match="cannot exceed window_duration_sec"):
        TypingActivity(
            timestamp=ts,
            consent_granted=True,
            status=SensorStatus.ACTIVE,
            window_duration_sec=10.0,
            active_typing_sec=12.0,
        )


def test_break_recommendation_and_session_summary_invariants() -> None:
    ts = utc_now()

    with pytest.raises(ValueError, match="should_notify cannot be True"):
        BreakRecommendation(
            timestamp=ts,
            urgency=BreakUrgency.NONE,
            should_notify=True,
        )

    with pytest.raises(ValueError):
        BreakRecommendation(
            timestamp=ts,
            urgency=BreakUrgency.RECOMMENDED,
            should_notify=True,
            recommended_break_sec=0,
        )

    with pytest.raises(ValueError, match="earlier than started_at"):
        SessionSummary(
            session_id="sess-1",
            started_at=ts,
            ended_at=ts - timedelta(seconds=1),
        )

    with pytest.raises(ValueError, match="cannot exceed total_duration_sec"):
        SessionSummary(
            session_id="sess-1",
            started_at=ts,
            total_duration_sec=60.0,
            active_monitoring_sec=61.0,
        )


def test_models_module_has_no_hardware_ui_or_db_dependencies() -> None:
    models_path = Path(__file__).resolve().parents[2] / "src" / "blinkflow" / "models.py"
    tree = ast.parse(models_path.read_text(encoding="utf-8"))

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])

    forbidden = {
        "cv2",
        "mediapipe",
        "pynput",
        "streamlit",
        "plotly",
        "sqlite3",
        "numpy",
        "pandas",
        "river",
    }
    assert imported_roots.isdisjoint(forbidden)
