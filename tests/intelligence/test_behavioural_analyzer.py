"""Unit tests for ``blinkflow.intelligence.behavioural_analyzer``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from blinkflow.config import (
    AnalysisWindowConfig,
    CalibrationConfig,
    ConfidenceConfig,
)
from blinkflow.intelligence import BehaviouralAnalyzer, BehaviouralExplanation
from blinkflow.models import (
    BehaviouralAnalysis,
    BehaviouralState,
    CalibrationStatus,
    EyeActivity,
    HeadPose,
    PersonalBaseline,
    SensorSnapshot,
    SensorStatus,
    TypingActivity,
)


def _calibrated_baseline(ts: datetime) -> PersonalBaseline:
    return PersonalBaseline(
        baseline_id="user-alice",
        updated_at=ts,
        status=CalibrationStatus.CALIBRATED,
        sample_count=40,
        baseline_blink_rate_per_min=16.0,
        baseline_ear=0.28,
        baseline_head_pitch_deg=-3.0,
        baseline_head_yaw_deg=1.0,
        baseline_head_roll_deg=0.0,
        baseline_iki_ms=200.0,
        confidence=0.92,
    )


def _make_snapshot(
    ts: datetime,
    *,
    blink_rate: float | None = 16.0,
    perclos: float | None = 0.04,
    eye_status: SensorStatus = SensorStatus.ACTIVE,
    eye_conf: float = 0.9,
    pitch: float | None = -3.0,
    yaw: float | None = 1.0,
    roll: float | None = 0.0,
    pose_status: SensorStatus = SensorStatus.ACTIVE,
    pose_conf: float = 0.9,
    iki_ms: float | None = 200.0,
    typing_consent: bool = True,
    typing_status: SensorStatus = SensorStatus.ACTIVE,
    typing_conf: float = 0.9,
    include_camera: bool = True,
    include_typing: bool = True,
) -> SensorSnapshot:
    eye = (
        EyeActivity(
            timestamp=ts,
            status=eye_status,
            blink_rate_per_min=blink_rate,
            perclos=perclos,
            confidence=eye_conf,
        )
        if include_camera
        else None
    )
    pose = (
        HeadPose(
            timestamp=ts,
            status=pose_status,
            pitch_deg=pitch,
            yaw_deg=yaw,
            roll_deg=roll,
            confidence=pose_conf,
        )
        if include_camera
        else None
    )
    if not include_typing:
        typing = None
        t_status = SensorStatus.NO_CONSENT
    elif typing_consent:
        typing = TypingActivity(
            timestamp=ts,
            consent_granted=True,
            status=typing_status,
            window_duration_sec=60.0,
            key_events_count=30 if iki_ms is not None else 0,
            active_typing_sec=10.0 if iki_ms is not None else 0.0,
            mean_iki_ms=iki_ms,
            confidence=typing_conf,
        )
        t_status = typing_status
    else:
        typing = TypingActivity(
            timestamp=ts,
            consent_granted=False,
            status=SensorStatus.NO_CONSENT,
            confidence=0.0,
        )
        t_status = SensorStatus.NO_CONSENT

    return SensorSnapshot(
        timestamp=ts,
        eye_activity=eye,
        head_pose=pose,
        typing_activity=typing,
        camera_status=eye_status if include_camera else SensorStatus.UNAVAILABLE,
        typing_status=t_status,
        confidence=0.9 if include_camera or (include_typing and typing_consent) else 0.0,
    )


def _make_analyzer() -> BehaviouralAnalyzer:
    return BehaviouralAnalyzer(
        window_config=AnalysisWindowConfig(
            intelligence_tick_sec=2.0,
            low_blink_ratio_threshold=0.7,
            posture_drift_threshold_deg=15.0,
            prolonged_session_sec=1200.0,
        ),
        confidence_config=ConfidenceConfig(),
        calibration_config=CalibrationConfig(),
    )


def test_stable_baseline_produces_typical_low_change_score() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    baseline = _calibrated_baseline(start)
    analyzer = _make_analyzer()

    for idx in range(5):
        ts = start + timedelta(seconds=idx * 2)
        snap = _make_snapshot(
            ts,
            blink_rate=15.8 + (idx % 2) * 0.4,
            pitch=-3.2,
            yaw=1.3,
            roll=0.2,
            iki_ms=202.0,
        )
        detail = analyzer.analyze_detailed(snap, baseline, continuous_screen_sec=120.0)

    assert isinstance(detail, BehaviouralExplanation)
    assert isinstance(detail.analysis, BehaviouralAnalysis)
    assert detail.sufficient_data is True
    assert detail.analysis_timestamp == start + timedelta(seconds=8)
    assert detail.state == BehaviouralState.TYPICAL
    assert detail.behavioural_change_score is not None
    assert detail.behavioural_change_score < 0.15
    assert detail.confidence >= 0.7
    assert detail.contributing_signals == ("eye_activity", "head_pose", "typing_activity")
    assert "near personal baseline" in detail.explanation.lower()


def test_sustained_deviation_detects_shift_and_explains_signals() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    baseline = _calibrated_baseline(start)
    analyzer = _make_analyzer()

    # Start typical, then apply sustained low blink rate + forward head orientation drift + faster IKI.
    for idx in range(3):
        analyzer.analyze(
            _make_snapshot(start + timedelta(seconds=idx * 2)),
            baseline,
            continuous_screen_sec=300.0,
        )

    for idx in range(3, 12):
        ts = start + timedelta(seconds=idx * 2)
        detail = analyzer.analyze_detailed(
            _make_snapshot(
                ts,
                blink_rate=7.5,  # 0.47x baseline (well below 0.7x)
                pitch=-23.0,     # 20 deg shift from -3.0 deg
                yaw=6.0,
                iki_ms=110.0,    # 0.55x baseline
            ),
            baseline,
            continuous_screen_sec=400.0,
        )

    assert detail.sufficient_data is True
    assert detail.state == BehaviouralState.ELEVATED_FOCUS_LOAD
    assert detail.behavioural_change_score is not None
    assert detail.behavioural_change_score > 0.6
    assert detail.analysis.blink_rate_ratio == pytest.approx(7.5 / 16.0)
    assert detail.analysis.posture_drift_deg is not None
    assert detail.analysis.posture_drift_deg > 18.0
    assert detail.analysis.typing_cadence_ratio == pytest.approx(110.0 / 200.0)
    assert "sustained behavioural shift" in detail.explanation.lower()
    # Scientific accuracy: must not claim medical conditions or neck fatigue.
    for forbidden in ("dry eye", "diagnosis", "disease", "neck fatigue", "eye strain"):
        assert forbidden not in detail.explanation.lower()


def test_isolated_abnormal_reading_does_not_trigger_alert_state() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    baseline = _calibrated_baseline(start)
    analyzer = _make_analyzer()

    for idx in range(5):
        analyzer.analyze(
            _make_snapshot(start + timedelta(seconds=idx * 2)),
            baseline,
            continuous_screen_sec=180.0,
        )

    # Single extreme spike on tick 5.
    spike = analyzer.analyze_detailed(
        _make_snapshot(
            start + timedelta(seconds=10),
            blink_rate=2.0,
            pitch=35.0,
            iki_ms=600.0,
        ),
        baseline,
        continuous_screen_sec=190.0,
    )
    assert spike.state == BehaviouralState.TYPICAL
    assert spike.behavioural_change_score is not None
    assert spike.behavioural_change_score < 0.35

    # Next tick returns to normal and score decays cleanly.
    recovered = analyzer.analyze(
        _make_snapshot(start + timedelta(seconds=12)),
        baseline,
        continuous_screen_sec=192.0,
    )
    assert recovered.state == BehaviouralState.TYPICAL
    assert recovered.focus_load_score is not None
    assert recovered.focus_load_score < spike.behavioural_change_score


def test_missing_camera_data_falls_back_to_typing_only_mode() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    baseline = _calibrated_baseline(start)
    analyzer = _make_analyzer()

    detail = analyzer.analyze_detailed(
        _make_snapshot(
            start,
            include_camera=False,
            iki_ms=200.0,
            typing_consent=True,
            typing_conf=0.9,
        ),
        baseline,
        continuous_screen_sec=1300.0,  # Prolonged session > 1200s
    )

    assert detail.sufficient_data is True
    assert detail.analysis.blink_rate_ratio is None
    assert detail.analysis.posture_drift_deg is None
    assert detail.analysis.typing_cadence_ratio == pytest.approx(1.0)
    assert "eye_activity" not in detail.contributing_signals
    assert "head_pose" not in detail.contributing_signals
    assert "typing_activity" in detail.contributing_signals
    assert "continuous_screen_time" in detail.contributing_signals
    assert detail.state == BehaviouralState.PROLONGED_SESSION


def test_missing_typing_data_falls_back_to_vision_only_mode() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    baseline = _calibrated_baseline(start)
    analyzer = _make_analyzer()

    # Test both unconsented typing and typing silence (mean_iki_ms=None).
    for idx in range(6):
        ts = start + timedelta(seconds=idx * 2)
        detail = analyzer.analyze_detailed(
            _make_snapshot(
                ts,
                blink_rate=8.0,  # Sustained low blink rate (0.5x baseline)
                pitch=-3.0,
                typing_consent=(idx % 2 == 1),
                iki_ms=None,
            ),
            baseline,
            continuous_screen_sec=240.0,
        )

    assert detail.sufficient_data is True
    assert detail.analysis.typing_cadence_ratio is None
    assert "typing_activity" not in detail.contributing_signals
    assert "eye_activity" in detail.contributing_signals
    assert detail.state == BehaviouralState.LOW_BLINK_TREND


def test_unreliable_measurements_rejected_and_insufficient_data_reported() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    baseline = _calibrated_baseline(start)
    analyzer = _make_analyzer()

    # Sub-threshold confidences across all modalities.
    low_conf = _make_snapshot(
        start,
        blink_rate=2.0,
        eye_conf=0.2,
        pitch=40.0,
        pose_conf=0.3,
        iki_ms=900.0,
        typing_conf=0.1,
    )
    detail = analyzer.analyze_detailed(low_conf, baseline, continuous_screen_sec=300.0)
    assert detail.sufficient_data is False
    assert detail.state == BehaviouralState.INSUFFICIENT_DATA
    assert detail.behavioural_change_score is None
    assert detail.contributing_signals == ()
    assert detail.confidence == 0.0

    # Non-finite values injected in a mock-like object are safely ignored.
    bad_snap = _make_snapshot(start + timedelta(seconds=2), include_typing=False)
    object.__setattr__(
        bad_snap,
        "eye_activity",
        SimpleNamespace(
            timestamp=start + timedelta(seconds=2),
            status=SensorStatus.ACTIVE,
            blink_rate_per_min=float("nan"),
            perclos=float("nan"),
            confidence=0.95,
        ),
    )
    object.__setattr__(
        bad_snap,
        "head_pose",
        SimpleNamespace(
            timestamp=start + timedelta(seconds=2),
            status=SensorStatus.ACTIVE,
            pitch_deg=float("nan"),
            yaw_deg=float("inf"),
            roll_deg=None,
            posture_deviation_deg=None,
            confidence=0.95,
        ),
    )
    nan_detail = analyzer.analyze_detailed(bad_snap, baseline, continuous_screen_sec=300.0)
    assert nan_detail.sufficient_data is False
    assert nan_detail.state == BehaviouralState.INSUFFICIENT_DATA


def test_incomplete_calibration_returns_insufficient_data() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    analyzer = _make_analyzer()
    snap = _make_snapshot(start, blink_rate=6.0, pitch=-30.0, iki_ms=100.0)

    for status in (CalibrationStatus.UNINITIALIZED, CalibrationStatus.CALIBRATING):
        incomplete = PersonalBaseline(
            baseline_id="user-new",
            updated_at=start,
            status=status,
            sample_count=0 if status == CalibrationStatus.UNINITIALIZED else 5,
            confidence=0.0 if status == CalibrationStatus.UNINITIALIZED else 0.25,
        )
        detail = analyzer.analyze_detailed(snap, incomplete, continuous_screen_sec=120.0)
        assert detail.sufficient_data is False
        assert detail.state == BehaviouralState.INSUFFICIENT_DATA
        assert detail.behavioural_change_score is None
        assert detail.contributing_signals == ()
        assert detail.confidence < 0.4
        assert "calibration" in detail.explanation.lower()


def test_reset_and_input_validation() -> None:
    with pytest.raises(TypeError):
        BehaviouralAnalyzer("bad", ConfidenceConfig(), CalibrationConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        BehaviouralAnalyzer(AnalysisWindowConfig(), "bad", CalibrationConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        BehaviouralAnalyzer(AnalysisWindowConfig(), ConfidenceConfig(), "bad")  # type: ignore[arg-type]

    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    baseline = _calibrated_baseline(start)
    analyzer = _make_analyzer()
    snap = _make_snapshot(start)

    with pytest.raises(TypeError):
        analyzer.analyze("bad", baseline, 10.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        analyzer.analyze(snap, "bad", 10.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        analyzer.analyze(snap, baseline, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        analyzer.analyze(snap, baseline, -1.0)
    with pytest.raises(ValueError):
        analyzer.analyze(snap, baseline, float("nan"))

    # Sustained posture drift triggers POSTURE_DRIFT, then reset clears accumulators.
    for idx in range(5):
        res = analyzer.analyze_signals(
            timestamp=start + timedelta(seconds=idx * 2),
            baseline=baseline,
            continuous_screen_sec=60.0,
            head_pose=HeadPose(
                timestamp=start + timedelta(seconds=idx * 2),
                status=SensorStatus.ACTIVE,
                pitch_deg=-25.0,
                yaw_deg=1.0,
                roll_deg=0.0,
                confidence=0.95,
            ),
        )
    assert res.state == BehaviouralState.POSTURE_DRIFT
    assert analyzer.get_last_explanation() is not None

    analyzer.reset()
    assert analyzer.get_last_explanation() is None
