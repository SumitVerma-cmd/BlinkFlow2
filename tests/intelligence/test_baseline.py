"""Unit and synthetic-profile tests for ``blinkflow.intelligence.baseline``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from blinkflow.config import CalibrationConfig, ConfidenceConfig
from blinkflow.intelligence import BaselineRepositoryProtocol, PersonalBaselineManager
from blinkflow.models import (
    CalibrationStatus,
    EyeActivity,
    HeadPose,
    PersonalBaseline,
    SensorSnapshot,
    SensorStatus,
    TypingActivity,
)


class SpyRepository:
    """In-memory spy implementing ``BaselineRepositoryProtocol``."""

    def __init__(self, *, should_fail: bool = False) -> None:
        self.saved: list[PersonalBaseline] = []
        self.should_fail = should_fail

    def save_baseline(self, baseline: PersonalBaseline) -> None:
        if self.should_fail:
            raise OSError("Simulated SQLite write failure")
        self.saved.append(baseline)


def _make_snapshot(
    ts: datetime,
    *,
    blink_rate: float | None = 16.0,
    ear: float | None = 0.28,
    eye_status: SensorStatus = SensorStatus.ACTIVE,
    eye_conf: float = 0.9,
    pitch: float | None = -3.0,
    yaw: float | None = 1.0,
    roll: float | None = 0.5,
    pose_status: SensorStatus = SensorStatus.ACTIVE,
    pose_conf: float = 0.9,
    iki_ms: float | None = 200.0,
    typing_consent: bool = True,
    typing_status: SensorStatus = SensorStatus.ACTIVE,
    typing_conf: float = 0.9,
) -> SensorSnapshot:
    eye = EyeActivity(
        timestamp=ts,
        status=eye_status,
        ear_mean=ear,
        blink_rate_per_min=blink_rate,
        confidence=eye_conf,
    )
    pose = HeadPose(
        timestamp=ts,
        status=pose_status,
        pitch_deg=pitch,
        yaw_deg=yaw,
        roll_deg=roll,
        confidence=pose_conf,
    )
    if typing_consent:
        typing = TypingActivity(
            timestamp=ts,
            consent_granted=True,
            status=typing_status,
            window_duration_sec=60.0,
            key_events_count=30,
            active_typing_sec=10.0,
            mean_iki_ms=iki_ms,
            confidence=typing_conf,
        )
    else:
        typing = TypingActivity(
            timestamp=ts,
            consent_granted=False,
            status=SensorStatus.NO_CONSENT,
            confidence=0.0,
        )
    return SensorSnapshot(
        timestamp=ts,
        eye_activity=eye,
        head_pose=pose,
        typing_activity=typing,
        camera_status=eye_status,
        typing_status=typing.status,
        confidence=max(eye_conf, pose_conf, typing_conf),
    )


def test_configurable_calibration_period_and_clear_status_transitions() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    cal_cfg = CalibrationConfig(min_samples=10, warmup_duration_sec=20.0, ema_alpha=0.1)
    conf_cfg = ConfidenceConfig()
    manager = PersonalBaselineManager(cal_cfg, conf_cfg, baseline_id="user-cal")

    initial = manager.get_baseline(now=start)
    assert initial.baseline_id == "user-cal"
    assert initial.status == CalibrationStatus.UNINITIALIZED
    assert initial.sample_count == 0
    assert initial.baseline_blink_rate_per_min is None
    assert initial.baseline_ear is None
    assert initial.baseline_iki_ms is None
    assert initial.confidence == 0.0

    # First few measurements must NOT assume normal behaviour or complete calibration.
    for idx in range(5):
        snap = _make_snapshot(start + timedelta(seconds=idx * 2), blink_rate=18.0, ear=0.30)
        b = manager.update(snap)
        assert b.status == CalibrationStatus.CALIBRATING
        assert b.sample_count == idx + 1
        assert b.baseline_blink_rate_per_min is None
        assert 0.0 < b.confidence < 0.5

    # Even if min_samples is reached, warmup_duration_sec must also elapse.
    for idx in range(5, 10):
        snap = _make_snapshot(start + timedelta(seconds=idx * 2), blink_rate=18.0, ear=0.30)
        b = manager.update(snap)
        assert b.status == CalibrationStatus.CALIBRATING
        assert b.sample_count == idx + 1
        assert b.baseline_blink_rate_per_min is None

    # Once elapsed >= 20.0s and sample_count >= 10, calibration completes cleanly.
    final = manager.update(
        _make_snapshot(start + timedelta(seconds=20), blink_rate=18.0, ear=0.30)
    )
    assert final.status == CalibrationStatus.CALIBRATED
    assert final.sample_count == 11
    assert final.baseline_blink_rate_per_min == pytest.approx(18.0)
    assert final.baseline_ear == pytest.approx(0.30)
    assert final.confidence >= 0.6


def test_robust_median_calibration_resists_outliers() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    cal_cfg = CalibrationConfig(min_samples=15, warmup_duration_sec=14.0, ema_alpha=0.1)
    manager = PersonalBaselineManager(cal_cfg, ConfidenceConfig(), baseline_id="robust")

    # 12 normal samples around 16.0 blinks/min + 3 extreme calibration spikes (20% contamination).
    blink_rates = [
        15.8, 16.2, 55.0, 16.0, 15.9,
        16.1, 48.0, 16.0, 16.3, 15.7,
        62.0, 16.0, 16.1, 15.9, 16.0,
    ]
    for idx, rate in enumerate(blink_rates):
        baseline = manager.update(
            _make_snapshot(
                start + timedelta(seconds=idx),
                blink_rate=rate,
                ear=0.29 if rate < 30.0 else 0.12,
                iki_ms=210.0 if rate < 30.0 else 950.0,
            )
        )

    assert baseline.status == CalibrationStatus.CALIBRATED
    assert baseline.sample_count == 15
    assert baseline.baseline_blink_rate_per_min == pytest.approx(16.0, abs=0.2)
    assert baseline.baseline_ear == pytest.approx(0.29, abs=0.01)
    assert baseline.baseline_iki_ms == pytest.approx(210.0, abs=5.0)


def test_post_calibration_rejects_isolated_abnormal_spike_and_adapts_gradually() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    cal_cfg = CalibrationConfig(min_samples=10, warmup_duration_sec=9.0, ema_alpha=0.1)
    manager = PersonalBaselineManager(cal_cfg, ConfidenceConfig(), baseline_id="adapt")

    for idx in range(10):
        baseline = manager.update(
            _make_snapshot(
                start + timedelta(seconds=idx),
                blink_rate=15.0 + (0.2 if idx % 2 == 0 else -0.2),
                ear=0.28,
                iki_ms=200.0,
            )
        )
    assert baseline.status == CalibrationStatus.CALIBRATED
    pre_spike_blink = baseline.baseline_blink_rate_per_min
    pre_spike_iki = baseline.baseline_iki_ms
    assert pre_spike_blink == pytest.approx(15.0, abs=0.3)
    assert pre_spike_iki == pytest.approx(200.0, abs=1.0)

    # Isolated extreme abnormal measurements must NOT permanently corrupt the baseline.
    after_spike = manager.update(
        _make_snapshot(
            start + timedelta(seconds=10),
            blink_rate=65.0,
            ear=0.08,
            pitch=45.0,
            iki_ms=1400.0,
        )
    )
    assert after_spike.baseline_blink_rate_per_min == pytest.approx(pre_spike_blink)
    assert after_spike.baseline_iki_ms == pytest.approx(pre_spike_iki)

    # Returning to normal observations leaves the baseline unaffected by the spike.
    after_recovery = manager.update(
        _make_snapshot(
            start + timedelta(seconds=11),
            blink_rate=15.0,
            ear=0.28,
            iki_ms=200.0,
        )
    )
    assert after_recovery.baseline_blink_rate_per_min == pytest.approx(15.0, abs=0.3)
    assert after_recovery.baseline_iki_ms == pytest.approx(200.0, abs=1.0)

    # Sustained gradual shift (e.g., typing cadence shifts from 200ms to 250ms over 25 samples).
    for idx in range(12, 37):
        shifted = manager.update(
            _make_snapshot(
                start + timedelta(seconds=idx),
                blink_rate=18.5,
                ear=0.28,
                iki_ms=250.0,
            )
        )

    assert shifted.baseline_blink_rate_per_min is not None
    assert shifted.baseline_blink_rate_per_min > 17.5
    assert shifted.baseline_iki_ms is not None
    assert shifted.baseline_iki_ms > 235.0


def test_missing_and_unreliable_measurements_never_corrupt_or_count() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    cal_cfg = CalibrationConfig(min_samples=5, warmup_duration_sec=4.0, ema_alpha=0.1)
    conf_cfg = ConfidenceConfig(
        min_vision_confidence=0.6, min_pose_confidence=0.6, min_typing_confidence=0.6
    )
    manager = PersonalBaselineManager(cal_cfg, conf_cfg, baseline_id="partial")

    # 1. All-missing / low-confidence / unconsented snapshots must not count or interpret as zero.
    low_conf = _make_snapshot(
        start,
        blink_rate=0.0,
        ear=0.1,
        eye_conf=0.3,
        pose_conf=0.2,
        typing_consent=False,
    )
    b0 = manager.update(low_conf)
    assert b0.status == CalibrationStatus.UNINITIALIZED
    assert b0.sample_count == 0
    assert b0.baseline_blink_rate_per_min is None

    occluded = SensorSnapshot(
        timestamp=start + timedelta(seconds=1),
        eye_activity=EyeActivity(
            timestamp=start + timedelta(seconds=1),
            status=SensorStatus.OCCLUDED,
            confidence=0.95,
        ),
        head_pose=HeadPose(
            timestamp=start + timedelta(seconds=1),
            status=SensorStatus.FACE_NOT_DETECTED,
            confidence=0.95,
        ),
        typing_activity=None,
        camera_status=SensorStatus.OCCLUDED,
        typing_status=SensorStatus.NO_CONSENT,
        confidence=0.0,
    )
    b1 = manager.update(occluded)
    assert b1.status == CalibrationStatus.UNINITIALIZED
    assert b1.sample_count == 0

    # 2. Vision-only observations (typing consent disabled): eye/pose calibrate, IKI stays None.
    for idx in range(5):
        b2 = manager.update(
            _make_snapshot(
                start + timedelta(seconds=2 + idx),
                blink_rate=14.0,
                ear=0.27,
                pitch=-4.0,
                typing_consent=False,
            )
        )
    assert b2.status == CalibrationStatus.CALIBRATED
    assert b2.sample_count == 5
    assert b2.baseline_blink_rate_per_min == pytest.approx(14.0)
    assert b2.baseline_ear == pytest.approx(0.27)
    assert b2.baseline_head_pitch_deg == pytest.approx(-4.0)
    assert b2.baseline_iki_ms is None  # Missing modality must stay None, never 0.0.

    # 3. Non-finite (NaN) measurement injected via mock-like object is safely ignored.
    nan_snapshot = _make_snapshot(start + timedelta(seconds=10), blink_rate=14.0)
    fake_eye = SimpleNamespace(
        timestamp=start + timedelta(seconds=10),
        status=SensorStatus.ACTIVE,
        blink_rate_per_min=float("nan"),
        ear_mean=float("inf"),
        confidence=0.95,
    )
    object.__setattr__(nan_snapshot, "eye_activity", fake_eye)
    b3 = manager.update(nan_snapshot)
    assert b3.baseline_blink_rate_per_min == pytest.approx(14.0)
    assert b3.baseline_ear == pytest.approx(0.27)


def test_reset_stale_transition_and_hydration() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    cal_cfg = CalibrationConfig(
        min_samples=5, warmup_duration_sec=4.0, max_baseline_age_hours=24.0
    )
    manager = PersonalBaselineManager(cal_cfg, ConfidenceConfig(), baseline_id="user-x")

    for idx in range(5):
        manager.update(
            _make_snapshot(start + timedelta(seconds=idx), blink_rate=17.0, ear=0.29)
        )

    fresh = manager.get_baseline(now=start + timedelta(hours=1))
    assert fresh.status == CalibrationStatus.CALIBRATED

    stale = manager.get_baseline(now=start + timedelta(hours=25))
    assert stale.status == CalibrationStatus.STALE
    assert stale.baseline_blink_rate_per_min == pytest.approx(17.0)
    assert stale.confidence < fresh.confidence

    # Hydrate a new manager from the persisted PersonalBaseline.
    hydrated = PersonalBaselineManager(
        cal_cfg, ConfidenceConfig(), initial_baseline=fresh
    )
    hydrated_state = hydrated.get_baseline(now=start + timedelta(hours=2))
    assert hydrated_state.baseline_id == "user-x"
    assert hydrated_state.status == CalibrationStatus.CALIBRATED
    assert hydrated_state.baseline_blink_rate_per_min == pytest.approx(17.0)

    # Reset clears all learned statistics.
    reset_state = hydrated.reset(baseline_id="user-y", now=start + timedelta(hours=3))
    assert reset_state.baseline_id == "user-y"
    assert reset_state.status == CalibrationStatus.UNINITIALIZED
    assert reset_state.sample_count == 0
    assert reset_state.baseline_blink_rate_per_min is None
    assert reset_state.baseline_ear is None
    assert reset_state.baseline_head_pitch_deg is None
    assert reset_state.baseline_iki_ms is None
    assert reset_state.confidence == 0.0


def test_persistence_called_only_when_enabled() -> None:
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    cal_cfg = CalibrationConfig(min_samples=3, warmup_duration_sec=2.0)

    # Persistence disabled: repository must NEVER be invoked.
    spy_disabled = SpyRepository()
    assert isinstance(spy_disabled, BaselineRepositoryProtocol)
    mgr_disabled = PersonalBaselineManager(
        cal_cfg,
        ConfidenceConfig(),
        baseline_id="no-persist",
        repository=spy_disabled,
        persistence_enabled=False,
    )
    for idx in range(3):
        mgr_disabled.update(_make_snapshot(start + timedelta(seconds=idx)))
    assert mgr_disabled.save() is False
    mgr_disabled.reset()
    assert len(spy_disabled.saved) == 0

    # Persistence enabled: repository receives updated and reset baselines.
    spy_enabled = SpyRepository()
    mgr_enabled = PersonalBaselineManager(
        cal_cfg,
        ConfidenceConfig(),
        baseline_id="persist-ok",
        repository=spy_enabled,
        persistence_enabled=True,
    )
    for idx in range(3):
        mgr_enabled.update(_make_snapshot(start + timedelta(seconds=idx), blink_rate=19.0))
    assert len(spy_enabled.saved) == 3
    assert spy_enabled.saved[-1].status == CalibrationStatus.CALIBRATED
    assert spy_enabled.saved[-1].baseline_blink_rate_per_min == pytest.approx(19.0)

    mgr_enabled.reset()
    assert len(spy_enabled.saved) == 4
    assert spy_enabled.saved[-1].status == CalibrationStatus.UNINITIALIZED

    # Repository write failure degrades gracefully without crashing update().
    failing_repo = SpyRepository(should_fail=True)
    mgr_resilient = PersonalBaselineManager(
        cal_cfg,
        ConfidenceConfig(),
        baseline_id="persist-fail",
        repository=failing_repo,
        persistence_enabled=True,
    )
    res = mgr_resilient.update(_make_snapshot(start, blink_rate=16.0))
    assert res.sample_count == 1


def test_two_synthetic_user_profiles_produce_distinct_personal_baselines() -> None:
    """Two individuals with different normal patterns produce distinct baselines."""
    start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    cal_cfg = CalibrationConfig(min_samples=15, warmup_duration_sec=14.0, ema_alpha=0.1)
    conf_cfg = ConfidenceConfig()

    # Profile A: higher blink rate (~21/min), wider EAR (~0.32), upright posture, rapid typist (~135ms).
    alice_mgr = PersonalBaselineManager(cal_cfg, conf_cfg, baseline_id="user-alice")
    # Profile B: lower blink rate (~11/min), narrower EAR (~0.25), forward tilt, deliberate typist (~295ms).
    bob_mgr = PersonalBaselineManager(cal_cfg, conf_cfg, baseline_id="user-bob")

    for idx in range(20):
        ts = start + timedelta(seconds=idx)
        jitter = (idx % 3 - 1) * 0.3
        alice_baseline = alice_mgr.update(
            _make_snapshot(
                ts,
                blink_rate=21.0 + jitter,
                ear=0.32 + jitter * 0.01,
                pitch=-1.5 + jitter,
                yaw=0.5,
                roll=0.0,
                iki_ms=135.0 + jitter * 5.0,
            )
        )
        bob_baseline = bob_mgr.update(
            _make_snapshot(
                ts,
                blink_rate=11.0 + jitter,
                ear=0.25 + jitter * 0.01,
                pitch=-11.0 + jitter,
                yaw=-4.0,
                roll=2.5,
                iki_ms=295.0 + jitter * 8.0,
            )
        )

    assert alice_baseline.baseline_id == "user-alice"
    assert bob_baseline.baseline_id == "user-bob"
    assert alice_baseline.status == CalibrationStatus.CALIBRATED
    assert bob_baseline.status == CalibrationStatus.CALIBRATED

    assert alice_baseline.baseline_blink_rate_per_min == pytest.approx(21.0, abs=0.5)
    assert bob_baseline.baseline_blink_rate_per_min == pytest.approx(11.0, abs=0.5)
    assert alice_baseline.baseline_blink_rate_per_min - bob_baseline.baseline_blink_rate_per_min > 8.0

    assert alice_baseline.baseline_ear == pytest.approx(0.32, abs=0.01)
    assert bob_baseline.baseline_ear == pytest.approx(0.25, abs=0.01)

    assert alice_baseline.baseline_head_pitch_deg == pytest.approx(-1.5, abs=0.5)
    assert bob_baseline.baseline_head_pitch_deg == pytest.approx(-11.0, abs=0.5)

    assert alice_baseline.baseline_iki_ms == pytest.approx(135.0, abs=5.0)
    assert bob_baseline.baseline_iki_ms == pytest.approx(295.0, abs=5.0)
    assert bob_baseline.baseline_iki_ms - alice_baseline.baseline_iki_ms > 140.0


def test_input_validation_and_update_signals_helper() -> None:
    cal_cfg = CalibrationConfig(min_samples=3, warmup_duration_sec=2.0)
    conf_cfg = ConfidenceConfig()

    with pytest.raises(TypeError):
        PersonalBaselineManager("bad", conf_cfg)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PersonalBaselineManager(cal_cfg, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PersonalBaselineManager(cal_cfg, conf_cfg, baseline_id="   ")
    with pytest.raises(TypeError):
        PersonalBaselineManager(
            cal_cfg, conf_cfg, repository=object(), persistence_enabled=True  # type: ignore[arg-type]
        )

    mgr = PersonalBaselineManager(cal_cfg, conf_cfg)
    with pytest.raises(TypeError):
        mgr.update("not-a-snapshot")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timezone-aware"):
        mgr.get_baseline(now=datetime(2026, 12, 16, 12, 0, 0))
    with pytest.raises(ValueError):
        mgr.reset(baseline_id="   ")

    ts = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
    b = mgr.update_signals(
        timestamp=ts,
        eye_activity=EyeActivity(
            timestamp=ts, status=SensorStatus.ACTIVE, blink_rate_per_min=16.0, confidence=0.9
        ),
    )
    assert b.sample_count == 1
    assert b.status == CalibrationStatus.CALIBRATING
