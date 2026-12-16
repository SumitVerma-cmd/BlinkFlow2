"""Unit, resilience, and privacy tests for ``blinkflow.behaviour.typing_monitor``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import errno
import logging
import math
import threading
from typing import Any, Callable

import pytest

import blinkflow.behaviour.typing_monitor as typing_monitor_module
from blinkflow.behaviour import TypingBurstMetrics, TypingMonitor
from blinkflow.config import AnalysisWindowConfig, PrivacyConfig
from blinkflow.models import SensorStatus, TypingActivity


class FakeClock:
    """Deterministic UTC clock for testing rolling windows without sleeping."""

    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


class FakeListener:
    """Test double for ``pynput.keyboard.Listener``."""

    instances: list[FakeListener] = []

    def __init__(self, on_press: Callable[[Any], None] | None = None) -> None:
        self.on_press = on_press
        self.started = False
        self.stopped = False
        self.joined = False
        self.waited = False
        self.alive = False
        self.running = False
        self.start_error: BaseException | None = None
        self.wait_error: BaseException | None = None
        self.stop_error: BaseException | None = None
        self.join_error: BaseException | None = None
        FakeListener.instances.append(self)

    def start(self) -> None:
        if self.start_error is not None:
            raise self.start_error
        self.started = True
        self.alive = True
        self.running = True

    def wait(self) -> None:
        if self.wait_error is not None:
            raise self.wait_error
        self.waited = True

    def stop(self) -> None:
        self.stopped = True
        self.alive = False
        self.running = False
        if self.stop_error is not None:
            raise self.stop_error

    def join(self, timeout: float | None = None) -> None:
        self.joined = True
        if self.join_error is not None:
            raise self.join_error

    def is_alive(self) -> bool:
        return self.alive

    def emit_press(self, key: Any) -> None:
        if self.on_press is not None:
            self.on_press(key)

    def simulate_crash(self) -> None:
        self.alive = False
        self.running = False


class StrictBlindKey:
    """Sentinel key whose character or string representation raises if touched."""

    @property
    def char(self) -> str:
        raise AssertionError("Key character must never be accessed.")

    @property
    def vk(self) -> int:
        raise AssertionError("Key virtual code must never be accessed.")

    @property
    def name(self) -> str:
        raise AssertionError("Key name must never be accessed.")

    def __str__(self) -> str:
        raise AssertionError("Key must never be converted to str.")

    def __repr__(self) -> str:
        raise AssertionError("Key must never be converted to repr.")


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(typing_monitor_module, "utc_now", fake)
    return fake


@pytest.fixture
def fake_listener_factory(monkeypatch: pytest.MonkeyPatch) -> type[FakeListener]:
    FakeListener.instances.clear()

    def _factory(on_press: Any) -> FakeListener:
        return FakeListener(on_press=on_press)

    monkeypatch.setattr(typing_monitor_module, "_create_pynput_listener", _factory)
    return FakeListener


def _make_monitor(window_sec: float = 60.0) -> TypingMonitor:
    return TypingMonitor(
        window_config=AnalysisWindowConfig(typing_window_sec=window_sec),
        privacy_config=PrivacyConfig(),
    )


def test_monitoring_disabled_and_consent_gate(
    clock: FakeClock, fake_listener_factory: type[FakeListener]
) -> None:
    monitor = _make_monitor()

    # Initial state must require explicit consent and attach zero listeners.
    assert monitor.get_status() == SensorStatus.NO_CONSENT
    assert monitor.start() == SensorStatus.NO_CONSENT
    assert monitor.start_monitoring() == SensorStatus.NO_CONSENT
    assert len(fake_listener_factory.instances) == 0

    activity = monitor.get_activity()
    assert isinstance(activity, TypingActivity)
    assert activity.consent_granted is False
    assert activity.status == SensorStatus.NO_CONSENT
    assert activity.window_duration_sec is None
    assert activity.key_events_count is None
    assert activity.active_typing_sec is None
    assert activity.mean_iki_ms is None
    assert activity.iki_std_ms is None
    assert activity.typing_rate_keys_per_min is None
    assert activity.pause_duration_sec is None
    assert activity.confidence == 0.0

    # Granting consent does not auto-start the listener until start() is called.
    assert monitor.set_consent(True) == SensorStatus.DISABLED
    assert len(fake_listener_factory.instances) == 0
    disabled_activity = monitor.get_latest_activity()
    assert disabled_activity.consent_granted is True
    assert disabled_activity.status == SensorStatus.DISABLED
    assert disabled_activity.key_events_count is None
    assert disabled_activity.confidence == 0.0

    # Start monitoring, emit keys, then stop monitoring.
    assert monitor.start_monitoring() == SensorStatus.ACTIVE
    assert len(fake_listener_factory.instances) == 1
    listener = fake_listener_factory.instances[0]
    listener.emit_press("a")
    clock.advance(0.2)
    listener.emit_press("b")

    monitor.stop_monitoring()
    assert listener.stopped is True
    assert listener.joined is True
    assert monitor.get_status() == SensorStatus.DISABLED
    stopped_activity = monitor.latest_activity
    assert stopped_activity.status == SensorStatus.DISABLED
    assert stopped_activity.key_events_count is None
    assert stopped_activity.confidence == 0.0

    # Revoking consent stops any active listener and clears metrics.
    assert monitor.start() == SensorStatus.ACTIVE
    second_listener = fake_listener_factory.instances[1]
    second_listener.emit_press("x")
    assert monitor.set_consent(False) == SensorStatus.NO_CONSENT
    assert second_listener.stopped is True
    assert second_listener.joined is True
    revoked_activity = monitor.get_activity()
    assert revoked_activity.consent_granted is False
    assert revoked_activity.status == SensorStatus.NO_CONSENT
    assert revoked_activity.key_events_count is None
    assert revoked_activity.confidence == 0.0


def test_pause_and_resume_halt_keystroke_recording(
    clock: FakeClock, fake_listener_factory: type[FakeListener]
) -> None:
    monitor = _make_monitor()
    monitor.set_consent(True)
    assert monitor.start() == SensorStatus.ACTIVE
    listener = fake_listener_factory.instances[0]

    listener.emit_press("a")
    clock.advance(0.2)
    listener.emit_press("b")

    assert monitor.pause() == SensorStatus.PAUSED
    paused_activity = monitor.get_activity()
    assert paused_activity.status == SensorStatus.PAUSED
    assert paused_activity.key_events_count is None
    assert paused_activity.confidence == 0.0

    # Keys arriving while paused must be ignored.
    clock.advance(0.2)
    listener.emit_press("c")
    clock.advance(0.2)
    listener.emit_press("d")

    assert monitor.resume() == SensorStatus.ACTIVE
    resumed_activity = monitor.get_activity()
    assert resumed_activity.status == SensorStatus.ACTIVE
    assert resumed_activity.key_events_count == 2


def test_no_typing_activity(
    clock: FakeClock, fake_listener_factory: type[FakeListener]
) -> None:
    monitor = _make_monitor(window_sec=60.0)
    monitor.set_consent(True)
    assert monitor.start() == SensorStatus.ACTIVE

    clock.advance(12.5)
    activity = monitor.get_activity()
    assert activity.consent_granted is True
    assert activity.status == SensorStatus.ACTIVE
    assert activity.window_duration_sec == 60.0
    assert activity.key_events_count == 0
    assert activity.active_typing_sec == 0.0
    assert activity.mean_iki_ms is None
    assert activity.iki_std_ms is None
    assert activity.typing_rate_keys_per_min == 0.0
    assert activity.pause_duration_sec == pytest.approx(12.5)
    assert 0.0 < activity.confidence <= 0.5

    bursts = monitor.get_burst_summary()
    assert isinstance(bursts, TypingBurstMetrics)
    assert bursts.burst_count == 0
    assert bursts.active_burst is False
    assert bursts.current_burst_events == 0
    assert bursts.current_burst_duration_sec == 0.0
    assert bursts.total_burst_duration_sec == 0.0


def test_short_typing_burst(
    clock: FakeClock, fake_listener_factory: type[FakeListener]
) -> None:
    monitor = _make_monitor(window_sec=60.0)
    monitor.set_consent(True)
    assert monitor.start() == SensorStatus.ACTIVE
    listener = fake_listener_factory.instances[0]

    # 5 keystrokes spaced 150ms apart -> 4 intervals of 150ms.
    for idx in range(5):
        if idx > 0:
            clock.advance(0.15)
        listener.emit_press(f"k{idx}")

    activity = monitor.get_activity()
    assert activity.status == SensorStatus.ACTIVE
    assert activity.key_events_count == 5
    assert activity.mean_iki_ms == pytest.approx(150.0)
    assert activity.iki_std_ms == pytest.approx(0.0)
    assert activity.active_typing_sec == pytest.approx(0.8)  # 0.2s initial + 4 * 0.15s
    assert activity.typing_rate_keys_per_min == pytest.approx(5.0)
    assert activity.pause_duration_sec == pytest.approx(0.0)
    assert activity.confidence >= 0.5

    bursts = monitor.get_burst_summary()
    assert bursts.burst_count == 1
    assert bursts.active_burst is True
    assert bursts.current_burst_events == 5
    assert bursts.current_burst_duration_sec == pytest.approx(0.6)
    assert bursts.total_burst_duration_sec == pytest.approx(0.8)


def test_sustained_typing_activity_and_rolling_window_eviction(
    clock: FakeClock, fake_listener_factory: type[FakeListener]
) -> None:
    monitor = _make_monitor(window_sec=20.0)
    monitor.set_consent(True)
    assert monitor.start() == SensorStatus.ACTIVE
    listener = fake_listener_factory.instances[0]

    # Burst 1 at t=0..2.0s: 11 keys spaced 200ms apart (10 IKIs of 200ms).
    for idx in range(11):
        if idx > 0:
            clock.advance(0.2)
        listener.emit_press("x")

    # 3-second pause (separates burst 1 and burst 2).
    clock.advance(3.0)

    # Burst 2 at t=5.0..9.0s: 21 keys alternating 150ms and 250ms (20 IKIs, mean=200ms, std=50ms).
    for idx in range(21):
        if idx > 0:
            step = 0.15 if idx % 2 == 1 else 0.25
            clock.advance(step)
        listener.emit_press("y")

    activity = monitor.get_activity()
    assert activity.status == SensorStatus.ACTIVE
    assert activity.key_events_count == 32
    assert activity.mean_iki_ms == pytest.approx(200.0)
    expected_std = math.sqrt((20 * (50.0**2)) / 30.0)
    assert activity.iki_std_ms == pytest.approx(expected_std)
    assert activity.typing_rate_keys_per_min == pytest.approx((32 / 20.0) * 60.0)
    assert activity.active_typing_sec is not None
    assert 0.0 < activity.active_typing_sec <= 20.0
    assert activity.confidence == pytest.approx(1.0)

    bursts = monitor.get_burst_summary()
    assert bursts.burst_count == 2
    assert bursts.active_burst is True

    # Advance to t=23.0s: Burst 1 (t=0..2.0s) falls completely outside the 20s window [3.0, 23.0].
    clock.advance(14.0)
    rolled = monitor.get_activity()
    assert rolled.key_events_count == 21
    assert rolled.mean_iki_ms == pytest.approx(200.0)
    assert rolled.iki_std_ms == pytest.approx(50.0)
    assert rolled.pause_duration_sec == pytest.approx(14.0)
    assert monitor.get_burst_summary().burst_count == 1
    assert monitor.get_burst_summary().active_burst is False


def test_inactivity_tracking_and_window_expiry(
    clock: FakeClock, fake_listener_factory: type[FakeListener]
) -> None:
    monitor = _make_monitor(window_sec=30.0)
    monitor.set_consent(True)
    assert monitor.start() == SensorStatus.ACTIVE
    listener = fake_listener_factory.instances[0]

    for idx in range(4):
        if idx > 0:
            clock.advance(0.25)
        listener.emit_press("a")

    # Moderate inactivity (still within 30s window).
    clock.advance(10.0)
    mid_idle = monitor.get_activity()
    assert mid_idle.status == SensorStatus.ACTIVE
    assert mid_idle.key_events_count == 4
    assert mid_idle.pause_duration_sec == pytest.approx(10.0)
    assert monitor.get_burst_summary().active_burst is False

    # Prolonged inactivity beyond 30s window: rolling counts clear, pause keeps growing.
    clock.advance(35.0)
    long_idle = monitor.get_activity()
    assert long_idle.status == SensorStatus.ACTIVE
    assert long_idle.key_events_count == 0
    assert long_idle.active_typing_sec == 0.0
    assert long_idle.typing_rate_keys_per_min == 0.0
    assert long_idle.mean_iki_ms is None
    assert long_idle.iki_std_ms is None
    assert long_idle.pause_duration_sec == pytest.approx(45.0)


@pytest.mark.parametrize(
    ("exc", "expected_status"),
    [
        (PermissionError("Input monitoring denied"), SensorStatus.PERMISSION_DENIED),
        (OSError(errno.EACCES, "Permission denied"), SensorStatus.PERMISSION_DENIED),
        (
            RuntimeError("macOS accessibility permission not granted"),
            SensorStatus.PERMISSION_DENIED,
        ),
        (OSError(errno.ENODEV, "No keyboard backend"), SensorStatus.UNAVAILABLE),
        (ImportError("pynput backend unavailable"), SensorStatus.UNAVAILABLE),
        (RuntimeError("Unexpected hook init failure"), SensorStatus.ERROR),
    ],
)
def test_permission_and_startup_errors_handled_gracefully(
    monkeypatch: pytest.MonkeyPatch,
    clock: FakeClock,
    exc: BaseException,
    expected_status: SensorStatus,
) -> None:
    def _failing_factory(on_press: Any) -> FakeListener:
        listener = FakeListener(on_press=on_press)
        listener.start_error = exc
        return listener

    monkeypatch.setattr(typing_monitor_module, "_create_pynput_listener", _failing_factory)

    monitor = _make_monitor()
    monitor.set_consent(True)
    status = monitor.start()
    assert status == expected_status
    assert monitor.get_status() == expected_status

    activity = monitor.get_activity()
    assert activity.consent_granted is True
    assert activity.status == expected_status
    assert activity.key_events_count is None
    assert activity.confidence == 0.0


def test_unexpected_listener_shutdown_and_teardown_exceptions(
    clock: FakeClock, fake_listener_factory: type[FakeListener]
) -> None:
    monitor = _make_monitor()
    monitor.set_consent(True)
    assert monitor.start() == SensorStatus.ACTIVE
    listener = fake_listener_factory.instances[0]

    listener.emit_press("a")
    clock.advance(0.2)
    listener.emit_press("b")

    # Simulate unexpected OS thread termination without stop() being called.
    listener.simulate_crash()
    assert monitor.get_status() == SensorStatus.ERROR

    activity = monitor.get_activity()
    assert activity.status == SensorStatus.ERROR
    assert activity.key_events_count is None
    assert activity.mean_iki_ms is None
    assert activity.confidence == 0.0

    # Recovery via start() creates a fresh listener cleanly.
    assert monitor.start() == SensorStatus.ACTIVE
    recovered_listener = fake_listener_factory.instances[1]
    recovered_listener.stop_error = RuntimeError("stop failed")
    recovered_listener.join_error = RuntimeError("join failed")

    # stop() must be idempotent and never raise even if listener stop/join fail.
    monitor.stop()
    monitor.stop()
    assert monitor.get_status() == SensorStatus.DISABLED


def test_missing_data_and_input_validation(
    clock: FakeClock, fake_listener_factory: type[FakeListener]
) -> None:
    with pytest.raises(TypeError):
        TypingMonitor("bad", PrivacyConfig())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TypingMonitor(AnalysisWindowConfig(), "bad")  # type: ignore[arg-type]

    monitor = _make_monitor()
    with pytest.raises(TypeError):
        monitor.set_consent("yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timezone-aware"):
        monitor.get_activity(now=datetime(2026, 12, 16, 12, 0, 0))
    with pytest.raises(TypeError):
        monitor.get_activity(now="2026-12-16")  # type: ignore[arg-type]

    # Non-UTC aware datetime normalizes cleanly to UTC.
    ist = timezone(timedelta(hours=5, minutes=30))
    aware_ist = datetime(2026, 12, 16, 17, 30, 0, tzinfo=ist)
    norm_activity = monitor.get_activity(now=aware_ist)
    assert norm_activity.timestamp == datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)

    monitor.set_consent(True)
    assert monitor.start() == SensorStatus.ACTIVE
    listener = fake_listener_factory.instances[0]

    # Single keystroke: no IKI can be calculated -> None.
    listener.emit_press("a")
    one_key = monitor.get_activity()
    assert one_key.key_events_count == 1
    assert one_key.mean_iki_ms is None
    assert one_key.iki_std_ms is None

    # Second keystroke after > burst_gap_sec: still no intra-burst IKI -> None.
    clock.advance(5.0)
    listener.emit_press("b")
    two_sparse = monitor.get_activity()
    assert two_sparse.key_events_count == 2
    assert two_sparse.mean_iki_ms is None
    assert two_sparse.iki_std_ms is None


def test_privacy_key_content_blindness_and_thread_safety(
    clock: FakeClock,
    fake_listener_factory: type[FakeListener],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    monitor = _make_monitor()
    monitor.set_consent(True)
    assert monitor.start() == SensorStatus.ACTIVE
    listener = fake_listener_factory.instances[0]

    # StrictBlindKey raises AssertionError if .char, .vk, .name, str(), or repr() is touched.
    for idx in range(6):
        if idx > 0:
            clock.advance(0.1)
        listener.emit_press(StrictBlindKey())

    # Also ensure ordinary sensitive strings never appear in memory summaries or logs.
    sensitive_inputs = ["Password123!", "TopSecretToken", "ZebraKey42"]
    for secret in sensitive_inputs:
        clock.advance(0.1)
        listener.emit_press(secret)

    activity = monitor.get_activity()
    assert activity.key_events_count == 9
    serialized_values = " ".join(str(value) for value in activity.__dict__.values())
    for secret in sensitive_inputs:
        assert secret not in serialized_values
        assert secret not in caplog.text

    # Verify concurrent callbacks and reads remain thread-safe.
    errors: list[BaseException] = []

    def _emit_worker() -> None:
        try:
            for _ in range(50):
                listener.emit_press(StrictBlindKey())
        except BaseException as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    def _read_worker() -> None:
        try:
            for _ in range(50):
                snap = monitor.get_activity()
                assert isinstance(snap, TypingActivity)
        except BaseException as exc:  # pragma: no cover - captured for assertion
            errors.append(exc)

    threads = [
        threading.Thread(target=_emit_worker),
        threading.Thread(target=_read_worker),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)

    assert not errors
    monitor.stop()
