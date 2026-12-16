"""Privacy-preserving, consent-gated keyboard activity monitor for BlinkFlow.

Observes only aggregate timing metrics (event counts, inter-keystroke intervals,
active typing duration, typing bursts, and keyboard inactivity duration) via
``pynput.keyboard.Listener``. Key characters, key codes, key names, and text
buffers are never inspected, stored, or logged.

Typing inactivity does not prove user availability or idleness.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import logging
import math
import threading
from typing import Any

from blinkflow.config import AnalysisWindowConfig, PrivacyConfig
from blinkflow.models import SensorStatus, TypingActivity, utc_now

logger = logging.getLogger(__name__)

DEFAULT_BURST_GAP_SEC: float = 2.0
DEFAULT_MIN_BURST_EVENTS: int = 2
DEFAULT_SINGLE_KEY_ACTIVE_SEC: float = 0.2
DEFAULT_STOP_JOIN_TIMEOUT_SEC: float = 1.0


def _normalize_utc_now(now: datetime | None) -> datetime:
    """Validate an optional timestamp and normalize it to timezone-aware UTC."""
    if now is None:
        return utc_now()
    if not isinstance(now, datetime):
        raise TypeError("now must be a datetime instance or None.")
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware (UTC).")
    if now.tzinfo != timezone.utc:
        return now.astimezone(timezone.utc)
    return now


@dataclass(frozen=True)
class TypingBurstMetrics:
    """Aggregate, key-content-free typing burst summary for the rolling window."""

    timestamp: datetime
    burst_count: int = 0
    active_burst: bool = False
    current_burst_events: int = 0
    current_burst_duration_sec: float = 0.0
    total_burst_duration_sec: float = 0.0


@dataclass
class _WindowBucket:
    """Fixed-resolution numerical summary bucket inside the rolling window."""

    bucket_id: int
    event_count: int = 0
    iki_count: int = 0
    iki_mean_ms: float = 0.0
    iki_m2_ms2: float = 0.0
    active_sec: float = 0.0
    burst_count: int = 0


def _classify_listener_error(exc: BaseException) -> SensorStatus:
    """Map a pynput listener startup or OS hook exception to a SensorStatus."""
    if isinstance(exc, PermissionError):
        return SensorStatus.PERMISSION_DENIED
    if isinstance(exc, OSError):
        if exc.errno in (errno.EACCES, errno.EPERM):
            return SensorStatus.PERMISSION_DENIED
        return SensorStatus.UNAVAILABLE
    if isinstance(exc, ImportError):
        return SensorStatus.UNAVAILABLE

    message = str(exc).lower()
    if any(
        token in message
        for token in ("permission", "access denied", "accessibility", "trusted", "not permitted")
    ):
        return SensorStatus.PERMISSION_DENIED
    if any(
        token in message
        for token in ("display", "unavailable", "not supported", "no backend", "x11")
    ):
        return SensorStatus.UNAVAILABLE
    return SensorStatus.ERROR


def _create_pynput_listener(on_press: Any) -> Any:
    """Instantiate a pynput keyboard listener lazily."""
    from pynput import keyboard as pynput_keyboard

    return pynput_keyboard.Listener(on_press=on_press)


class TypingMonitor:
    """Opt-in, thread-safe keyboard cadence observer wrapping ``pynput``.

    Monitoring remains strictly disabled (``SensorStatus.NO_CONSENT``) until
    ``set_consent(True)`` is explicitly called. Event callbacks discard key
    identities immediately and retain only rolling numerical summaries.
    """

    def __init__(
        self,
        window_config: AnalysisWindowConfig,
        privacy_config: PrivacyConfig,
    ) -> None:
        """Initialize the typing monitor with validated configuration objects."""
        if not isinstance(window_config, AnalysisWindowConfig):
            raise TypeError("window_config must be an AnalysisWindowConfig instance.")
        if not isinstance(privacy_config, PrivacyConfig):
            raise TypeError("privacy_config must be a PrivacyConfig instance.")

        self._window_config = window_config
        self._privacy_config = privacy_config
        self._burst_gap_sec = DEFAULT_BURST_GAP_SEC
        self._min_burst_events = DEFAULT_MIN_BURST_EVENTS
        self._bucket_ms = max(
            10,
            min(100, int(round(window_config.typing_window_sec * 1000.0 / 20.0))),
        )

        self._lock = threading.Lock()
        self._consent_granted: bool = False
        self._status: SensorStatus = SensorStatus.NO_CONSENT
        self._paused: bool = False
        self._listener: Any | None = None

        self._epoch_origin: datetime | None = None
        self._monitoring_started_ts: datetime | None = None
        self._last_event_ts: datetime | None = None
        self._current_burst_start_ts: datetime | None = None
        self._current_burst_last_ts: datetime | None = None
        self._current_burst_events: int = 0
        self._buckets: deque[_WindowBucket] = deque()

        self._latest_activity: TypingActivity = TypingActivity(
            timestamp=utc_now(),
            consent_granted=False,
            status=SensorStatus.NO_CONSENT,
            confidence=0.0,
        )

    def set_consent(self, granted: bool) -> SensorStatus:
        """Grant or revoke explicit keyboard monitoring consent.

        Revoking consent immediately stops any active ``pynput`` listener and
        clears all transient timing summaries from memory.
        """
        if not isinstance(granted, bool):
            raise TypeError("granted must be a bool.")

        with self._lock:
            now = utc_now()
            if not granted:
                self._consent_granted = False
                self._paused = False
                self._stop_listener_locked()
                self._clear_metrics_locked()
                self._status = SensorStatus.NO_CONSENT
                self._latest_activity = self._build_unavailable_activity_locked(now)
                return self._status

            self._consent_granted = True
            self._refresh_listener_health_locked()
            if self._listener is not None and self._status == SensorStatus.ACTIVE:
                return SensorStatus.ACTIVE
            if self._paused and self._listener is not None:
                self._status = SensorStatus.PAUSED
                return SensorStatus.PAUSED
            self._status = SensorStatus.DISABLED
            self._latest_activity = self._build_unavailable_activity_locked(now)
            return self._status

    def start(self) -> SensorStatus:
        """Start keyboard timing capture if explicit user consent has been granted."""
        with self._lock:
            now = utc_now()
            if not self._has_consent_locked():
                self._status = SensorStatus.NO_CONSENT
                self._latest_activity = self._build_unavailable_activity_locked(now)
                return self._status

            self._refresh_listener_health_locked()
            if self._listener is not None and self._status == SensorStatus.ACTIVE:
                return SensorStatus.ACTIVE

            if self._listener is not None and self._paused:
                self._paused = False
                self._status = SensorStatus.ACTIVE
                return SensorStatus.ACTIVE

            # Ensure no stale listener remains before creating a fresh instance.
            self._stop_listener_locked()
            self._clear_metrics_locked()

            try:
                listener = _create_pynput_listener(on_press=self._on_key_press)
                listener.start()
                if hasattr(listener, "wait") and callable(listener.wait):
                    listener.wait()
            except Exception as exc:
                logger.warning("Unable to start keyboard timing listener: %s", type(exc).__name__)
                self._listener = None
                self._paused = False
                self._clear_metrics_locked()
                self._status = _classify_listener_error(exc)
                self._latest_activity = self._build_unavailable_activity_locked(now)
                return self._status

            if not self._is_listener_alive(listener):
                logger.warning("Keyboard timing listener exited immediately after startup.")
                self._listener = None
                self._paused = False
                self._clear_metrics_locked()
                self._status = SensorStatus.ERROR
                self._latest_activity = self._build_unavailable_activity_locked(now)
                return self._status

            self._listener = listener
            self._paused = False
            self._epoch_origin = now
            self._monitoring_started_ts = now
            self._status = SensorStatus.ACTIVE
            self._latest_activity = self._build_active_activity_locked(now)
            return self._status

    def start_monitoring(self) -> SensorStatus:
        """Start keyboard timing capture (alias for ``start()``)."""
        return self.start()

    def stop(self) -> None:
        """Stop the keyboard listener, join safely, and clear transient buffers."""
        with self._lock:
            now = utc_now()
            self._paused = False
            self._stop_listener_locked()
            self._clear_metrics_locked()
            self._status = (
                SensorStatus.DISABLED
                if self._has_consent_locked()
                else SensorStatus.NO_CONSENT
            )
            self._latest_activity = self._build_unavailable_activity_locked(now)

    def stop_monitoring(self) -> None:
        """Stop keyboard timing capture (alias for ``stop()``)."""
        self.stop()

    def pause(self) -> SensorStatus:
        """Pause recording keystroke timing without revoking consent."""
        with self._lock:
            now = utc_now()
            if not self._has_consent_locked():
                self._status = SensorStatus.NO_CONSENT
                self._latest_activity = self._build_unavailable_activity_locked(now)
                return self._status

            self._refresh_listener_health_locked()
            if self._status in (
                SensorStatus.PERMISSION_DENIED,
                SensorStatus.UNAVAILABLE,
                SensorStatus.ERROR,
            ):
                return self._status

            self._paused = True
            self._status = SensorStatus.PAUSED
            self._latest_activity = self._build_unavailable_activity_locked(now)
            return self._status

    def resume(self) -> SensorStatus:
        """Resume recording keystroke timing if consent remains active."""
        with self._lock:
            now = utc_now()
            if not self._has_consent_locked():
                self._status = SensorStatus.NO_CONSENT
                self._latest_activity = self._build_unavailable_activity_locked(now)
                return self._status

            self._refresh_listener_health_locked()
            if self._listener is not None and self._status in (
                SensorStatus.PAUSED,
                SensorStatus.ACTIVE,
            ):
                self._paused = False
                self._status = SensorStatus.ACTIVE
                if self._monitoring_started_ts is None:
                    self._monitoring_started_ts = now
                self._latest_activity = self._build_active_activity_locked(now)
                return self._status

        return self.start()

    def get_status(self) -> SensorStatus:
        """Return the current operational ``SensorStatus``."""
        with self._lock:
            self._refresh_listener_health_locked()
            return self._status

    def get_activity(self, now: datetime | None = None) -> TypingActivity:
        """Compute and return the latest ``TypingActivity`` for the rolling window."""
        resolved_now = _normalize_utc_now(now)
        with self._lock:
            self._refresh_listener_health_locked()
            if not self._has_consent_locked():
                self._status = SensorStatus.NO_CONSENT
                self._latest_activity = self._build_unavailable_activity_locked(resolved_now)
                return self._latest_activity

            if self._status != SensorStatus.ACTIVE:
                self._latest_activity = self._build_unavailable_activity_locked(resolved_now)
                return self._latest_activity

            self._latest_activity = self._build_active_activity_locked(resolved_now)
            return self._latest_activity

    def get_latest_activity(self) -> TypingActivity:
        """Return the latest ``TypingActivity`` snapshot."""
        return self.get_activity()

    @property
    def latest_activity(self) -> TypingActivity:
        """Latest ``TypingActivity`` snapshot."""
        return self.get_activity()

    def get_burst_summary(self, now: datetime | None = None) -> TypingBurstMetrics:
        """Return key-content-free typing burst metrics for the active window."""
        resolved_now = _normalize_utc_now(now)
        with self._lock:
            self._refresh_listener_health_locked()
            if not self._has_consent_locked() or self._status != SensorStatus.ACTIVE:
                return TypingBurstMetrics(timestamp=resolved_now)

            self._prune_expired_buckets_locked(resolved_now)
            window_sec = self._window_config.typing_window_sec
            burst_count = sum(bucket.burst_count for bucket in self._buckets)
            total_burst_duration_sec = min(
                window_sec,
                sum(bucket.active_sec for bucket in self._buckets),
            )

            active_burst = False
            current_events = 0
            current_duration_sec = 0.0
            if (
                self._current_burst_last_ts is not None
                and self._current_burst_start_ts is not None
            ):
                gap_sec = max(
                    0.0,
                    (resolved_now - self._current_burst_last_ts).total_seconds(),
                )
                if gap_sec <= self._burst_gap_sec:
                    current_events = self._current_burst_events
                    active_burst = current_events >= self._min_burst_events
                    if active_burst:
                        current_duration_sec = max(
                            0.0,
                            (
                                self._current_burst_last_ts - self._current_burst_start_ts
                            ).total_seconds(),
                        )

            return TypingBurstMetrics(
                timestamp=resolved_now,
                burst_count=burst_count,
                active_burst=active_burst,
                current_burst_events=current_events,
                current_burst_duration_sec=current_duration_sec,
                total_burst_duration_sec=total_burst_duration_sec,
            )

    def _on_key_press(self, _key: Any = None) -> None:
        """Pynput key-press hook: discards key identity and timestamps the event."""
        self._record_event_timestamp(utc_now())

    def _record_event_timestamp(self, event_ts: datetime) -> bool:
        """Update rolling numerical summaries from a single key-event timestamp."""
        with self._lock:
            if (
                not self._has_consent_locked()
                or self._paused
                or self._status != SensorStatus.ACTIVE
            ):
                return False

            if self._epoch_origin is None:
                self._epoch_origin = event_ts
            if self._monitoring_started_ts is None:
                self._monitoring_started_ts = event_ts

            self._prune_expired_buckets_locked(event_ts)

            bucket_id = self._bucket_id_for_ts_locked(event_ts)
            bucket = self._get_or_create_bucket_locked(bucket_id)
            bucket.event_count += 1

            window_sec = self._window_config.typing_window_sec
            single_key_quantum = min(DEFAULT_SINGLE_KEY_ACTIVE_SEC, window_sec)

            if self._last_event_ts is not None:
                dt_sec = max(0.0, (event_ts - self._last_event_ts).total_seconds())
                if dt_sec <= self._burst_gap_sec:
                    iki_ms = dt_sec * 1000.0
                    bucket.iki_count += 1
                    delta = iki_ms - bucket.iki_mean_ms
                    bucket.iki_mean_ms += delta / bucket.iki_count
                    delta2 = iki_ms - bucket.iki_mean_ms
                    bucket.iki_m2_ms2 += delta * delta2

                    bucket.active_sec += dt_sec
                    self._current_burst_events += 1
                    self._current_burst_last_ts = event_ts
                    if self._current_burst_events == self._min_burst_events:
                        bucket.burst_count += 1
                else:
                    self._current_burst_start_ts = event_ts
                    self._current_burst_last_ts = event_ts
                    self._current_burst_events = 1
                    bucket.active_sec += single_key_quantum
            else:
                self._current_burst_start_ts = event_ts
                self._current_burst_last_ts = event_ts
                self._current_burst_events = 1
                bucket.active_sec += single_key_quantum

            if self._last_event_ts is None or event_ts >= self._last_event_ts:
                self._last_event_ts = event_ts
            return True

    def _has_consent_locked(self) -> bool:
        """Check whether explicit consent requirements are satisfied."""
        if self._privacy_config.require_explicit_typing_consent:
            return self._consent_granted
        return self._consent_granted

    def _stop_listener_locked(self) -> None:
        """Stop and join any attached listener cleanly without raising."""
        listener = self._listener
        self._listener = None
        if listener is None:
            return

        try:
            if hasattr(listener, "stop") and callable(listener.stop):
                listener.stop()
        except Exception as exc:
            logger.debug("Ignored exception while stopping listener: %s", type(exc).__name__)

        try:
            if (
                hasattr(listener, "join")
                and callable(listener.join)
                and listener is not threading.current_thread()
            ):
                listener.join(timeout=DEFAULT_STOP_JOIN_TIMEOUT_SEC)
        except Exception as exc:
            logger.debug("Ignored exception while joining listener: %s", type(exc).__name__)

    def _clear_metrics_locked(self) -> None:
        """Erase all transient timing summaries and ephemeral timestamps."""
        self._epoch_origin = None
        self._monitoring_started_ts = None
        self._last_event_ts = None
        self._current_burst_start_ts = None
        self._current_burst_last_ts = None
        self._current_burst_events = 0
        self._buckets.clear()

    def _refresh_listener_health_locked(self) -> None:
        """Detect unexpected listener shutdown while monitoring is active."""
        if self._listener is None:
            return
        if self._status not in (SensorStatus.ACTIVE, SensorStatus.PAUSED):
            return
        if not self._is_listener_alive(self._listener):
            logger.warning("Keyboard timing listener shut down unexpectedly.")
            self._listener = None
            self._paused = False
            self._clear_metrics_locked()
            self._status = SensorStatus.ERROR

    @staticmethod
    def _is_listener_alive(listener: Any) -> bool:
        """Check whether a listener thread is still alive and running."""
        if hasattr(listener, "is_alive") and callable(listener.is_alive):
            if not bool(listener.is_alive()):
                return False
        if hasattr(listener, "running") and listener.running is False:
            return False
        return True

    def _bucket_id_for_ts_locked(self, ts: datetime) -> int:
        """Map a UTC timestamp to an integer bucket index."""
        assert self._epoch_origin is not None
        offset_ms = int(round((ts - self._epoch_origin).total_seconds() * 1000.0))
        return offset_ms // self._bucket_ms

    def _get_or_create_bucket_locked(self, bucket_id: int) -> _WindowBucket:
        """Return the bucket for ``bucket_id``, creating it if needed."""
        if self._buckets and self._buckets[-1].bucket_id == bucket_id:
            return self._buckets[-1]
        if not self._buckets or bucket_id > self._buckets[-1].bucket_id:
            bucket = _WindowBucket(bucket_id=bucket_id)
            self._buckets.append(bucket)
            return bucket

        for existing in self._buckets:
            if existing.bucket_id == bucket_id:
                return existing

        bucket = _WindowBucket(bucket_id=bucket_id)
        self._buckets.append(bucket)
        ordered = sorted(self._buckets, key=lambda item: item.bucket_id)
        self._buckets = deque(ordered)
        return bucket

    def _prune_expired_buckets_locked(self, now: datetime) -> None:
        """Drop buckets that have completely aged out of the rolling window."""
        if self._epoch_origin is None:
            return
        window_ms = int(round(self._window_config.typing_window_sec * 1000.0))
        now_ms = int(round((now - self._epoch_origin).total_seconds() * 1000.0))
        cutoff_ms = now_ms - window_ms
        while self._buckets and (self._buckets[0].bucket_id + 1) * self._bucket_ms <= cutoff_ms:
            self._buckets.popleft()

    def _build_unavailable_activity_locked(self, now: datetime) -> TypingActivity:
        """Build a TypingActivity with None measurements for inactive/error states."""
        return TypingActivity(
            timestamp=now,
            consent_granted=self._consent_granted,
            status=self._status,
            confidence=0.0,
        )

    def _build_active_activity_locked(self, now: datetime) -> TypingActivity:
        """Aggregate current rolling-window metrics into an immutable TypingActivity."""
        self._prune_expired_buckets_locked(now)
        window_sec = self._window_config.typing_window_sec

        key_events_count = sum(bucket.event_count for bucket in self._buckets)
        active_typing_sec = min(
            window_sec,
            sum(bucket.active_sec for bucket in self._buckets),
        )
        typing_rate_keys_per_min = (key_events_count / window_sec) * 60.0

        total_iki_count = 0
        total_iki_mean_ms = 0.0
        total_iki_m2_ms2 = 0.0
        for bucket in self._buckets:
            if bucket.iki_count == 0:
                continue
            if total_iki_count == 0:
                total_iki_count = bucket.iki_count
                total_iki_mean_ms = bucket.iki_mean_ms
                total_iki_m2_ms2 = bucket.iki_m2_ms2
            else:
                combined_count = total_iki_count + bucket.iki_count
                delta = bucket.iki_mean_ms - total_iki_mean_ms
                total_iki_mean_ms = total_iki_mean_ms + delta * (
                    bucket.iki_count / combined_count
                )
                total_iki_m2_ms2 = (
                    total_iki_m2_ms2
                    + bucket.iki_m2_ms2
                    + (delta * delta) * (total_iki_count * bucket.iki_count / combined_count)
                )
                total_iki_count = combined_count

        mean_iki_ms: float | None = None
        iki_std_ms: float | None = None
        if total_iki_count > 0:
            mean_iki_ms = total_iki_mean_ms
            iki_std_ms = math.sqrt(max(0.0, total_iki_m2_ms2 / total_iki_count))

        pause_duration_sec: float | None = None
        if self._last_event_ts is not None:
            pause_duration_sec = max(0.0, (now - self._last_event_ts).total_seconds())
        elif self._monitoring_started_ts is not None:
            pause_duration_sec = max(
                0.0, (now - self._monitoring_started_ts).total_seconds()
            )

        confidence = self._compute_confidence_locked(
            now=now,
            key_events_count=key_events_count,
            iki_count=total_iki_count,
            window_sec=window_sec,
        )

        return TypingActivity(
            timestamp=now,
            consent_granted=True,
            status=SensorStatus.ACTIVE,
            window_duration_sec=window_sec,
            key_events_count=key_events_count,
            active_typing_sec=active_typing_sec,
            mean_iki_ms=mean_iki_ms,
            iki_std_ms=iki_std_ms,
            typing_rate_keys_per_min=typing_rate_keys_per_min,
            pause_duration_sec=pause_duration_sec,
            confidence=confidence,
        )

    def _compute_confidence_locked(
        self,
        *,
        now: datetime,
        key_events_count: int,
        iki_count: int,
        window_sec: float,
    ) -> float:
        """Estimate observation confidence in [0.0, 1.0] from active coverage and samples."""
        if iki_count >= 1:
            return min(1.0, 0.6 + 0.4 * min(1.0, iki_count / 20.0))
        if key_events_count == 1:
            return 0.45
        if self._monitoring_started_ts is not None:
            elapsed = max(0.0, (now - self._monitoring_started_ts).total_seconds())
            coverage = min(1.0, elapsed / window_sec)
            return min(0.5, 0.3 + 0.2 * coverage)
        return 0.3


__all__ = [
    "DEFAULT_BURST_GAP_SEC",
    "DEFAULT_MIN_BURST_EVENTS",
    "TypingBurstMetrics",
    "TypingMonitor",
]
