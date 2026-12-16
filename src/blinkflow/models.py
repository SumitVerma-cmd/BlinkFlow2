"""Shared domain models and data structures for BlinkFlow.

All shared contracts are immutable dataclasses using timezone-aware UTC
timestamps, explicit ``None`` for unavailable measurements (never ``0``),
explicit measurement confidence in ``[0.0, 1.0]``, and enums for decision and
status states.

Any modification to these shared contracts requires explicit approval from
Person 3 (Application and Integration Engineer) and an accompanying update to
``docs/INTERFACES.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import math


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _validate_utc_datetime(value: datetime, field_name: str) -> datetime:
    """Ensure a datetime is timezone-aware and normalize it to UTC."""
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime instance.")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC).")
    if value.tzinfo != timezone.utc:
        return value.astimezone(timezone.utc)
    return value


def _validate_finite_float(
    value: float | None,
    field_name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> None:
    """Validate an optional or required float for finiteness and numeric bounds."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number or None.")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite (got {value!r}).")
    if strictly_positive and value <= 0.0:
        raise ValueError(f"{field_name} must be > 0 (got {value}).")
    if min_value is not None and value < min_value:
        raise ValueError(f"{field_name} must be >= {min_value} (got {value}).")
    if max_value is not None and value > max_value:
        raise ValueError(f"{field_name} must be <= {max_value} (got {value}).")


def _validate_int(
    value: int | None,
    field_name: str,
    *,
    min_value: int | None = None,
    strictly_positive: bool = False,
) -> None:
    """Validate an optional or required integer."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer or None.")
    if strictly_positive and value <= 0:
        raise ValueError(f"{field_name} must be > 0 (got {value}).")
    if min_value is not None and value < min_value:
        raise ValueError(f"{field_name} must be >= {min_value} (got {value}).")


def _validate_non_empty_str(value: str, field_name: str) -> str:
    """Validate that a required string identifier is non-empty after stripping."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string.")
    return stripped


class SensorStatus(str, Enum):
    """Operational availability and capture status for a local sensor."""

    ACTIVE = "active"
    PAUSED = "paused"
    DISABLED = "disabled"
    NO_CONSENT = "no_consent"
    FACE_NOT_DETECTED = "face_not_detected"
    OCCLUDED = "occluded"
    UNAVAILABLE = "unavailable"
    PERMISSION_DENIED = "permission_denied"
    DEVICE_BUSY = "device_busy"
    ERROR = "error"


class CalibrationStatus(str, Enum):
    """Calibration readiness state for a personal wellness baseline."""

    UNINITIALIZED = "uninitialized"
    CALIBRATING = "calibrating"
    CALIBRATED = "calibrated"
    STALE = "stale"


class BehaviouralState(str, Enum):
    """Non-diagnostic behavioural wellness state derived from local signals."""

    INSUFFICIENT_DATA = "insufficient_data"
    TYPICAL = "typical"
    ELEVATED_FOCUS_LOAD = "elevated_focus_load"
    LOW_BLINK_TREND = "low_blink_trend"
    POSTURE_DRIFT = "posture_drift"
    PROLONGED_SESSION = "prolonged_session"


class BreakUrgency(str, Enum):
    """Recommendation urgency state produced by the break scheduler."""

    NONE = "none"
    ADVISORY = "advisory"
    RECOMMENDED = "recommended"
    SNOOZED = "snoozed"
    IN_BREAK = "in_break"


class BreakAction(str, Enum):
    """User interaction state associated with a break prompt."""

    PENDING = "pending"
    ACCEPTED = "accepted"
    SNOOZED = "snoozed"
    DISMISSED = "dismissed"
    COMPLETED = "completed"
    EXPIRED = "expired"


class SessionStatus(str, Enum):
    """Lifecycle state of a BlinkFlow monitoring session."""

    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    DEGRADED = "degraded"
    PAUSED = "paused"
    STOPPING = "stopping"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass(frozen=True)
class EyeActivity:
    """In-memory eye-opening and blink measurements for a single observation point.

    Unavailable measurements must be ``None`` and must never be represented as ``0``.
    Blink counts and rates are non-clinical wellness indicators only.
    """

    timestamp: datetime
    status: SensorStatus = SensorStatus.UNAVAILABLE
    ear_left: float | None = None
    ear_right: float | None = None
    ear_mean: float | None = None
    blink_detected: bool | None = None
    blink_count: int | None = None
    blink_rate_per_min: float | None = None
    mean_blink_duration_ms: float | None = None
    perclos: float | None = None
    confidence: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "timestamp", _validate_utc_datetime(self.timestamp, "timestamp")
        )
        if not isinstance(self.status, SensorStatus):
            raise TypeError("status must be a SensorStatus enum.")
        _validate_finite_float(self.ear_left, "ear_left", min_value=0.0, max_value=1.0)
        _validate_finite_float(self.ear_right, "ear_right", min_value=0.0, max_value=1.0)
        _validate_finite_float(self.ear_mean, "ear_mean", min_value=0.0, max_value=1.0)
        if self.blink_detected is not None and not isinstance(self.blink_detected, bool):
            raise TypeError("blink_detected must be a bool or None.")
        _validate_int(self.blink_count, "blink_count", min_value=0)
        _validate_finite_float(
            self.blink_rate_per_min, "blink_rate_per_min", min_value=0.0
        )
        _validate_finite_float(
            self.mean_blink_duration_ms, "mean_blink_duration_ms", min_value=0.0
        )
        _validate_finite_float(self.perclos, "perclos", min_value=0.0, max_value=1.0)
        _validate_finite_float(
            self.confidence, "confidence", min_value=0.0, max_value=1.0
        )


@dataclass(frozen=True)
class HeadPose:
    """Approximate head orientation indicators in degrees.

    Represents approximate head orientation relative to the camera only; this is
    not a direct measurement of physiological neck fatigue. Unavailable angles
    must remain ``None``.
    """

    timestamp: datetime
    status: SensorStatus = SensorStatus.UNAVAILABLE
    pitch_deg: float | None = None
    yaw_deg: float | None = None
    roll_deg: float | None = None
    posture_deviation_deg: float | None = None
    confidence: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "timestamp", _validate_utc_datetime(self.timestamp, "timestamp")
        )
        if not isinstance(self.status, SensorStatus):
            raise TypeError("status must be a SensorStatus enum.")
        _validate_finite_float(
            self.pitch_deg, "pitch_deg", min_value=-180.0, max_value=180.0
        )
        _validate_finite_float(
            self.yaw_deg, "yaw_deg", min_value=-180.0, max_value=180.0
        )
        _validate_finite_float(
            self.roll_deg, "roll_deg", min_value=-180.0, max_value=180.0
        )
        _validate_finite_float(
            self.posture_deviation_deg,
            "posture_deviation_deg",
            min_value=0.0,
            max_value=180.0,
        )
        _validate_finite_float(
            self.confidence, "confidence", min_value=0.0, max_value=1.0
        )


@dataclass(frozen=True)
class TypingActivity:
    """Privacy-preserving typing cadence and timing summary.

    Stores only aggregate timing statistics when explicit user consent has been
    granted. Never contains typed characters, key names, or text content.
    Typing inactivity does not prove user availability or idleness.
    """

    timestamp: datetime
    consent_granted: bool = False
    status: SensorStatus = SensorStatus.NO_CONSENT
    window_duration_sec: float | None = None
    key_events_count: int | None = None
    active_typing_sec: float | None = None
    mean_iki_ms: float | None = None
    iki_std_ms: float | None = None
    typing_rate_keys_per_min: float | None = None
    pause_duration_sec: float | None = None
    confidence: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "timestamp", _validate_utc_datetime(self.timestamp, "timestamp")
        )
        if not isinstance(self.consent_granted, bool):
            raise TypeError("consent_granted must be a bool.")
        if not isinstance(self.status, SensorStatus):
            raise TypeError("status must be a SensorStatus enum.")
        _validate_finite_float(
            self.window_duration_sec,
            "window_duration_sec",
            strictly_positive=True,
        )
        _validate_int(self.key_events_count, "key_events_count", min_value=0)
        _validate_finite_float(
            self.active_typing_sec, "active_typing_sec", min_value=0.0
        )
        _validate_finite_float(self.mean_iki_ms, "mean_iki_ms", min_value=0.0)
        _validate_finite_float(self.iki_std_ms, "iki_std_ms", min_value=0.0)
        _validate_finite_float(
            self.typing_rate_keys_per_min,
            "typing_rate_keys_per_min",
            min_value=0.0,
        )
        _validate_finite_float(
            self.pause_duration_sec, "pause_duration_sec", min_value=0.0
        )
        _validate_finite_float(
            self.confidence, "confidence", min_value=0.0, max_value=1.0
        )

        if not self.consent_granted:
            telemetry_fields = (
                self.window_duration_sec,
                self.key_events_count,
                self.active_typing_sec,
                self.mean_iki_ms,
                self.iki_std_ms,
                self.typing_rate_keys_per_min,
                self.pause_duration_sec,
            )
            if any(field is not None for field in telemetry_fields):
                raise ValueError(
                    "TypingActivity cannot hold typing measurements when "
                    "consent_granted is False."
                )
            if self.confidence != 0.0:
                raise ValueError(
                    "TypingActivity confidence must be 0.0 when consent_granted is False."
                )

        if (
            self.window_duration_sec is not None
            and self.active_typing_sec is not None
            and self.active_typing_sec > self.window_duration_sec
        ):
            raise ValueError(
                "active_typing_sec cannot exceed window_duration_sec."
            )


@dataclass(frozen=True)
class SensorSnapshot:
    """Synchronized multi-modal snapshot combining vision and typing summaries."""

    timestamp: datetime
    eye_activity: EyeActivity | None = None
    head_pose: HeadPose | None = None
    typing_activity: TypingActivity | None = None
    camera_status: SensorStatus = SensorStatus.UNAVAILABLE
    typing_status: SensorStatus = SensorStatus.NO_CONSENT
    confidence: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "timestamp", _validate_utc_datetime(self.timestamp, "timestamp")
        )
        if self.eye_activity is not None and not isinstance(
            self.eye_activity, EyeActivity
        ):
            raise TypeError("eye_activity must be an EyeActivity instance or None.")
        if self.head_pose is not None and not isinstance(self.head_pose, HeadPose):
            raise TypeError("head_pose must be a HeadPose instance or None.")
        if self.typing_activity is not None and not isinstance(
            self.typing_activity, TypingActivity
        ):
            raise TypeError("typing_activity must be a TypingActivity instance or None.")
        if not isinstance(self.camera_status, SensorStatus):
            raise TypeError("camera_status must be a SensorStatus enum.")
        if not isinstance(self.typing_status, SensorStatus):
            raise TypeError("typing_status must be a SensorStatus enum.")
        _validate_finite_float(
            self.confidence, "confidence", min_value=0.0, max_value=1.0
        )


@dataclass(frozen=True)
class PersonalBaseline:
    """Calibrated per-user reference baseline for observable screen-wellness signals."""

    baseline_id: str
    updated_at: datetime
    status: CalibrationStatus = CalibrationStatus.UNINITIALIZED
    sample_count: int = 0
    baseline_blink_rate_per_min: float | None = None
    baseline_ear: float | None = None
    baseline_head_pitch_deg: float | None = None
    baseline_head_yaw_deg: float | None = None
    baseline_head_roll_deg: float | None = None
    baseline_iki_ms: float | None = None
    confidence: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "baseline_id",
            _validate_non_empty_str(self.baseline_id, "baseline_id"),
        )
        object.__setattr__(
            self, "updated_at", _validate_utc_datetime(self.updated_at, "updated_at")
        )
        if not isinstance(self.status, CalibrationStatus):
            raise TypeError("status must be a CalibrationStatus enum.")
        _validate_int(self.sample_count, "sample_count", min_value=0)
        _validate_finite_float(
            self.baseline_blink_rate_per_min,
            "baseline_blink_rate_per_min",
            min_value=0.0,
        )
        _validate_finite_float(
            self.baseline_ear, "baseline_ear", min_value=0.0, max_value=1.0
        )
        _validate_finite_float(
            self.baseline_head_pitch_deg,
            "baseline_head_pitch_deg",
            min_value=-180.0,
            max_value=180.0,
        )
        _validate_finite_float(
            self.baseline_head_yaw_deg,
            "baseline_head_yaw_deg",
            min_value=-180.0,
            max_value=180.0,
        )
        _validate_finite_float(
            self.baseline_head_roll_deg,
            "baseline_head_roll_deg",
            min_value=-180.0,
            max_value=180.0,
        )
        _validate_finite_float(
            self.baseline_iki_ms, "baseline_iki_ms", min_value=0.0
        )
        _validate_finite_float(
            self.confidence, "confidence", min_value=0.0, max_value=1.0
        )


@dataclass(frozen=True)
class BehaviouralAnalysis:
    """Non-diagnostic behavioural assessment comparing live signals to baseline."""

    timestamp: datetime
    state: BehaviouralState = BehaviouralState.INSUFFICIENT_DATA
    focus_load_score: float | None = None
    blink_rate_ratio: float | None = None
    posture_drift_deg: float | None = None
    typing_cadence_ratio: float | None = None
    continuous_screen_sec: float = 0.0
    contributing_signals: tuple[str, ...] = ()
    confidence: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "timestamp", _validate_utc_datetime(self.timestamp, "timestamp")
        )
        if not isinstance(self.state, BehaviouralState):
            raise TypeError("state must be a BehaviouralState enum.")
        _validate_finite_float(
            self.focus_load_score,
            "focus_load_score",
            min_value=0.0,
            max_value=1.0,
        )
        _validate_finite_float(
            self.blink_rate_ratio, "blink_rate_ratio", min_value=0.0
        )
        _validate_finite_float(
            self.posture_drift_deg,
            "posture_drift_deg",
            min_value=0.0,
            max_value=180.0,
        )
        _validate_finite_float(
            self.typing_cadence_ratio, "typing_cadence_ratio", min_value=0.0
        )
        _validate_finite_float(
            self.continuous_screen_sec, "continuous_screen_sec", min_value=0.0
        )
        if not isinstance(self.contributing_signals, tuple) or not all(
            isinstance(signal, str) and signal.strip()
            for signal in self.contributing_signals
        ):
            raise TypeError(
                "contributing_signals must be a tuple of non-empty strings."
            )
        _validate_finite_float(
            self.confidence, "confidence", min_value=0.0, max_value=1.0
        )


@dataclass(frozen=True)
class BreakRecommendation:
    """Adaptive break recommendation produced by the intelligence scheduler."""

    timestamp: datetime
    urgency: BreakUrgency = BreakUrgency.NONE
    should_notify: bool = False
    recommended_break_sec: int | None = None
    reason_code: str | None = None
    message: str | None = None
    cooldown_remaining_sec: float = 0.0
    action_state: BreakAction = BreakAction.PENDING
    confidence: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "timestamp", _validate_utc_datetime(self.timestamp, "timestamp")
        )
        if not isinstance(self.urgency, BreakUrgency):
            raise TypeError("urgency must be a BreakUrgency enum.")
        if not isinstance(self.should_notify, bool):
            raise TypeError("should_notify must be a bool.")
        _validate_int(
            self.recommended_break_sec,
            "recommended_break_sec",
            strictly_positive=True,
        )
        if self.reason_code is not None:
            object.__setattr__(
                self,
                "reason_code",
                _validate_non_empty_str(self.reason_code, "reason_code"),
            )
        if self.message is not None:
            object.__setattr__(
                self,
                "message",
                _validate_non_empty_str(self.message, "message"),
            )
        _validate_finite_float(
            self.cooldown_remaining_sec, "cooldown_remaining_sec", min_value=0.0
        )
        if not isinstance(self.action_state, BreakAction):
            raise TypeError("action_state must be a BreakAction enum.")
        _validate_finite_float(
            self.confidence, "confidence", min_value=0.0, max_value=1.0
        )
        if self.should_notify and self.urgency == BreakUrgency.NONE:
            raise ValueError(
                "should_notify cannot be True when urgency is BreakUrgency.NONE."
            )


@dataclass(frozen=True)
class SessionSummary:
    """Aggregate numerical summary for a BlinkFlow monitoring session."""

    session_id: str
    started_at: datetime
    ended_at: datetime | None = None
    status: SessionStatus = SessionStatus.IDLE
    camera_enabled: bool = False
    typing_consent_enabled: bool = False
    total_duration_sec: float = 0.0
    active_monitoring_sec: float = 0.0
    mean_blink_rate_per_min: float | None = None
    mean_ear: float | None = None
    mean_posture_deviation_deg: float | None = None
    mean_iki_ms: float | None = None
    breaks_suggested: int = 0
    breaks_accepted: int = 0
    breaks_snoozed: int = 0
    breaks_dismissed: int = 0
    confidence: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "session_id",
            _validate_non_empty_str(self.session_id, "session_id"),
        )
        object.__setattr__(
            self, "started_at", _validate_utc_datetime(self.started_at, "started_at")
        )
        if self.ended_at is not None:
            normalized_end = _validate_utc_datetime(self.ended_at, "ended_at")
            if normalized_end < self.started_at:
                raise ValueError("ended_at cannot be earlier than started_at.")
            object.__setattr__(self, "ended_at", normalized_end)
        if not isinstance(self.status, SessionStatus):
            raise TypeError("status must be a SessionStatus enum.")
        if not isinstance(self.camera_enabled, bool):
            raise TypeError("camera_enabled must be a bool.")
        if not isinstance(self.typing_consent_enabled, bool):
            raise TypeError("typing_consent_enabled must be a bool.")
        _validate_finite_float(
            self.total_duration_sec, "total_duration_sec", min_value=0.0
        )
        _validate_finite_float(
            self.active_monitoring_sec, "active_monitoring_sec", min_value=0.0
        )
        if self.active_monitoring_sec > self.total_duration_sec:
            raise ValueError(
                "active_monitoring_sec cannot exceed total_duration_sec."
            )
        _validate_finite_float(
            self.mean_blink_rate_per_min,
            "mean_blink_rate_per_min",
            min_value=0.0,
        )
        _validate_finite_float(
            self.mean_ear, "mean_ear", min_value=0.0, max_value=1.0
        )
        _validate_finite_float(
            self.mean_posture_deviation_deg,
            "mean_posture_deviation_deg",
            min_value=0.0,
            max_value=180.0,
        )
        _validate_finite_float(self.mean_iki_ms, "mean_iki_ms", min_value=0.0)
        _validate_int(self.breaks_suggested, "breaks_suggested", min_value=0)
        _validate_int(self.breaks_accepted, "breaks_accepted", min_value=0)
        _validate_int(self.breaks_snoozed, "breaks_snoozed", min_value=0)
        _validate_int(self.breaks_dismissed, "breaks_dismissed", min_value=0)
        _validate_finite_float(
            self.confidence, "confidence", min_value=0.0, max_value=1.0
        )


__all__ = [
    "BehaviouralAnalysis",
    "BehaviouralState",
    "BreakAction",
    "BreakRecommendation",
    "BreakUrgency",
    "CalibrationStatus",
    "EyeActivity",
    "HeadPose",
    "PersonalBaseline",
    "SensorSnapshot",
    "SensorStatus",
    "SessionStatus",
    "SessionSummary",
    "TypingActivity",
    "utc_now",
]
