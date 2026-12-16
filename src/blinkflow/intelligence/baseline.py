"""Personal behavioural baseline calibration and adaptation for BlinkFlow.

Learns an individual's typical screen-use patterns across eye activity,
approximate head orientation, and consent-gated typing cadence using robust
statistics (median and median absolute deviation) with gradual online
adaptation and isolation against transient abnormal observations.

This module produces non-diagnostic wellness reference baselines only.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import math
import statistics
import threading
from typing import Protocol, runtime_checkable

from blinkflow.config import CalibrationConfig, ConfidenceConfig
from blinkflow.models import (
    CalibrationStatus,
    EyeActivity,
    HeadPose,
    PersonalBaseline,
    SensorSnapshot,
    SensorStatus,
    TypingActivity,
    utc_now,
)

logger = logging.getLogger(__name__)

_MAD_SCALE_NORMAL: float = 1.4826
_MODERATE_OUTLIER_Z: float = 2.5
_EXTREME_OUTLIER_Z: float = 3.5
_SUSTAINED_SHIFT_MIN_CONSECUTIVE: int = 5
_MIN_ROLLING_WINDOW_SIZE: int = 30
_MAX_CALIBRATION_BUFFER_SIZE: int = 240


def _normalize_utc(value: datetime | None, field_name: str = "now") -> datetime:
    """Validate an optional datetime and normalize it to timezone-aware UTC."""
    if value is None:
        return utc_now()
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime instance or None.")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC).")
    if value.tzinfo != timezone.utc:
        return value.astimezone(timezone.utc)
    return value


def _validate_baseline_id(value: str) -> str:
    """Validate that a baseline identifier is a non-empty string."""
    if not isinstance(value, str):
        raise TypeError("baseline_id must be a string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError("baseline_id must be a non-empty string.")
    return stripped


def _is_valid_finite_number(value: float | None) -> bool:
    """Return True if value is a finite real number (not None, bool, NaN, or inf)."""
    if value is None or isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _compute_median_and_mad(
    values: list[float] | deque[float], min_scale: float
) -> tuple[float, float]:
    """Compute robust median and scaled MAD with a minimum scale floor."""
    ordered = sorted(values)
    med = float(statistics.median(ordered))
    deviations = [abs(item - med) for item in ordered]
    mad = float(statistics.median(deviations))
    scaled_mad = max(min_scale, _MAD_SCALE_NORMAL * mad)
    return med, scaled_mad


@runtime_checkable
class BaselineRepositoryProtocol(Protocol):
    """Agreed persistence interface for saving personal baselines."""

    def save_baseline(self, baseline: PersonalBaseline) -> None:
        """Persist a ``PersonalBaseline`` record."""


@dataclass
class _RobustMetricTracker:
    """Tracks calibration, robust spread, and outlier-resistant adaptation for one metric."""

    min_samples: int
    ema_alpha: float
    min_scale: float
    min_value: float | None = None
    max_value: float | None = None
    window_size: int = _MIN_ROLLING_WINDOW_SIZE

    def __post_init__(self) -> None:
        self.calibration_samples: deque[float] = deque(maxlen=_MAX_CALIBRATION_BUFFER_SIZE)
        self.accepted_window: deque[float] = deque(maxlen=max(self.window_size, self.min_samples))
        self.shift_candidates: deque[float] = deque(maxlen=_SUSTAINED_SHIFT_MIN_CONSECUTIVE)
        self.valid_count: int = 0
        self.estimate: float | None = None
        self.robust_scale: float = self.min_scale

    def hydrate(self, value: float, valid_count: int) -> None:
        """Seed tracker state from an existing persisted baseline value."""
        clamped = self._clamp(value)
        self.valid_count = max(valid_count, self.min_samples)
        self.estimate = clamped
        self.robust_scale = self.min_scale
        self.accepted_window.clear()
        self.accepted_window.append(clamped)
        self.calibration_samples.clear()
        self.shift_candidates.clear()

    def reset(self) -> None:
        """Clear all accumulated observations and estimates."""
        self.calibration_samples.clear()
        self.accepted_window.clear()
        self.shift_candidates.clear()
        self.valid_count = 0
        self.estimate = None
        self.robust_scale = self.min_scale

    def observe(self, raw_value: float, *, calibration_ready: bool) -> bool:
        """Incorporate a validated measurement while resisting isolated outliers."""
        value = self._clamp(float(raw_value))
        self.valid_count += 1

        if self.estimate is None:
            self.calibration_samples.append(value)
            if calibration_ready and self.valid_count >= self.min_samples:
                self._finalize_calibration()
            return True

        # Post-calibration robust update.
        scale = max(self.robust_scale, self.min_scale)
        deviation = value - self.estimate
        z_score = abs(deviation) / scale

        if z_score > _EXTREME_OUTLIER_Z:
            # Hold extreme points in a short candidate buffer rather than corrupting
            # the baseline from an isolated abnormal spike.
            if self._is_consistent_shift_candidate(value, scale):
                self.shift_candidates.append(value)
                if len(self.shift_candidates) >= _SUSTAINED_SHIFT_MIN_CONSECUTIVE:
                    self._promote_sustained_shift()
            else:
                self.shift_candidates.clear()
                self.shift_candidates.append(value)
            return True

        # Normal or moderate variation breaks any pending extreme shift streak.
        self.shift_candidates.clear()

        # Huber-clip moderate outliers to avoid pulling the estimate abruptly.
        bounded_step_value = value
        if z_score > _MODERATE_OUTLIER_Z:
            bounded_step_value = self.estimate + math.copysign(
                _MODERATE_OUTLIER_Z * scale, deviation
            )
            bounded_step_value = self._clamp(bounded_step_value)

        self.estimate = self._clamp(
            (1.0 - self.ema_alpha) * self.estimate + self.ema_alpha * bounded_step_value
        )
        self.accepted_window.append(bounded_step_value)
        if len(self.accepted_window) >= 3:
            _, self.robust_scale = _compute_median_and_mad(
                self.accepted_window, self.min_scale
            )
        return True

    def finalize_if_ready(self, *, calibration_ready: bool) -> None:
        """Finalize estimate from calibration samples once global warmup completes."""
        if (
            self.estimate is None
            and calibration_ready
            and self.valid_count >= self.min_samples
            and len(self.calibration_samples) >= self.min_samples
        ):
            self._finalize_calibration()

    def _finalize_calibration(self) -> None:
        """Compute initial median and MAD from the calibration buffer."""
        med, scale = _compute_median_and_mad(self.calibration_samples, self.min_scale)
        self.estimate = self._clamp(med)
        self.robust_scale = scale
        self.accepted_window.clear()
        for sample in self.calibration_samples:
            if abs(sample - self.estimate) <= _EXTREME_OUTLIER_Z * scale:
                self.accepted_window.append(sample)
        if not self.accepted_window:
            self.accepted_window.append(self.estimate)

    def _is_consistent_shift_candidate(self, value: float, scale: float) -> bool:
        """Check whether candidate points cluster around a new sustained level."""
        if not self.shift_candidates:
            return False
        cluster_med = float(statistics.median(self.shift_candidates))
        # Must stay on the same side of the current baseline and within 2x robust spread.
        same_direction = (value - self.estimate) * (cluster_med - self.estimate) > 0
        return same_direction and abs(value - cluster_med) <= max(2.0 * scale, self.min_scale)

    def _promote_sustained_shift(self) -> None:
        """Gradually adapt toward a sustained multi-observation shift."""
        assert self.estimate is not None
        shift_med, _ = _compute_median_and_mad(self.shift_candidates, self.min_scale)
        # Apply a gradual adaptation step toward the confirmed new cluster median.
        self.estimate = self._clamp(
            (1.0 - self.ema_alpha) * self.estimate + self.ema_alpha * shift_med
        )
        for item in self.shift_candidates:
            self.accepted_window.append(item)
        if len(self.accepted_window) >= 3:
            _, self.robust_scale = _compute_median_and_mad(
                self.accepted_window, self.min_scale
            )
        self.shift_candidates.clear()

    def _clamp(self, value: float) -> float:
        if self.min_value is not None and value < self.min_value:
            value = self.min_value
        if self.max_value is not None and value > self.max_value:
            value = self.max_value
        return value


class PersonalBaselineManager:
    """Learns and maintains an individual's personal screen-use baseline.

    Supports cold-start calibration periods, robust median/MAD estimation,
    confidence-gated modality filtering, missing-measurement resilience,
    gradual post-calibration adaptation, and opt-in repository persistence.
    """

    def __init__(
        self,
        calibration_config: CalibrationConfig,
        confidence_config: ConfidenceConfig,
        initial_baseline: PersonalBaseline | None = None,
        baseline_id: str = "default",
        *,
        repository: BaselineRepositoryProtocol | None = None,
        persistence_enabled: bool = False,
    ) -> None:
        """Initialize the personal baseline manager.

        Args:
            calibration_config: Calibration thresholds and EMA adaptation rate.
            confidence_config: Minimum modality confidence thresholds.
            initial_baseline: Optional persisted baseline for hydration.
            baseline_id: Individual identifier owning this baseline.
            repository: Optional persistence backend implementing ``save_baseline``.
            persistence_enabled: Must be ``True`` to invoke ``repository.save_baseline``.
        """
        if not isinstance(calibration_config, CalibrationConfig):
            raise TypeError("calibration_config must be a CalibrationConfig instance.")
        if not isinstance(confidence_config, ConfidenceConfig):
            raise TypeError("confidence_config must be a ConfidenceConfig instance.")
        if initial_baseline is not None and not isinstance(
            initial_baseline, PersonalBaseline
        ):
            raise TypeError("initial_baseline must be a PersonalBaseline instance or None.")
        if not isinstance(persistence_enabled, bool):
            raise TypeError("persistence_enabled must be a bool.")

        resolved_id = _validate_baseline_id(baseline_id)
        if initial_baseline is not None and baseline_id == "default":
            resolved_id = initial_baseline.baseline_id

        if persistence_enabled and repository is not None:
            if not (
                hasattr(repository, "save_baseline")
                and callable(repository.save_baseline)
            ):
                raise TypeError(
                    "repository must provide a callable save_baseline(baseline) method."
                )

        self._calibration_config = calibration_config
        self._confidence_config = confidence_config
        self._baseline_id = resolved_id
        self._repository = repository
        self._persistence_enabled = persistence_enabled
        self._lock = threading.Lock()

        alpha = calibration_config.ema_alpha
        min_samples = calibration_config.min_samples

        self._blink_rate = _RobustMetricTracker(
            min_samples=min_samples, ema_alpha=alpha, min_scale=2.0, min_value=0.0
        )
        self._ear = _RobustMetricTracker(
            min_samples=min_samples,
            ema_alpha=alpha,
            min_scale=0.02,
            min_value=0.0,
            max_value=1.0,
        )
        self._pitch = _RobustMetricTracker(
            min_samples=min_samples,
            ema_alpha=alpha,
            min_scale=3.0,
            min_value=-180.0,
            max_value=180.0,
        )
        self._yaw = _RobustMetricTracker(
            min_samples=min_samples,
            ema_alpha=alpha,
            min_scale=3.0,
            min_value=-180.0,
            max_value=180.0,
        )
        self._roll = _RobustMetricTracker(
            min_samples=min_samples,
            ema_alpha=alpha,
            min_scale=3.0,
            min_value=-180.0,
            max_value=180.0,
        )
        self._iki = _RobustMetricTracker(
            min_samples=min_samples, ema_alpha=alpha, min_scale=25.0, min_value=0.0
        )

        self._trackers: tuple[_RobustMetricTracker, ...] = (
            self._blink_rate,
            self._ear,
            self._pitch,
            self._yaw,
            self._roll,
            self._iki,
        )

        self._sample_count: int = 0
        self._status: CalibrationStatus = CalibrationStatus.UNINITIALIZED
        self._updated_at: datetime = utc_now()
        self._calibration_started_at: datetime | None = None

        if initial_baseline is not None:
            self._hydrate_from_baseline_locked(initial_baseline)

    def update(self, snapshot: SensorSnapshot) -> PersonalBaseline:
        """Update the personal baseline from a synchronized ``SensorSnapshot``.

        Ignores ``None``, inactive, unconsented, non-finite, or low-confidence
        modalities without crashing or treating missing values as zero.
        """
        if not isinstance(snapshot, SensorSnapshot):
            raise TypeError("snapshot must be a SensorSnapshot instance.")

        with self._lock:
            ts = _normalize_utc(snapshot.timestamp, "snapshot.timestamp")
            if self._calibration_started_at is not None and ts < self._updated_at:
                # Preserve monotonic progression on minor out-of-order timestamps.
                effective_now = self._updated_at
            else:
                effective_now = ts

            eye_valid = self._is_eye_usable(snapshot.eye_activity)
            pose_valid = self._is_pose_usable(snapshot.head_pose)
            typing_valid = self._is_typing_usable(snapshot.typing_activity)

            # Check whether snapshot carries at least one usable numerical value.
            has_usable_value = False
            if eye_valid and snapshot.eye_activity is not None:
                if _is_valid_finite_number(snapshot.eye_activity.blink_rate_per_min):
                    has_usable_value = True
                if _is_valid_finite_number(snapshot.eye_activity.ear_mean):
                    has_usable_value = True
            if pose_valid and snapshot.head_pose is not None:
                if any(
                    _is_valid_finite_number(angle)
                    for angle in (
                        snapshot.head_pose.pitch_deg,
                        snapshot.head_pose.yaw_deg,
                        snapshot.head_pose.roll_deg,
                    )
                ):
                    has_usable_value = True
            if typing_valid and snapshot.typing_activity is not None:
                if _is_valid_finite_number(snapshot.typing_activity.mean_iki_ms):
                    has_usable_value = True

            if not has_usable_value:
                return self._build_baseline_locked(effective_now)

            if self._calibration_started_at is None:
                self._calibration_started_at = effective_now

            self._sample_count += 1
            self._updated_at = effective_now

            elapsed_sec = max(
                0.0, (effective_now - self._calibration_started_at).total_seconds()
            )
            calibration_ready = (
                self._sample_count >= self._calibration_config.min_samples
                and elapsed_sec >= self._calibration_config.warmup_duration_sec
            )

            if eye_valid and snapshot.eye_activity is not None:
                if _is_valid_finite_number(snapshot.eye_activity.blink_rate_per_min):
                    assert snapshot.eye_activity.blink_rate_per_min is not None
                    self._blink_rate.observe(
                        snapshot.eye_activity.blink_rate_per_min,
                        calibration_ready=calibration_ready,
                    )
                if _is_valid_finite_number(snapshot.eye_activity.ear_mean):
                    assert snapshot.eye_activity.ear_mean is not None
                    self._ear.observe(
                        snapshot.eye_activity.ear_mean,
                        calibration_ready=calibration_ready,
                    )

            if pose_valid and snapshot.head_pose is not None:
                if _is_valid_finite_number(snapshot.head_pose.pitch_deg):
                    assert snapshot.head_pose.pitch_deg is not None
                    self._pitch.observe(
                        snapshot.head_pose.pitch_deg,
                        calibration_ready=calibration_ready,
                    )
                if _is_valid_finite_number(snapshot.head_pose.yaw_deg):
                    assert snapshot.head_pose.yaw_deg is not None
                    self._yaw.observe(
                        snapshot.head_pose.yaw_deg,
                        calibration_ready=calibration_ready,
                    )
                if _is_valid_finite_number(snapshot.head_pose.roll_deg):
                    assert snapshot.head_pose.roll_deg is not None
                    self._roll.observe(
                        snapshot.head_pose.roll_deg,
                        calibration_ready=calibration_ready,
                    )

            if typing_valid and snapshot.typing_activity is not None:
                if _is_valid_finite_number(snapshot.typing_activity.mean_iki_ms):
                    assert snapshot.typing_activity.mean_iki_ms is not None
                    self._iki.observe(
                        snapshot.typing_activity.mean_iki_ms,
                        calibration_ready=calibration_ready,
                    )

            if calibration_ready:
                for tracker in self._trackers:
                    tracker.finalize_if_ready(calibration_ready=True)
                if self._has_any_estimate_locked() or self._status == CalibrationStatus.STALE:
                    self._status = CalibrationStatus.CALIBRATED
                else:
                    self._status = CalibrationStatus.CALIBRATING
            else:
                if self._status != CalibrationStatus.CALIBRATED:
                    self._status = CalibrationStatus.CALIBRATING

            baseline = self._build_baseline_locked(effective_now)
            self._persist_if_enabled_locked(baseline)
            return baseline

    def update_signals(
        self,
        *,
        timestamp: datetime | None = None,
        eye_activity: EyeActivity | None = None,
        head_pose: HeadPose | None = None,
        typing_activity: TypingActivity | None = None,
    ) -> PersonalBaseline:
        """Convenience wrapper accepting individual modality models directly."""
        resolved_ts = _normalize_utc(timestamp, "timestamp")
        camera_status = (
            eye_activity.status
            if eye_activity is not None
            else (head_pose.status if head_pose is not None else SensorStatus.UNAVAILABLE)
        )
        typing_status = (
            typing_activity.status
            if typing_activity is not None
            else SensorStatus.NO_CONSENT
        )
        confidences = [
            model.confidence
            for model in (eye_activity, head_pose, typing_activity)
            if model is not None
        ]
        overall_confidence = (
            sum(confidences) / len(confidences) if confidences else 0.0
        )
        snapshot = SensorSnapshot(
            timestamp=resolved_ts,
            eye_activity=eye_activity,
            head_pose=head_pose,
            typing_activity=typing_activity,
            camera_status=camera_status,
            typing_status=typing_status,
            confidence=overall_confidence,
        )
        return self.update(snapshot)

    def get_baseline(self, now: datetime | None = None) -> PersonalBaseline:
        """Return the current ``PersonalBaseline``, marking it stale if expired."""
        resolved_now = _normalize_utc(now, "now")
        with self._lock:
            return self._build_baseline_locked(resolved_now)

    def reset(
        self, baseline_id: str | None = None, now: datetime | None = None
    ) -> PersonalBaseline:
        """Reset all learned baseline statistics back to ``UNINITIALIZED``."""
        resolved_now = _normalize_utc(now, "now")
        new_id = (
            _validate_baseline_id(baseline_id)
            if baseline_id is not None
            else self._baseline_id
        )

        with self._lock:
            self._baseline_id = new_id
            for tracker in self._trackers:
                tracker.reset()
            self._sample_count = 0
            self._status = CalibrationStatus.UNINITIALIZED
            self._updated_at = resolved_now
            self._calibration_started_at = None

            fresh = self._build_baseline_locked(resolved_now)
            self._persist_if_enabled_locked(fresh)
            return fresh

    def save(self, now: datetime | None = None) -> bool:
        """Persist the current baseline if persistence is enabled and configured."""
        resolved_now = _normalize_utc(now, "now")
        with self._lock:
            if not self._persistence_enabled or self._repository is None:
                return False
            baseline = self._build_baseline_locked(resolved_now)
            return self._persist_if_enabled_locked(baseline)

    def _hydrate_from_baseline_locked(self, baseline: PersonalBaseline) -> None:
        """Restore state from a persisted ``PersonalBaseline``."""
        self._sample_count = baseline.sample_count
        self._updated_at = baseline.updated_at
        self._status = baseline.status

        if baseline.status in (CalibrationStatus.CALIBRATED, CalibrationStatus.STALE):
            self._calibration_started_at = baseline.updated_at - timedelta(
                seconds=self._calibration_config.warmup_duration_sec
            )
        elif baseline.sample_count > 0:
            self._calibration_started_at = baseline.updated_at

        seeded_count = max(
            baseline.sample_count,
            self._calibration_config.min_samples
            if baseline.status in (CalibrationStatus.CALIBRATED, CalibrationStatus.STALE)
            else 1,
        )

        if baseline.baseline_blink_rate_per_min is not None:
            self._blink_rate.hydrate(baseline.baseline_blink_rate_per_min, seeded_count)
        if baseline.baseline_ear is not None:
            self._ear.hydrate(baseline.baseline_ear, seeded_count)
        if baseline.baseline_head_pitch_deg is not None:
            self._pitch.hydrate(baseline.baseline_head_pitch_deg, seeded_count)
        if baseline.baseline_head_yaw_deg is not None:
            self._yaw.hydrate(baseline.baseline_head_yaw_deg, seeded_count)
        if baseline.baseline_head_roll_deg is not None:
            self._roll.hydrate(baseline.baseline_head_roll_deg, seeded_count)
        if baseline.baseline_iki_ms is not None:
            self._iki.hydrate(baseline.baseline_iki_ms, seeded_count)

    def _is_eye_usable(self, eye: EyeActivity | None) -> bool:
        if eye is None:
            return False
        if eye.status != SensorStatus.ACTIVE:
            return False
        return eye.confidence >= self._confidence_config.min_vision_confidence

    def _is_pose_usable(self, pose: HeadPose | None) -> bool:
        if pose is None:
            return False
        if pose.status != SensorStatus.ACTIVE:
            return False
        return pose.confidence >= self._confidence_config.min_pose_confidence

    def _is_typing_usable(self, typing: TypingActivity | None) -> bool:
        if typing is None:
            return False
        if not typing.consent_granted or typing.status != SensorStatus.ACTIVE:
            return False
        return typing.confidence >= self._confidence_config.min_typing_confidence

    def _has_any_estimate_locked(self) -> bool:
        return any(tracker.estimate is not None for tracker in self._trackers)

    def _effective_status_locked(self, now: datetime) -> CalibrationStatus:
        if self._status == CalibrationStatus.UNINITIALIZED:
            return CalibrationStatus.UNINITIALIZED
        max_age_sec = self._calibration_config.max_baseline_age_hours * 3600.0
        age_sec = (now - self._updated_at).total_seconds()
        if age_sec > max_age_sec:
            return CalibrationStatus.STALE
        return self._status

    def _compute_confidence_locked(self, status: CalibrationStatus) -> float:
        if status == CalibrationStatus.UNINITIALIZED or self._sample_count == 0:
            return 0.0

        min_samples = self._calibration_config.min_samples
        if status == CalibrationStatus.CALIBRATING:
            sample_ratio = min(1.0, self._sample_count / min_samples)
            if self._calibration_started_at is not None:
                elapsed_sec = max(
                    0.0, (self._updated_at - self._calibration_started_at).total_seconds()
                )
                time_ratio = min(
                    1.0, elapsed_sec / self._calibration_config.warmup_duration_sec
                )
            else:
                time_ratio = 0.0
            progress = min(sample_ratio, time_ratio)
            return min(0.45, max(0.05, 0.45 * progress))

        eye_ready = (
            self._blink_rate.estimate is not None or self._ear.estimate is not None
        )
        pose_ready = any(
            tracker.estimate is not None
            for tracker in (self._pitch, self._yaw, self._roll)
        )
        typing_ready = self._iki.estimate is not None
        modality_count = int(eye_ready) + int(pose_ready) + int(typing_ready)
        coverage_bonus = 0.2 * (modality_count / 3.0)
        maturity_bonus = 0.2 * min(
            1.0, max(0, self._sample_count - min_samples) / min_samples
        )
        calibrated_conf = min(1.0, 0.6 + coverage_bonus + maturity_bonus)
        if status == CalibrationStatus.STALE:
            return max(0.1, calibrated_conf * 0.5)
        return calibrated_conf

    def _build_baseline_locked(self, query_now: datetime) -> PersonalBaseline:
        status = self._effective_status_locked(query_now)
        timestamp = (
            query_now
            if status == CalibrationStatus.UNINITIALIZED
            else self._updated_at
        )
        confidence = self._compute_confidence_locked(status)
        return PersonalBaseline(
            baseline_id=self._baseline_id,
            updated_at=timestamp,
            status=status,
            sample_count=self._sample_count,
            baseline_blink_rate_per_min=self._blink_rate.estimate,
            baseline_ear=self._ear.estimate,
            baseline_head_pitch_deg=self._pitch.estimate,
            baseline_head_yaw_deg=self._yaw.estimate,
            baseline_head_roll_deg=self._roll.estimate,
            baseline_iki_ms=self._iki.estimate,
            confidence=confidence,
        )

    def _persist_if_enabled_locked(self, baseline: PersonalBaseline) -> bool:
        if not self._persistence_enabled or self._repository is None:
            return False
        try:
            self._repository.save_baseline(baseline)
            return True
        except Exception as exc:
            logger.warning(
                "Failed to persist personal baseline %r: %s",
                self._baseline_id,
                type(exc).__name__,
            )
            return False


__all__ = [
    "BaselineRepositoryProtocol",
    "PersonalBaselineManager",
]
