"""Multimodal behavioural analysis engine for BlinkFlow.

Compares current eye activity, approximate head orientation, consent-gated
typing cadence, and continuous screen duration against an individual's
calibrated ``PersonalBaseline`` using transparent, normalized statistical
scoring with temporal smoothing to ignore isolated fluctuations.

Produces non-diagnostic behavioural change indicators only; never diagnoses
medical conditions, eye strain disorders, neck fatigue, or user availability.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import threading

from blinkflow.config import (
    AnalysisWindowConfig,
    CalibrationConfig,
    ConfidenceConfig,
)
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
    utc_now,
)

_SMOOTHING_TAU_MIN_SEC: float = 6.0
_DEFAULT_STEP_ALPHA: float = 0.25
_MIN_SUSTAINED_DEVIATION_SEC: float = 4.0
_MIN_SUSTAINED_OBSERVATIONS: int = 3
_ELEVATED_SIGNAL_THRESHOLD: float = 0.45

_WEIGHT_EYE: float = 0.45
_WEIGHT_POSE: float = 0.25
_WEIGHT_TYPING: float = 0.30


def _normalize_utc(value: datetime, field_name: str = "timestamp") -> datetime:
    """Validate a datetime is timezone-aware and normalize to UTC."""
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime instance.")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC).")
    if value.tzinfo != timezone.utc:
        return value.astimezone(timezone.utc)
    return value


def _is_finite_number(value: float | None) -> bool:
    """Return True if value is a finite real number (excluding bool/None/NaN/inf)."""
    if value is None or isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


@dataclass(frozen=True)
class BehaviouralExplanation:
    """Explainable summary accompanying a ``BehaviouralAnalysis`` result."""

    analysis_timestamp: datetime
    sufficient_data: bool
    behavioural_change_score: float | None
    contributing_signals: tuple[str, ...]
    confidence: float
    state: BehaviouralState
    explanation: str
    signal_deviations: dict[str, float]
    analysis: BehaviouralAnalysis


@dataclass
class _TemporalSignalFilter:
    """Time-aware EMA and sustained-duration tracker for one behavioural signal."""

    tau_sec: float
    elevated_threshold: float = _ELEVATED_SIGNAL_THRESHOLD
    smoothed_score: float = 0.0
    elevated_duration_sec: float = 0.0
    elevated_streak: int = 0
    initialized: bool = False

    def reset(self) -> None:
        self.smoothed_score = 0.0
        self.elevated_duration_sec = 0.0
        self.elevated_streak = 0
        self.initialized = False

    def update(self, raw_score: float, dt_sec: float | None) -> float:
        """Update smoothed score and sustained deviation duration."""
        clamped = max(0.0, min(1.0, float(raw_score)))
        if dt_sec is None or dt_sec <= 0.0:
            alpha = _DEFAULT_STEP_ALPHA
        else:
            alpha = 1.0 - math.exp(-dt_sec / max(1.0, self.tau_sec))

        if not self.initialized:
            # Start from 0.0 baseline prior so an isolated spike on tick 1 is damped.
            self.smoothed_score = alpha * clamped
            self.initialized = True
        else:
            self.smoothed_score = (1.0 - alpha) * self.smoothed_score + alpha * clamped

        if clamped >= self.elevated_threshold:
            self.elevated_streak += 1
            if dt_sec is not None and dt_sec > 0.0 and self.elevated_streak >= 2:
                self.elevated_duration_sec += dt_sec
        else:
            self.elevated_streak = 0
            self.elevated_duration_sec = max(
                0.0, self.elevated_duration_sec - (dt_sec if dt_sec is not None else 1.0)
            )

        return self.smoothed_score

    def is_sustained(self, min_duration_sec: float, min_observations: int) -> bool:
        """Return True if deviation has persisted beyond transient fluctuations."""
        return (
            self.smoothed_score >= self.elevated_threshold
            and self.elevated_streak >= min_observations
            and self.elevated_duration_sec >= min_duration_sec
        )


class BehaviouralAnalyzer:
    """Multimodal behavioural deviation analyzer comparing live signals to baseline."""

    def __init__(
        self,
        window_config: AnalysisWindowConfig,
        confidence_config: ConfidenceConfig,
        calibration_config: CalibrationConfig,
    ) -> None:
        """Initialize the analyzer with validated subsystem configurations."""
        if not isinstance(window_config, AnalysisWindowConfig):
            raise TypeError("window_config must be an AnalysisWindowConfig instance.")
        if not isinstance(confidence_config, ConfidenceConfig):
            raise TypeError("confidence_config must be a ConfidenceConfig instance.")
        if not isinstance(calibration_config, CalibrationConfig):
            raise TypeError("calibration_config must be a CalibrationConfig instance.")

        self._window_config = window_config
        self._confidence_config = confidence_config
        self._calibration_config = calibration_config

        tau_sec = max(_SMOOTHING_TAU_MIN_SEC, window_config.intelligence_tick_sec * 3.0)
        self._min_sustained_sec = max(
            _MIN_SUSTAINED_DEVIATION_SEC, window_config.intelligence_tick_sec * 2.0
        )

        self._lock = threading.Lock()
        self._eye_filter = _TemporalSignalFilter(tau_sec=tau_sec)
        self._pose_filter = _TemporalSignalFilter(tau_sec=tau_sec)
        self._typing_filter = _TemporalSignalFilter(tau_sec=tau_sec)
        self._overall_elevated_streak: int = 0
        self._overall_elevated_duration_sec: float = 0.0
        self._last_timestamp: datetime | None = None
        self._last_explanation: BehaviouralExplanation | None = None

    def analyze(
        self,
        snapshot: SensorSnapshot,
        baseline: PersonalBaseline,
        continuous_screen_sec: float,
    ) -> BehaviouralAnalysis:
        """Evaluate multimodal behavioural change relative to ``baseline``."""
        detail = self.analyze_detailed(snapshot, baseline, continuous_screen_sec)
        return detail.analysis

    def analyze_detailed(
        self,
        snapshot: SensorSnapshot,
        baseline: PersonalBaseline,
        continuous_screen_sec: float,
    ) -> BehaviouralExplanation:
        """Evaluate behavioural change and return both model and explanation."""
        if not isinstance(snapshot, SensorSnapshot):
            raise TypeError("snapshot must be a SensorSnapshot instance.")
        if not isinstance(baseline, PersonalBaseline):
            raise TypeError("baseline must be a PersonalBaseline instance.")
        if isinstance(continuous_screen_sec, bool) or not isinstance(
            continuous_screen_sec, (int, float)
        ):
            raise TypeError("continuous_screen_sec must be a real number.")
        if not math.isfinite(continuous_screen_sec) or continuous_screen_sec < 0.0:
            raise ValueError(
                "continuous_screen_sec must be a finite non-negative number."
            )

        with self._lock:
            ts = _normalize_utc(snapshot.timestamp, "snapshot.timestamp")
            dt_sec: float | None = None
            if self._last_timestamp is not None:
                dt_sec = max(0.0, (ts - self._last_timestamp).total_seconds())
            self._last_timestamp = ts

            screen_sec = float(continuous_screen_sec)

            # Gate 1: Require completed personal baseline calibration.
            if baseline.status in (
                CalibrationStatus.UNINITIALIZED,
                CalibrationStatus.CALIBRATING,
            ):
                conf = (
                    0.0
                    if baseline.status == CalibrationStatus.UNINITIALIZED
                    else min(0.35, baseline.confidence)
                )
                analysis = BehaviouralAnalysis(
                    timestamp=ts,
                    state=BehaviouralState.INSUFFICIENT_DATA,
                    focus_load_score=None,
                    blink_rate_ratio=None,
                    posture_drift_deg=None,
                    typing_cadence_ratio=None,
                    continuous_screen_sec=screen_sec,
                    contributing_signals=(),
                    confidence=conf,
                )
                detail = BehaviouralExplanation(
                    analysis_timestamp=ts,
                    sufficient_data=False,
                    behavioural_change_score=None,
                    contributing_signals=(),
                    confidence=conf,
                    state=BehaviouralState.INSUFFICIENT_DATA,
                    explanation=(
                        f"Insufficient data: personal baseline calibration is "
                        f"{baseline.status.value} ({baseline.sample_count} samples)."
                    ),
                    signal_deviations={},
                    analysis=analysis,
                )
                self._last_explanation = detail
                return detail

            # Gate 2: Evaluate each modality only if active, consented, and reliable.
            blink_rate_ratio, eye_raw_dev, eye_conf = self._evaluate_eye(
                snapshot.eye_activity, baseline
            )
            posture_drift_deg, pose_raw_dev, pose_conf = self._evaluate_pose(
                snapshot.head_pose, baseline
            )
            typing_cadence_ratio, typing_raw_dev, typing_conf = self._evaluate_typing(
                snapshot.typing_activity, baseline
            )

            usable_modalities: list[tuple[str, float, float, float]] = []
            if eye_raw_dev is not None:
                eye_smoothed = self._eye_filter.update(eye_raw_dev, dt_sec)
                usable_modalities.append(
                    ("eye_activity", _WEIGHT_EYE, eye_conf, eye_smoothed)
                )
            if pose_raw_dev is not None:
                pose_smoothed = self._pose_filter.update(pose_raw_dev, dt_sec)
                usable_modalities.append(
                    ("head_pose", _WEIGHT_POSE, pose_conf, pose_smoothed)
                )
            if typing_raw_dev is not None:
                typing_smoothed = self._typing_filter.update(typing_raw_dev, dt_sec)
                usable_modalities.append(
                    ("typing_activity", _WEIGHT_TYPING, typing_conf, typing_smoothed)
                )

            if not usable_modalities:
                analysis = BehaviouralAnalysis(
                    timestamp=ts,
                    state=BehaviouralState.INSUFFICIENT_DATA,
                    focus_load_score=None,
                    blink_rate_ratio=None,
                    posture_drift_deg=None,
                    typing_cadence_ratio=None,
                    continuous_screen_sec=screen_sec,
                    contributing_signals=(),
                    confidence=0.0,
                )
                detail = BehaviouralExplanation(
                    analysis_timestamp=ts,
                    sufficient_data=False,
                    behavioural_change_score=None,
                    contributing_signals=(),
                    confidence=0.0,
                    state=BehaviouralState.INSUFFICIENT_DATA,
                    explanation=(
                        "Insufficient reliable measurements: no active sensor modality "
                        "met confidence and availability requirements."
                    ),
                    signal_deviations={},
                    analysis=analysis,
                )
                self._last_explanation = detail
                return detail

            # Combine normalized modality deviations weighted by modality weight * confidence.
            weighted_sum = sum(
                weight * conf * score for _, weight, conf, score in usable_modalities
            )
            total_weight = sum(weight * conf for _, weight, conf, _ in usable_modalities)
            combined_signal_score = (
                weighted_sum / total_weight if total_weight > 0.0 else 0.0
            )

            session_ratio = min(
                1.0, screen_sec / self._window_config.prolonged_session_sec
            )
            if screen_sec >= self._window_config.prolonged_session_sec:
                change_score = max(
                    0.80 * combined_signal_score + 0.20 * session_ratio,
                    0.55,
                )
            elif screen_sec >= 0.5 * self._window_config.prolonged_session_sec:
                change_score = 0.85 * combined_signal_score + 0.15 * session_ratio
            else:
                change_score = combined_signal_score

            change_score = max(0.0, min(1.0, change_score))
            if change_score >= 0.55:
                self._overall_elevated_streak += 1
                if dt_sec is not None and dt_sec > 0.0 and self._overall_elevated_streak >= 2:
                    self._overall_elevated_duration_sec += dt_sec
            else:
                self._overall_elevated_streak = 0
                self._overall_elevated_duration_sec = max(
                    0.0,
                    self._overall_elevated_duration_sec
                    - (dt_sec if dt_sec is not None else 1.0),
                )

            contributing: list[str] = [name for name, _, _, _ in usable_modalities]
            if screen_sec >= 0.5 * self._window_config.prolonged_session_sec:
                contributing.append("continuous_screen_time")

            signal_deviations: dict[str, float] = {
                name: round(score, 4) for name, _, _, score in usable_modalities
            }
            if "continuous_screen_time" in contributing:
                signal_deviations["continuous_screen_time"] = round(session_ratio, 4)

            confidence = self._compute_confidence(
                usable_modalities=usable_modalities,
                baseline=baseline,
            )

            state = self._classify_state(
                change_score=change_score,
                screen_sec=screen_sec,
                blink_rate_ratio=blink_rate_ratio,
                posture_drift_deg=posture_drift_deg,
                usable_names={name for name, _, _, _ in usable_modalities},
            )

            explanation = self._build_explanation(
                state=state,
                change_score=change_score,
                blink_rate_ratio=blink_rate_ratio,
                posture_drift_deg=posture_drift_deg,
                typing_cadence_ratio=typing_cadence_ratio,
                screen_sec=screen_sec,
                baseline=baseline,
                contributing=contributing,
            )

            analysis = BehaviouralAnalysis(
                timestamp=ts,
                state=state,
                focus_load_score=change_score,
                blink_rate_ratio=blink_rate_ratio,
                posture_drift_deg=posture_drift_deg,
                typing_cadence_ratio=typing_cadence_ratio,
                continuous_screen_sec=screen_sec,
                contributing_signals=tuple(contributing),
                confidence=confidence,
            )
            detail = BehaviouralExplanation(
                analysis_timestamp=ts,
                sufficient_data=True,
                behavioural_change_score=change_score,
                contributing_signals=tuple(contributing),
                confidence=confidence,
                state=state,
                explanation=explanation,
                signal_deviations=signal_deviations,
                analysis=analysis,
            )
            self._last_explanation = detail
            return detail

    def analyze_signals(
        self,
        *,
        baseline: PersonalBaseline,
        continuous_screen_sec: float,
        timestamp: datetime | None = None,
        eye_activity: EyeActivity | None = None,
        head_pose: HeadPose | None = None,
        typing_activity: TypingActivity | None = None,
    ) -> BehaviouralAnalysis:
        """Convenience wrapper building a ``SensorSnapshot`` from individual modalities."""
        resolved_ts = (
            _normalize_utc(timestamp, "timestamp") if timestamp is not None else utc_now()
        )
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
        confs = [
            m.confidence
            for m in (eye_activity, head_pose, typing_activity)
            if m is not None
        ]
        snapshot = SensorSnapshot(
            timestamp=resolved_ts,
            eye_activity=eye_activity,
            head_pose=head_pose,
            typing_activity=typing_activity,
            camera_status=camera_status,
            typing_status=typing_status,
            confidence=sum(confs) / len(confs) if confs else 0.0,
        )
        return self.analyze(snapshot, baseline, continuous_screen_sec)

    def get_last_explanation(self) -> BehaviouralExplanation | None:
        """Return the latest detailed explanation produced by ``analyze``."""
        with self._lock:
            return self._last_explanation

    def reset(self) -> None:
        """Clear transient temporal accumulators between monitoring sessions."""
        with self._lock:
            self._eye_filter.reset()
            self._pose_filter.reset()
            self._typing_filter.reset()
            self._overall_elevated_streak = 0
            self._overall_elevated_duration_sec = 0.0
            self._last_timestamp = None
            self._last_explanation = None

    def _evaluate_eye(
        self, eye: EyeActivity | None, baseline: PersonalBaseline
    ) -> tuple[float | None, float | None, float]:
        if (
            eye is None
            or eye.status != SensorStatus.ACTIVE
            or eye.confidence < self._confidence_config.min_vision_confidence
        ):
            return None, None, 0.0

        blink_ratio: float | None = None
        blink_score: float | None = None
        if (
            _is_finite_number(eye.blink_rate_per_min)
            and _is_finite_number(baseline.baseline_blink_rate_per_min)
            and baseline.baseline_blink_rate_per_min is not None
            and baseline.baseline_blink_rate_per_min > 0.0
        ):
            assert eye.blink_rate_per_min is not None
            blink_ratio = max(
                0.0, eye.blink_rate_per_min / baseline.baseline_blink_rate_per_min
            )
            deficit = max(0.0, 1.0 - blink_ratio)
            denom = max(
                0.15, (1.0 - self._window_config.low_blink_ratio_threshold) * 1.5
            )
            blink_score = min(1.0, deficit / denom)

        perclos_score: float | None = None
        if _is_finite_number(eye.perclos):
            assert eye.perclos is not None
            perclos_score = min(1.0, max(0.0, (eye.perclos - 0.10) / 0.30))

        if blink_score is None and perclos_score is None:
            return None, None, 0.0

        if blink_score is not None and perclos_score is not None:
            combined = max(blink_score, 0.7 * perclos_score)
        else:
            combined = blink_score if blink_score is not None else float(perclos_score)

        return blink_ratio, combined, float(eye.confidence)

    def _evaluate_pose(
        self, pose: HeadPose | None, baseline: PersonalBaseline
    ) -> tuple[float | None, float | None, float]:
        if (
            pose is None
            or pose.status != SensorStatus.ACTIVE
            or pose.confidence < self._confidence_config.min_pose_confidence
        ):
            return None, None, 0.0

        sq_diffs: list[float] = []
        axis_pairs = (
            (pose.pitch_deg, baseline.baseline_head_pitch_deg),
            (pose.yaw_deg, baseline.baseline_head_yaw_deg),
            (pose.roll_deg, baseline.baseline_head_roll_deg),
        )
        for cur_angle, base_angle in axis_pairs:
            if _is_finite_number(cur_angle) and _is_finite_number(base_angle):
                assert cur_angle is not None and base_angle is not None
                sq_diffs.append((cur_angle - base_angle) ** 2)

        drift_deg: float | None = None
        if sq_diffs:
            drift_deg = min(180.0, math.sqrt(sum(sq_diffs)))
        elif _is_finite_number(pose.posture_deviation_deg):
            assert pose.posture_deviation_deg is not None
            drift_deg = min(180.0, max(0.0, float(pose.posture_deviation_deg)))

        if drift_deg is None:
            return None, None, 0.0

        thresh = self._window_config.posture_drift_threshold_deg
        deadband = 0.25 * thresh
        pose_score = min(1.0, max(0.0, (drift_deg - deadband) / (1.25 * thresh)))
        return drift_deg, pose_score, float(pose.confidence)

    def _evaluate_typing(
        self, typing: TypingActivity | None, baseline: PersonalBaseline
    ) -> tuple[float | None, float | None, float]:
        if (
            typing is None
            or not typing.consent_granted
            or typing.status != SensorStatus.ACTIVE
            or typing.confidence < self._confidence_config.min_typing_confidence
        ):
            return None, None, 0.0

        # Typing inactivity (None mean_iki_ms) is never treated as strain or idleness.
        if (
            not _is_finite_number(typing.mean_iki_ms)
            or not _is_finite_number(baseline.baseline_iki_ms)
            or baseline.baseline_iki_ms is None
            or baseline.baseline_iki_ms <= 0.0
        ):
            return None, None, 0.0

        assert typing.mean_iki_ms is not None
        cadence_ratio = max(0.0, typing.mean_iki_ms / baseline.baseline_iki_ms)
        rel_diff = abs(cadence_ratio - 1.0)
        typing_score = min(1.0, max(0.0, (rel_diff - 0.15) / 0.55))
        return cadence_ratio, typing_score, float(typing.confidence)

    def _compute_confidence(
        self,
        *,
        usable_modalities: list[tuple[str, float, float, float]],
        baseline: PersonalBaseline,
    ) -> float:
        mean_signal_conf = sum(conf for _, _, conf, _ in usable_modalities) / len(
            usable_modalities
        )
        coverage_factor = 0.85 + 0.075 * (len(usable_modalities) - 1)
        baseline_factor = 0.5 + 0.5 * baseline.confidence
        if baseline.status == CalibrationStatus.STALE:
            baseline_factor *= 0.8
        return max(0.0, min(1.0, mean_signal_conf * coverage_factor * baseline_factor))

    def _classify_state(
        self,
        *,
        change_score: float,
        screen_sec: float,
        blink_rate_ratio: float | None,
        posture_drift_deg: float | None,
        usable_names: set[str],
    ) -> BehaviouralState:
        eye_sustained = (
            "eye_activity" in usable_names
            and self._eye_filter.is_sustained(
                self._min_sustained_sec, _MIN_SUSTAINED_OBSERVATIONS
            )
            and (
                blink_rate_ratio is None
                or blink_rate_ratio <= self._window_config.low_blink_ratio_threshold
            )
        )
        pose_sustained = (
            "head_pose" in usable_names
            and self._pose_filter.is_sustained(
                self._min_sustained_sec, _MIN_SUSTAINED_OBSERVATIONS
            )
            and (
                posture_drift_deg is None
                or posture_drift_deg >= self._window_config.posture_drift_threshold_deg
            )
        )
        typing_sustained = (
            "typing_activity" in usable_names
            and self._typing_filter.is_sustained(
                self._min_sustained_sec, _MIN_SUSTAINED_OBSERVATIONS
            )
        )

        sustained_count = int(eye_sustained) + int(pose_sustained) + int(typing_sustained)
        prolonged = screen_sec >= self._window_config.prolonged_session_sec

        if sustained_count >= 2 and change_score >= _ELEVATED_SIGNAL_THRESHOLD:
            return BehaviouralState.ELEVATED_FOCUS_LOAD
        if eye_sustained:
            return BehaviouralState.LOW_BLINK_TREND
        if pose_sustained:
            return BehaviouralState.POSTURE_DRIFT
        if prolonged:
            return BehaviouralState.PROLONGED_SESSION
        if (
            self._overall_elevated_streak >= _MIN_SUSTAINED_OBSERVATIONS
            and self._overall_elevated_duration_sec >= self._min_sustained_sec
            and change_score >= 0.55
        ):
            return BehaviouralState.ELEVATED_FOCUS_LOAD
        return BehaviouralState.TYPICAL

    def _build_explanation(
        self,
        *,
        state: BehaviouralState,
        change_score: float,
        blink_rate_ratio: float | None,
        posture_drift_deg: float | None,
        typing_cadence_ratio: float | None,
        screen_sec: float,
        baseline: PersonalBaseline,
        contributing: list[str],
    ) -> str:
        parts: list[str] = []
        if blink_rate_ratio is not None:
            parts.append(f"blink rate at {blink_rate_ratio:.2f}x personal baseline")
        if posture_drift_deg is not None:
            parts.append(f"head orientation shift {posture_drift_deg:.1f}° from baseline")
        if typing_cadence_ratio is not None:
            parts.append(f"typing interval at {typing_cadence_ratio:.2f}x baseline")
        if screen_sec >= 0.5 * self._window_config.prolonged_session_sec:
            parts.append(f"continuous screen time {screen_sec / 60.0:.1f} min")

        details = "; ".join(parts) if parts else ", ".join(contributing)
        stale_note = (
            " (note: personal baseline is stale and due for refresh)"
            if baseline.status == CalibrationStatus.STALE
            else ""
        )

        if state == BehaviouralState.TYPICAL:
            return (
                f"Observed behaviour remains near personal baseline "
                f"(change score {change_score:.2f}; {details}){stale_note}."
            )
        return (
            f"Sustained behavioural shift observed ({state.value}, "
            f"change score {change_score:.2f}; {details}){stale_note}."
        )


__all__ = [
    "BehaviouralAnalyzer",
    "BehaviouralExplanation",
]
