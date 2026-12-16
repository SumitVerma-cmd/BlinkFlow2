"""Eye activity and blink detection module for BlinkFlow.

Processes temporal eye landmarks and optional MediaPipe FaceLandmarker eye
blendshape scores strictly in memory to compute Eye Aspect Ratio (EAR),
validated multi-frame blink events, rolling blink rate per minute, mean blink
duration, PERCLOS, and measurement confidence using ``blinkflow.models.EyeActivity``.

All outputs represent observable eye-opening and blink metrics only. Lower or
higher blink frequencies are never interpreted as medical diagnoses or proof of
eye strain.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
import math
import threading
from typing import Any, Sequence

from blinkflow.config import AnalysisWindowConfig, VisionProcessingConfig
from blinkflow.models import EyeActivity, SensorStatus
from blinkflow.vision.face_tracker import EyeBlendshapes, FaceTrackingOutput

_MIN_EYE_POINTS = 6
_MIN_HORIZONTAL_SPAN = 1e-6
_MIN_RATE_SPAN_SEC = 1.0


def _validate_utc_timestamp(timestamp: datetime) -> datetime:
    """Validate that a timestamp is timezone-aware and normalize to UTC."""
    if not isinstance(timestamp, datetime):
        raise TypeError("timestamp must be a datetime instance.")
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC).")
    if timestamp.tzinfo != timezone.utc:
        return timestamp.astimezone(timezone.utc)
    return timestamp


def _validate_unit_float(value: float, name: str, *, strictly_positive: bool = False) -> float:
    """Validate a finite float in [0.0, 1.0] (or (0.0, 1.0])."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite.")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0.0.")
    if fval < 0.0 or fval > 1.0:
        raise ValueError(f"{name} must be within [0.0, 1.0].")
    return fval


def _compute_ear(landmarks: Sequence[Any] | None) -> float | None:
    """Compute clamped 6-point Eye Aspect Ratio (EAR) in ``[0.0, 1.0]`` or ``None``."""
    if landmarks is None or len(landmarks) != _MIN_EYE_POINTS:
        return None

    pts: list[tuple[float, float]] = []
    for pt in landmarks:
        if not isinstance(pt, (tuple, list)) or len(pt) < 2:
            return None
        x, y = pt[0], pt[1]
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
        ):
            return None
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return None
        pts.append((fx, fy))

    horizontal = math.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1])
    if not math.isfinite(horizontal) or horizontal <= _MIN_HORIZONTAL_SPAN:
        return None

    vertical_1 = math.hypot(pts[1][0] - pts[5][0], pts[1][1] - pts[5][1])
    vertical_2 = math.hypot(pts[2][0] - pts[4][0], pts[2][1] - pts[4][1])
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    if not math.isfinite(ear):
        return None
    return max(0.0, min(1.0, ear))


def _extract_blink_blendshape_score(
    eye_blendshapes: EyeBlendshapes | None,
) -> float | None:
    """Compute mean MediaPipe ``eyeBlinkLeft`` / ``eyeBlinkRight`` score in ``[0, 1]``."""
    if eye_blendshapes is None:
        return None

    scores: list[float] = []
    for raw in (eye_blendshapes.eye_blink_left, eye_blendshapes.eye_blink_right):
        if raw is not None and not isinstance(raw, bool) and isinstance(raw, (int, float)):
            fval = float(raw)
            if math.isfinite(fval):
                scores.append(max(0.0, min(1.0, fval)))

    if not scores:
        return None
    return sum(scores) / len(scores)


class EyeAnalyzer:
    """Temporal eye-opening and blink detector consuming ``FaceTracker`` outputs.

    Uses exponential moving average smoothing, hysteresis thresholding,
    multi-frame closure confirmation, duration bounds, and a refractory cooldown
    to avoid counting single-frame noise or oscillating boundaries as blinks.
    """

    def __init__(
        self,
        vision_config: VisionProcessingConfig,
        window_config: AnalysisWindowConfig,
        *,
        smoothing_alpha: float = 0.55,
        ear_hysteresis: float = 0.03,
        refractory_period_ms: float = 120.0,
        min_closed_frames: int = 2,
        blendshape_blink_threshold: float = 0.55,
    ) -> None:
        """Initialize the eye activity analyzer.

        Args:
            vision_config: Threshold and blink duration settings.
            window_config: Rolling window lengths for blink rate and PERCLOS.
            smoothing_alpha: EMA smoothing factor in ``(0.0, 1.0]`` applied to
                EAR and blendshape signals to damp single-frame jitter.
            ear_hysteresis: Reopen margin above ``ear_blink_threshold`` required
                before ending a closure event (prevents boundary double-counting).
            refractory_period_ms: Minimum cooldown (ms) after a recorded blink
                before another blink can be recorded.
            min_closed_frames: Minimum consecutive closed observations required
                to confirm a blink (never classify a single isolated frame).
            blendshape_blink_threshold: MediaPipe ``eyeBlink*`` threshold used
                when blendshapes are supplied alongside landmarks.

        Raises:
            TypeError: If configuration objects or parameters have invalid types.
            ValueError: If numeric tuning parameters violate bounds.
        """
        if not isinstance(vision_config, VisionProcessingConfig):
            raise TypeError("vision_config must be a VisionProcessingConfig instance.")
        if not isinstance(window_config, AnalysisWindowConfig):
            raise TypeError("window_config must be an AnalysisWindowConfig instance.")
        if isinstance(min_closed_frames, bool) or not isinstance(min_closed_frames, int):
            raise TypeError("min_closed_frames must be an integer.")
        if min_closed_frames < 2:
            raise ValueError(
                "min_closed_frames must be >= 2 so blinks are never classified from a single frame."
            )
        if isinstance(refractory_period_ms, bool) or not isinstance(
            refractory_period_ms, (int, float)
        ):
            raise TypeError("refractory_period_ms must be a real number.")
        if not math.isfinite(float(refractory_period_ms)) or float(refractory_period_ms) < 0.0:
            raise ValueError("refractory_period_ms must be finite and >= 0.0.")

        self._vision_config = vision_config
        self._window_config = window_config
        self._smoothing_alpha = _validate_unit_float(
            smoothing_alpha, "smoothing_alpha", strictly_positive=True
        )
        self._ear_hysteresis = _validate_unit_float(ear_hysteresis, "ear_hysteresis")
        self._refractory_period_ms = float(refractory_period_ms)
        self._min_closed_frames = min_closed_frames
        self._blendshape_blink_threshold = _validate_unit_float(
            blendshape_blink_threshold, "blendshape_blink_threshold", strictly_positive=True
        )

        self._lock = threading.Lock()
        self._smoothed_ear: float | None = None
        self._smoothed_blink_score: float | None = None
        self._in_closure: bool = False
        self._closure_start_ts: datetime | None = None
        self._closed_frame_count: int = 0
        self._last_valid_ts: datetime | None = None
        self._last_blink_end_ts: datetime | None = None

        self._observation_timestamps: deque[datetime] = deque()
        self._blink_events: deque[tuple[datetime, float]] = deque()
        self._perclos_samples: deque[tuple[datetime, bool]] = deque()
        self._frame_health_history: deque[tuple[datetime, bool]] = deque()

    def analyze(
        self,
        left_eye_landmarks: tuple[tuple[float, float], ...] | None,
        right_eye_landmarks: tuple[tuple[float, float], ...] | None,
        timestamp: datetime,
        status: SensorStatus,
        *,
        eye_blendshapes: EyeBlendshapes | None = None,
        tracking_confidence: float | None = None,
    ) -> EyeActivity:
        """Analyze one observation of eye landmarks and optional blendshapes.

        Args:
            left_eye_landmarks: Normalized 6-point left-eye contour or ``None``.
            right_eye_landmarks: Normalized 6-point right-eye contour or ``None``.
            timestamp: Timezone-aware UTC timestamp for the observation.
            status: Upstream capture/tracking ``SensorStatus``.
            eye_blendshapes: Optional MediaPipe ``EyeBlendshapes`` from
                ``FaceTracker``.
            tracking_confidence: Optional upstream tracking confidence in
                ``[0.0, 1.0]``.

        Returns:
            Immutable ``EyeActivity`` with finite metrics and ``None`` for any
            unavailable values.

        Raises:
            ValueError: If ``timestamp`` is timezone-naive.
            TypeError: If ``timestamp`` or ``status`` has an invalid type.
        """
        utc_ts = _validate_utc_timestamp(timestamp)
        if not isinstance(status, SensorStatus):
            raise TypeError("status must be a SensorStatus enum.")

        validated_tracking_conf: float | None = None
        if tracking_confidence is not None:
            validated_tracking_conf = _validate_unit_float(
                tracking_confidence, "tracking_confidence"
            )

        with self._lock:
            self._prune_windows(utc_ts)

            # Hardware/pipeline inactive states never fabricate metrics.
            if status in (
                SensorStatus.UNAVAILABLE,
                SensorStatus.DISABLED,
                SensorStatus.PAUSED,
                SensorStatus.PERMISSION_DENIED,
                SensorStatus.DEVICE_BUSY,
                SensorStatus.ERROR,
                SensorStatus.NO_CONSENT,
            ):
                self._clear_closure_state()
                self._frame_health_history.append((utc_ts, False))
                return EyeActivity(
                    timestamp=utc_ts,
                    status=status,
                    confidence=0.0,
                )

            ear_left = _compute_ear(left_eye_landmarks)
            ear_right = _compute_ear(right_eye_landmarks)
            raw_blink_score = _extract_blink_blendshape_score(eye_blendshapes)

            if ear_left is not None and ear_right is not None:
                ear_mean: float | None = (ear_left + ear_right) * 0.5
            elif ear_left is not None:
                ear_mean = ear_left
            elif ear_right is not None:
                ear_mean = ear_right
            else:
                ear_mean = None

            # Missing face or both eyes missing -> handle missing frame safely.
            if status == SensorStatus.FACE_NOT_DETECTED or (
                ear_mean is None and raw_blink_score is None
            ):
                self._handle_missing_observation(utc_ts)
                rolling = self._compute_rolling_metrics(utc_ts)
                missing_status = (
                    status
                    if status in (SensorStatus.FACE_NOT_DETECTED, SensorStatus.OCCLUDED)
                    else SensorStatus.OCCLUDED
                )
                return EyeActivity(
                    timestamp=utc_ts,
                    status=missing_status,
                    ear_left=None,
                    ear_right=None,
                    ear_mean=None,
                    blink_detected=None,
                    blink_count=rolling["blink_count"],
                    blink_rate_per_min=rolling["blink_rate_per_min"],
                    mean_blink_duration_ms=rolling["mean_blink_duration_ms"],
                    perclos=rolling["perclos"],
                    confidence=0.0,
                )

            # Reset interrupted closure if a large gap or backward clock jump occurred.
            if self._last_valid_ts is not None:
                gap_ms = (utc_ts - self._last_valid_ts).total_seconds() * 1000.0
                if gap_ms < 0.0 or gap_ms > self._vision_config.max_blink_duration_ms:
                    self._clear_closure_state()
                    self._smoothed_ear = None
                    self._smoothed_blink_score = None

            # Temporal EMA smoothing.
            if ear_mean is not None:
                if self._smoothed_ear is None:
                    self._smoothed_ear = ear_mean
                else:
                    self._smoothed_ear = (
                        self._smoothing_alpha * ear_mean
                        + (1.0 - self._smoothing_alpha) * self._smoothed_ear
                    )
            if raw_blink_score is not None:
                if self._smoothed_blink_score is None:
                    self._smoothed_blink_score = raw_blink_score
                else:
                    self._smoothed_blink_score = (
                        self._smoothing_alpha * raw_blink_score
                        + (1.0 - self._smoothing_alpha) * self._smoothed_blink_score
                    )

            self._last_valid_ts = utc_ts
            self._observation_timestamps.append(utc_ts)
            self._frame_health_history.append((utc_ts, True))

            if ear_mean is not None:
                is_perclos_closed = ear_mean <= self._vision_config.perclos_ear_threshold
            else:
                is_perclos_closed = (
                    raw_blink_score is not None
                    and raw_blink_score >= self._blendshape_blink_threshold
                )
            self._perclos_samples.append((utc_ts, is_perclos_closed))

            blink_detected = self._update_blink_state_machine(utc_ts)
            rolling = self._compute_rolling_metrics(utc_ts)

            both_eyes_valid = ear_left is not None and ear_right is not None
            effective_status = (
                SensorStatus.OCCLUDED
                if (status == SensorStatus.OCCLUDED or not both_eyes_valid)
                else SensorStatus.ACTIVE
            )
            confidence = self._compute_confidence(
                ear_left=ear_left,
                ear_right=ear_right,
                has_blendshapes=raw_blink_score is not None,
                tracking_confidence=validated_tracking_conf,
                effective_status=effective_status,
            )

            return EyeActivity(
                timestamp=utc_ts,
                status=effective_status,
                ear_left=round(ear_left, 4) if ear_left is not None else None,
                ear_right=round(ear_right, 4) if ear_right is not None else None,
                ear_mean=round(ear_mean, 4) if ear_mean is not None else None,
                blink_detected=blink_detected,
                blink_count=rolling["blink_count"],
                blink_rate_per_min=rolling["blink_rate_per_min"],
                mean_blink_duration_ms=rolling["mean_blink_duration_ms"],
                perclos=rolling["perclos"],
                confidence=confidence,
            )

    def analyze_tracking(self, tracking_output: FaceTrackingOutput) -> EyeActivity:
        """Analyze a ``FaceTrackingOutput`` directly from ``FaceTracker``.

        Args:
            tracking_output: Output returned by ``FaceTracker.process_frame()``
                or ``FaceTracker.get_latest_features()``.

        Returns:
            ``EyeActivity`` populated from landmarks, eye blendshapes, and
            tracking confidence.

        Raises:
            TypeError: If ``tracking_output`` is not a ``FaceTrackingOutput``.
        """
        if not isinstance(tracking_output, FaceTrackingOutput):
            raise TypeError("tracking_output must be a FaceTrackingOutput instance.")

        return self.analyze(
            left_eye_landmarks=tracking_output.left_eye_landmarks,
            right_eye_landmarks=tracking_output.right_eye_landmarks,
            timestamp=tracking_output.timestamp,
            status=tracking_output.status,
            eye_blendshapes=tracking_output.eye_blendshapes,
            tracking_confidence=tracking_output.confidence,
        )

    def reset(self) -> None:
        """Clear all rolling blink windows, smoothing state, and closure buffers."""
        with self._lock:
            self._smoothed_ear = None
            self._smoothed_blink_score = None
            self._clear_closure_state()
            self._last_valid_ts = None
            self._last_blink_end_ts = None
            self._observation_timestamps.clear()
            self._blink_events.clear()
            self._perclos_samples.clear()
            self._frame_health_history.clear()

    def _clear_closure_state(self) -> None:
        """Reset active blink-closure tracking."""
        self._in_closure = False
        self._closure_start_ts = None
        self._closed_frame_count = 0

    def _handle_missing_observation(self, utc_ts: datetime) -> None:
        """Update state cleanly when a frame is dropped or face/eyes are absent."""
        self._frame_health_history.append((utc_ts, False))
        if self._in_closure and self._last_valid_ts is not None:
            gap_ms = (utc_ts - self._last_valid_ts).total_seconds() * 1000.0
            if gap_ms > self._vision_config.max_blink_duration_ms:
                self._clear_closure_state()
                self._smoothed_ear = None
                self._smoothed_blink_score = None

    def _is_eye_closed_frame(self) -> tuple[bool, bool]:
        """Determine (is_closed_entry, is_reopened) using smoothed signals and hysteresis."""
        close_ear_thresh = self._vision_config.ear_blink_threshold
        open_ear_thresh = min(0.95, close_ear_thresh + self._ear_hysteresis)
        close_blend_thresh = self._blendshape_blink_threshold
        open_blend_thresh = max(0.05, close_blend_thresh - 0.20)

        ear = self._smoothed_ear
        blend = self._smoothed_blink_score

        if ear is not None and blend is not None:
            is_closed = (ear <= close_ear_thresh) or (
                blend >= close_blend_thresh and ear <= close_ear_thresh + 0.06
            )
            is_reopened = (ear >= open_ear_thresh) and (blend <= open_blend_thresh)
            return is_closed, is_reopened

        if ear is not None:
            return ear <= close_ear_thresh, ear >= open_ear_thresh

        if blend is not None:
            return blend >= close_blend_thresh, blend <= open_blend_thresh

        return False, True

    def _update_blink_state_machine(self, utc_ts: datetime) -> bool:
        """Advance multi-frame blink state machine and return True if a blink completed."""
        is_closed, is_reopened = self._is_eye_closed_frame()

        if not self._in_closure:
            if is_closed:
                self._in_closure = True
                self._closure_start_ts = utc_ts
                self._closed_frame_count = 1
            return False

        if not is_reopened:
            if is_closed:
                self._closed_frame_count += 1
            return False

        # Eye reopened -> validate candidate blink event.
        closure_start = self._closure_start_ts
        closed_frames = self._closed_frame_count
        self._clear_closure_state()

        if closure_start is None or closed_frames < self._min_closed_frames:
            return False

        duration_ms = (utc_ts - closure_start).total_seconds() * 1000.0
        if (
            duration_ms < self._vision_config.min_blink_duration_ms
            or duration_ms > self._vision_config.max_blink_duration_ms
        ):
            return False

        if self._last_blink_end_ts is not None:
            since_last_ms = (utc_ts - self._last_blink_end_ts).total_seconds() * 1000.0
            if since_last_ms < self._refractory_period_ms:
                return False

        self._last_blink_end_ts = utc_ts
        self._blink_events.append((utc_ts, duration_ms))
        return True

    def _prune_windows(self, utc_ts: datetime) -> None:
        """Drop observations and blink events outside configured rolling windows."""
        blink_cutoff = utc_ts - timedelta(seconds=self._window_config.blink_rate_window_sec)
        perclos_cutoff = utc_ts - timedelta(seconds=self._window_config.perclos_window_sec)

        while self._blink_events and self._blink_events[0][0] < blink_cutoff:
            self._blink_events.popleft()
        while self._observation_timestamps and self._observation_timestamps[0] < blink_cutoff:
            self._observation_timestamps.popleft()
        while self._perclos_samples and self._perclos_samples[0][0] < perclos_cutoff:
            self._perclos_samples.popleft()
        while self._frame_health_history and self._frame_health_history[0][0] < blink_cutoff:
            self._frame_health_history.popleft()

    def _compute_rolling_metrics(self, utc_ts: datetime) -> dict[str, Any]:
        """Compute rolling blink count, rate per minute, duration, and PERCLOS."""
        if not self._observation_timestamps:
            return {
                "blink_count": None,
                "blink_rate_per_min": None,
                "mean_blink_duration_ms": None,
                "perclos": None,
            }

        blink_count = len(self._blink_events)
        elapsed_span_sec = max(
            0.0, (utc_ts - self._observation_timestamps[0]).total_seconds()
        )

        blink_rate_per_min: float | None = None
        if len(self._observation_timestamps) >= 2 and elapsed_span_sec >= _MIN_RATE_SPAN_SEC:
            effective_span = min(
                self._window_config.blink_rate_window_sec,
                elapsed_span_sec,
            )
            blink_rate_per_min = round(blink_count * (60.0 / effective_span), 3)

        mean_blink_duration_ms: float | None = None
        if self._blink_events:
            mean_blink_duration_ms = round(
                sum(duration for _, duration in self._blink_events) / len(self._blink_events),
                2,
            )

        perclos: float | None = None
        if self._perclos_samples:
            closed_count = sum(1 for _, closed in self._perclos_samples if closed)
            perclos = round(closed_count / len(self._perclos_samples), 4)

        return {
            "blink_count": blink_count,
            "blink_rate_per_min": blink_rate_per_min,
            "mean_blink_duration_ms": mean_blink_duration_ms,
            "perclos": perclos,
        }

    def _compute_confidence(
        self,
        *,
        ear_left: float | None,
        ear_right: float | None,
        has_blendshapes: bool,
        tracking_confidence: float | None,
        effective_status: SensorStatus,
    ) -> float:
        """Estimate observation confidence in ``[0.0, 1.0]`` from signal quality."""
        both_eyes = ear_left is not None and ear_right is not None
        if both_eyes:
            eye_coverage_factor = 1.0
            asymmetry = abs(ear_left - ear_right)  # type: ignore[operator]
            symmetry_factor = 1.0 - min(0.25, max(0.0, asymmetry - 0.08) * 1.5)
        elif ear_left is not None or ear_right is not None:
            eye_coverage_factor = 0.55
            symmetry_factor = 0.85
        elif has_blendshapes:
            eye_coverage_factor = 0.5
            symmetry_factor = 0.85
        else:
            return 0.0

        if self._frame_health_history:
            valid_frames = sum(1 for _, ok in self._frame_health_history if ok)
            continuity_factor = 0.5 + 0.5 * (valid_frames / len(self._frame_health_history))
        else:
            continuity_factor = 1.0

        base_conf = eye_coverage_factor * symmetry_factor * continuity_factor
        if tracking_confidence is not None:
            base_conf = min(base_conf, 0.35 + 0.65 * tracking_confidence)

        if effective_status == SensorStatus.OCCLUDED:
            base_conf = min(base_conf, 0.65)

        return round(max(0.0, min(1.0, base_conf)), 4)


__all__ = ["EyeAnalyzer"]
