"""Centralized, typed configuration system for BlinkFlow.

Every subsystem reads tunable settings from ``BlinkFlowConfig`` rather than
hard-coding thresholds, sampling rates, cooldowns, or file paths. All fields
are immutable, typed, documented, and validated on construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path


def _validate_finite_float(
    value: float,
    field_name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
    strictly_less_than_one: bool = False,
) -> None:
    """Validate that a required float is finite and within expected bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number.")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite (got {value!r}).")
    if strictly_positive and value <= 0.0:
        raise ValueError(f"{field_name} must be > 0 (got {value}).")
    if strictly_less_than_one and value >= 1.0:
        raise ValueError(f"{field_name} must be < 1.0 (got {value}).")
    if min_value is not None and value < min_value:
        raise ValueError(f"{field_name} must be >= {min_value} (got {value}).")
    if max_value is not None and value > max_value:
        raise ValueError(f"{field_name} must be <= {max_value} (got {value}).")


def _validate_int(
    value: int,
    field_name: str,
    *,
    min_value: int | None = None,
    strictly_positive: bool = False,
) -> None:
    """Validate that a required integer is not a bool and satisfies bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer.")
    if strictly_positive and value <= 0:
        raise ValueError(f"{field_name} must be > 0 (got {value}).")
    if min_value is not None and value < min_value:
        raise ValueError(f"{field_name} must be >= {min_value} (got {value}).")


def _normalize_path(value: Path | str, field_name: str) -> Path:
    """Validate and coerce a filesystem path setting to ``Path``."""
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} cannot be empty.")
        return Path(stripped)
    if isinstance(value, Path):
        if not str(value).strip():
            raise ValueError(f"{field_name} cannot be empty.")
        return value
    raise TypeError(f"{field_name} must be a Path or non-empty str.")


@dataclass(frozen=True)
class WebcamConfig:
    """Webcam capture and local MediaPipe model asset settings.

    Attributes:
        camera_index: Zero-based OpenCV camera device index.
        frame_width: Requested capture width in pixels.
        frame_height: Requested capture height in pixels.
        capture_fps: Target hardware capture frame rate (frames per second).
        open_timeout_sec: Maximum time allowed when opening the camera device.
        read_retry_limit: Consecutive empty frame reads before flagging an error.
        reconnect_backoff_sec: Wait interval before attempting camera recovery.
        face_landmarker_model_path: Local path to the MediaPipe FaceLandmarker
            ``.task`` model file.
    """

    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    capture_fps: float = 30.0
    open_timeout_sec: float = 5.0
    read_retry_limit: int = 5
    reconnect_backoff_sec: float = 2.0
    face_landmarker_model_path: Path = Path("assets/face_landmarker.task")

    def __post_init__(self) -> None:
        _validate_int(self.camera_index, "camera_index", min_value=0)
        _validate_int(self.frame_width, "frame_width", strictly_positive=True)
        _validate_int(self.frame_height, "frame_height", strictly_positive=True)
        _validate_finite_float(
            self.capture_fps,
            "capture_fps",
            strictly_positive=True,
            max_value=120.0,
        )
        _validate_finite_float(
            self.open_timeout_sec, "open_timeout_sec", strictly_positive=True
        )
        _validate_int(self.read_retry_limit, "read_retry_limit", min_value=0)
        _validate_finite_float(
            self.reconnect_backoff_sec,
            "reconnect_backoff_sec",
            strictly_positive=True,
        )
        object.__setattr__(
            self,
            "face_landmarker_model_path",
            _normalize_path(
                self.face_landmarker_model_path, "face_landmarker_model_path"
            ),
        )


@dataclass(frozen=True)
class VisionProcessingConfig:
    """Vision sampling rate and eye/blink detection parameters.

    Attributes:
        processing_fps: Target frame rate for MediaPipe inference and eye
            analysis, decoupled from camera capture FPS and UI rendering.
        ear_blink_threshold: Eye Aspect Ratio threshold below which an eye is
            considered closed for blink detection.
        min_blink_duration_ms: Minimum closure duration (ms) counted as a blink.
        max_blink_duration_ms: Maximum closure duration (ms) for a single blink
            before being treated as prolonged closure.
        perclos_ear_threshold: Eye Aspect Ratio threshold used for PERCLOS
            eye-closure proportion calculations.
    """

    processing_fps: float = 12.0
    ear_blink_threshold: float = 0.21
    min_blink_duration_ms: float = 60.0
    max_blink_duration_ms: float = 500.0
    perclos_ear_threshold: float = 0.20

    def __post_init__(self) -> None:
        _validate_finite_float(
            self.processing_fps,
            "processing_fps",
            strictly_positive=True,
            max_value=60.0,
        )
        _validate_finite_float(
            self.ear_blink_threshold,
            "ear_blink_threshold",
            strictly_positive=True,
            strictly_less_than_one=True,
        )
        _validate_finite_float(
            self.min_blink_duration_ms,
            "min_blink_duration_ms",
            strictly_positive=True,
        )
        _validate_finite_float(
            self.max_blink_duration_ms,
            "max_blink_duration_ms",
            strictly_positive=True,
        )
        if self.max_blink_duration_ms <= self.min_blink_duration_ms:
            raise ValueError(
                "max_blink_duration_ms must be greater than min_blink_duration_ms."
            )
        _validate_finite_float(
            self.perclos_ear_threshold,
            "perclos_ear_threshold",
            strictly_positive=True,
            strictly_less_than_one=True,
        )


@dataclass(frozen=True)
class CalibrationConfig:
    """Personal baseline calibration parameters and cold-start priors.

    Attributes:
        min_samples: Minimum valid observation samples required before marking
            a personal baseline as calibrated.
        warmup_duration_sec: Minimum active observation duration (seconds)
            recommended for initial baseline stabilization.
        ema_alpha: Exponential moving average smoothing factor in ``(0, 1]``
            for online baseline updates.
        max_baseline_age_hours: Age in hours after which an un-updated baseline
            is marked stale.
        cold_start_blink_rate_per_min: Fallback reference blink rate used only
            before personal calibration matures.
        cold_start_ear: Fallback reference Eye Aspect Ratio prior to calibration.
        cold_start_iki_ms: Fallback reference inter-key interval (ms) prior to
            typing calibration.
    """

    min_samples: int = 30
    warmup_duration_sec: float = 60.0
    ema_alpha: float = 0.1
    max_baseline_age_hours: float = 168.0
    cold_start_blink_rate_per_min: float = 15.0
    cold_start_ear: float = 0.28
    cold_start_iki_ms: float = 220.0

    def __post_init__(self) -> None:
        _validate_int(self.min_samples, "min_samples", min_value=1)
        _validate_finite_float(
            self.warmup_duration_sec, "warmup_duration_sec", strictly_positive=True
        )
        _validate_finite_float(
            self.ema_alpha,
            "ema_alpha",
            strictly_positive=True,
            max_value=1.0,
        )
        _validate_finite_float(
            self.max_baseline_age_hours,
            "max_baseline_age_hours",
            strictly_positive=True,
        )
        _validate_finite_float(
            self.cold_start_blink_rate_per_min,
            "cold_start_blink_rate_per_min",
            strictly_positive=True,
        )
        _validate_finite_float(
            self.cold_start_ear,
            "cold_start_ear",
            strictly_positive=True,
            strictly_less_than_one=True,
        )
        _validate_finite_float(
            self.cold_start_iki_ms, "cold_start_iki_ms", strictly_positive=True
        )


@dataclass(frozen=True)
class ConfidenceConfig:
    """Minimum measurement confidence thresholds in ``[0.0, 1.0]``.

    Attributes:
        min_vision_confidence: Minimum confidence required to incorporate eye
            activity measurements into baseline or behavioural analysis.
        min_pose_confidence: Minimum confidence required to incorporate
            approximate head orientation indicators.
        min_typing_confidence: Minimum confidence required to incorporate
            consent-gated typing cadence summaries.
        min_analysis_confidence: Minimum overall confidence required before
            triggering adaptive behavioural break advisories.
    """

    min_vision_confidence: float = 0.5
    min_pose_confidence: float = 0.5
    min_typing_confidence: float = 0.5
    min_analysis_confidence: float = 0.4

    def __post_init__(self) -> None:
        _validate_finite_float(
            self.min_vision_confidence,
            "min_vision_confidence",
            min_value=0.0,
            max_value=1.0,
        )
        _validate_finite_float(
            self.min_pose_confidence,
            "min_pose_confidence",
            min_value=0.0,
            max_value=1.0,
        )
        _validate_finite_float(
            self.min_typing_confidence,
            "min_typing_confidence",
            min_value=0.0,
            max_value=1.0,
        )
        _validate_finite_float(
            self.min_analysis_confidence,
            "min_analysis_confidence",
            min_value=0.0,
            max_value=1.0,
        )


@dataclass(frozen=True)
class AnalysisWindowConfig:
    """Rolling aggregation windows, loop ticks, and behavioural thresholds.

    Attributes:
        blink_rate_window_sec: Rolling time window (seconds) for blink rate.
        perclos_window_sec: Rolling time window (seconds) for PERCLOS.
        typing_window_sec: Rolling time window (seconds) for typing cadence.
        intelligence_tick_sec: Interval (seconds) between coordinator updates to
            baseline, behavioural analyzer, and break scheduler.
        telemetry_flush_interval_sec: Interval (seconds) between SQLite writes
            of aggregated numerical telemetry.
        dashboard_refresh_sec: Suggested Streamlit UI snapshot polling cadence.
        low_blink_ratio_threshold: Ratio of observed blink rate to personal
            baseline below which a low-blink trend is flagged.
        posture_drift_threshold_deg: Approximate angular head orientation shift
            (degrees) from baseline before flagging posture drift.
        prolonged_session_sec: Continuous screen time (seconds) before flagging
            a prolonged-session indicator.
    """

    blink_rate_window_sec: float = 60.0
    perclos_window_sec: float = 60.0
    typing_window_sec: float = 60.0
    intelligence_tick_sec: float = 2.0
    telemetry_flush_interval_sec: float = 15.0
    dashboard_refresh_sec: float = 2.0
    low_blink_ratio_threshold: float = 0.7
    posture_drift_threshold_deg: float = 15.0
    prolonged_session_sec: float = 1200.0

    def __post_init__(self) -> None:
        _validate_finite_float(
            self.blink_rate_window_sec,
            "blink_rate_window_sec",
            strictly_positive=True,
        )
        _validate_finite_float(
            self.perclos_window_sec, "perclos_window_sec", strictly_positive=True
        )
        _validate_finite_float(
            self.typing_window_sec, "typing_window_sec", strictly_positive=True
        )
        _validate_finite_float(
            self.intelligence_tick_sec,
            "intelligence_tick_sec",
            strictly_positive=True,
        )
        _validate_finite_float(
            self.telemetry_flush_interval_sec,
            "telemetry_flush_interval_sec",
            strictly_positive=True,
        )
        if self.telemetry_flush_interval_sec < self.intelligence_tick_sec:
            raise ValueError(
                "telemetry_flush_interval_sec must be >= intelligence_tick_sec."
            )
        _validate_finite_float(
            self.dashboard_refresh_sec,
            "dashboard_refresh_sec",
            strictly_positive=True,
        )
        _validate_finite_float(
            self.low_blink_ratio_threshold,
            "low_blink_ratio_threshold",
            strictly_positive=True,
            strictly_less_than_one=True,
        )
        _validate_finite_float(
            self.posture_drift_threshold_deg,
            "posture_drift_threshold_deg",
            strictly_positive=True,
            max_value=180.0,
        )
        _validate_finite_float(
            self.prolonged_session_sec,
            "prolonged_session_sec",
            strictly_positive=True,
        )


@dataclass(frozen=True)
class NotificationConfig:
    """Break recommendation pacing and notification cooldown settings.

    Attributes:
        cooldown_sec: Minimum cooldown (seconds) between consecutive break
            notifications after dismissal or completion.
        snooze_duration_sec: Delay (seconds) applied when a user snoozes a
            break prompt.
        advisory_break_sec: Suggested micro-break duration (seconds) for mild
            advisories (e.g., 20-second eye rest).
        recommended_break_sec: Suggested break duration (seconds) for full break
            recommendations.
        break_interval_sec: Target continuous screen duration (seconds) before
            scheduling a regular wellness break.
        max_break_prompts_per_hour: Upper bound on notification prompts per hour
            to prevent alert fatigue.
    """

    cooldown_sec: float = 300.0
    snooze_duration_sec: float = 300.0
    advisory_break_sec: int = 20
    recommended_break_sec: int = 120
    break_interval_sec: float = 1200.0
    max_break_prompts_per_hour: int = 6

    def __post_init__(self) -> None:
        _validate_finite_float(self.cooldown_sec, "cooldown_sec", min_value=0.0)
        _validate_finite_float(
            self.snooze_duration_sec, "snooze_duration_sec", strictly_positive=True
        )
        _validate_int(
            self.advisory_break_sec, "advisory_break_sec", strictly_positive=True
        )
        _validate_int(
            self.recommended_break_sec,
            "recommended_break_sec",
            strictly_positive=True,
        )
        if self.recommended_break_sec < self.advisory_break_sec:
            raise ValueError(
                "recommended_break_sec must be >= advisory_break_sec."
            )
        _validate_finite_float(
            self.break_interval_sec, "break_interval_sec", strictly_positive=True
        )
        _validate_int(
            self.max_break_prompts_per_hour,
            "max_break_prompts_per_hour",
            min_value=1,
        )


@dataclass(frozen=True)
class DatabaseConfig:
    """Local SQLite persistence settings.

    Attributes:
        db_path: Local filesystem path to the SQLite database file (or
            ``Path(':memory:')`` for ephemeral tests).
        connection_timeout_sec: SQLite busy-wait timeout in seconds.
        enable_wal: Whether to enable SQLite Write-Ahead Logging mode.
        retention_days: Number of days to retain numerical telemetry records.
    """

    db_path: Path = Path("data/blinkflow.db")
    connection_timeout_sec: float = 5.0
    enable_wal: bool = True
    retention_days: int = 30

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "db_path", _normalize_path(self.db_path, "db_path")
        )
        _validate_finite_float(
            self.connection_timeout_sec,
            "connection_timeout_sec",
            strictly_positive=True,
        )
        if not isinstance(self.enable_wal, bool):
            raise TypeError("enable_wal must be a bool.")
        _validate_int(self.retention_days, "retention_days", min_value=1)


@dataclass(frozen=True)
class PrivacyConfig:
    """Non-negotiable privacy defaults and structural guardrails.

    Attributes:
        keyboard_monitoring_default_enabled: Must remain ``False`` so keyboard
            activity monitoring is always disabled until explicit user opt-in.
        require_explicit_typing_consent: Must remain ``True`` to enforce
            explicit consent before starting the typing listener.
        in_memory_frames_only: Must remain ``True``; webcam frames never touch
            disk.
        allow_frame_disk_storage: Must remain ``False``; raw images and facial
            recordings are prohibited.
        allow_external_network_transmission: Must remain ``False``; all sensor
            and biometric processing stays local.
        store_typed_characters: Must remain ``False``; key characters, names,
            or text buffers are never inspected or stored.
        auto_start_monitoring: Controls whether sensors wait in ``Idle`` on app
            launch (default ``False``).
    """

    keyboard_monitoring_default_enabled: bool = False
    require_explicit_typing_consent: bool = True
    in_memory_frames_only: bool = True
    allow_frame_disk_storage: bool = False
    allow_external_network_transmission: bool = False
    store_typed_characters: bool = False
    auto_start_monitoring: bool = False

    def __post_init__(self) -> None:
        bool_fields = (
            ("keyboard_monitoring_default_enabled", self.keyboard_monitoring_default_enabled),
            ("require_explicit_typing_consent", self.require_explicit_typing_consent),
            ("in_memory_frames_only", self.in_memory_frames_only),
            ("allow_frame_disk_storage", self.allow_frame_disk_storage),
            (
                "allow_external_network_transmission",
                self.allow_external_network_transmission,
            ),
            ("store_typed_characters", self.store_typed_characters),
            ("auto_start_monitoring", self.auto_start_monitoring),
        )
        for name, value in bool_fields:
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a bool.")

        if self.keyboard_monitoring_default_enabled:
            raise ValueError(
                "keyboard_monitoring_default_enabled must be False (opt-in required)."
            )
        if not self.require_explicit_typing_consent:
            raise ValueError("require_explicit_typing_consent must be True.")
        if not self.in_memory_frames_only:
            raise ValueError("in_memory_frames_only must be True.")
        if self.allow_frame_disk_storage:
            raise ValueError("allow_frame_disk_storage must be False.")
        if self.allow_external_network_transmission:
            raise ValueError("allow_external_network_transmission must be False.")
        if self.store_typed_characters:
            raise ValueError("store_typed_characters must be False.")


@dataclass(frozen=True)
class BlinkFlowConfig:
    """Root typed configuration object shared across all BlinkFlow subsystems.

    Attributes:
        webcam: Hardware webcam and local MediaPipe model asset configuration.
        vision: Vision processing FPS and blink/PERCLOS detection settings.
        calibration: Personal baseline calibration and cold-start priors.
        confidence: Minimum confidence thresholds per modality.
        windows: Rolling aggregation windows, ticks, and behavioural thresholds.
        notifications: Break recommendation intervals and cooldown settings.
        database: Local SQLite database location and retention settings.
        privacy: Non-negotiable privacy rules and opt-in defaults.
    """

    webcam: WebcamConfig = field(default_factory=WebcamConfig)
    vision: VisionProcessingConfig = field(default_factory=VisionProcessingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    windows: AnalysisWindowConfig = field(default_factory=AnalysisWindowConfig)
    notifications: NotificationConfig = field(default_factory=NotificationConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)

    def __post_init__(self) -> None:
        if self.vision.processing_fps > self.webcam.capture_fps:
            raise ValueError(
                "vision.processing_fps cannot exceed webcam.capture_fps."
            )

    @classmethod
    def from_base_dir(cls, base_dir: Path | str) -> BlinkFlowConfig:
        """Create a default configuration anchored to ``base_dir``."""
        root = _normalize_path(base_dir, "base_dir")
        return cls(
            webcam=WebcamConfig(
                face_landmarker_model_path=root / "assets" / "face_landmarker.task"
            ),
            database=DatabaseConfig(db_path=root / "data" / "blinkflow.db"),
        )


def default_config() -> BlinkFlowConfig:
    """Return a validated ``BlinkFlowConfig`` initialized with default values."""
    return BlinkFlowConfig()


__all__ = [
    "AnalysisWindowConfig",
    "BlinkFlowConfig",
    "CalibrationConfig",
    "ConfidenceConfig",
    "DatabaseConfig",
    "NotificationConfig",
    "PrivacyConfig",
    "VisionProcessingConfig",
    "WebcamConfig",
    "default_config",
]
