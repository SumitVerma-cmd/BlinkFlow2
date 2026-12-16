"""Validation tests for ``blinkflow.config``."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from blinkflow.config import (
    AnalysisWindowConfig,
    BlinkFlowConfig,
    CalibrationConfig,
    ConfidenceConfig,
    DatabaseConfig,
    NotificationConfig,
    PrivacyConfig,
    VisionProcessingConfig,
    WebcamConfig,
    default_config,
)


def test_default_config_values_and_immutability() -> None:
    cfg = default_config()

    assert cfg.webcam.camera_index == 0
    assert cfg.webcam.capture_fps == 30.0
    assert cfg.vision.processing_fps == 12.0
    assert cfg.calibration.min_samples == 30
    assert cfg.confidence.min_vision_confidence == 0.5
    assert cfg.windows.blink_rate_window_sec == 60.0
    assert cfg.notifications.cooldown_sec == 300.0
    assert cfg.database.db_path == Path("data/blinkflow.db")

    # Privacy defaults
    assert cfg.privacy.keyboard_monitoring_default_enabled is False
    assert cfg.privacy.require_explicit_typing_consent is True
    assert cfg.privacy.in_memory_frames_only is True
    assert cfg.privacy.allow_frame_disk_storage is False
    assert cfg.privacy.allow_external_network_transmission is False
    assert cfg.privacy.store_typed_characters is False
    assert cfg.privacy.auto_start_monitoring is False

    with pytest.raises(FrozenInstanceError):
        cfg.vision = VisionProcessingConfig(processing_fps=10.0)  # type: ignore[misc]


def test_from_base_dir_anchors_paths() -> None:
    base = Path("/opt/blinkflow_workspace")
    cfg = BlinkFlowConfig.from_base_dir(base)

    assert cfg.webcam.face_landmarker_model_path == base / "assets" / "face_landmarker.task"
    assert cfg.database.db_path == base / "data" / "blinkflow.db"


def test_string_paths_coerced_and_empty_paths_rejected() -> None:
    db_cfg = DatabaseConfig(db_path=":memory:")
    assert db_cfg.db_path == Path(":memory:")

    with pytest.raises(ValueError, match="empty"):
        DatabaseConfig(db_path="   ")
    with pytest.raises(ValueError, match="empty"):
        WebcamConfig(face_landmarker_model_path="")
    with pytest.raises(ValueError, match="empty"):
        BlinkFlowConfig.from_base_dir("   ")


def test_privacy_invariants_cannot_be_weakened() -> None:
    with pytest.raises(ValueError, match="keyboard_monitoring_default_enabled"):
        PrivacyConfig(keyboard_monitoring_default_enabled=True)
    with pytest.raises(ValueError, match="require_explicit_typing_consent"):
        PrivacyConfig(require_explicit_typing_consent=False)
    with pytest.raises(ValueError, match="in_memory_frames_only"):
        PrivacyConfig(in_memory_frames_only=False)
    with pytest.raises(ValueError, match="allow_frame_disk_storage"):
        PrivacyConfig(allow_frame_disk_storage=True)
    with pytest.raises(ValueError, match="allow_external_network_transmission"):
        PrivacyConfig(allow_external_network_transmission=True)
    with pytest.raises(ValueError, match="store_typed_characters"):
        PrivacyConfig(store_typed_characters=True)


@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_config_values_rejected(bad_float: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        VisionProcessingConfig(processing_fps=bad_float)
    with pytest.raises(ValueError, match="finite"):
        ConfidenceConfig(min_vision_confidence=bad_float)
    with pytest.raises(ValueError, match="finite"):
        NotificationConfig(cooldown_sec=bad_float)


def test_bounds_type_and_cross_field_validation() -> None:
    with pytest.raises(ValueError):
        WebcamConfig(camera_index=-1)
    with pytest.raises(TypeError):
        WebcamConfig(camera_index=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VisionProcessingConfig(min_blink_duration_ms=200.0, max_blink_duration_ms=150.0)
    with pytest.raises(ValueError):
        CalibrationConfig(ema_alpha=0.0)
    with pytest.raises(ValueError):
        ConfidenceConfig(min_analysis_confidence=1.5)
    with pytest.raises(ValueError):
        AnalysisWindowConfig(
            intelligence_tick_sec=10.0,
            telemetry_flush_interval_sec=5.0,
        )
    with pytest.raises(ValueError):
        NotificationConfig(advisory_break_sec=60, recommended_break_sec=30)
    with pytest.raises(ValueError, match="processing_fps cannot exceed"):
        BlinkFlowConfig(
            webcam=WebcamConfig(capture_fps=10.0),
            vision=VisionProcessingConfig(processing_fps=15.0),
        )
