"""Vision subsystem adapter bridging capture, tracking, and shared models.

Exposes ``VisionAdapter`` as the primary facade consumed by
``ApplicationController`` in accordance with ``docs/INTERFACES.md``.
All frame buffers are processed strictly in memory and dropped immediately
after inference.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from blinkflow.config import BlinkFlowConfig
from blinkflow.models import EyeActivity, HeadPose, SensorStatus, utc_now
from blinkflow.vision.eye_analyzer import EyeAnalyzer
from blinkflow.vision.face_tracker import FaceTracker
from blinkflow.vision.webcam import WebcamCapture

logger = logging.getLogger(__name__)


class VisionAdapter:
    """Primary Vision subsystem facade consumed by ``ApplicationController``.

    Coordinates ``WebcamCapture``, ``FaceTracker``, and ``EyeAnalyzer`` behind
    a deterministic, non-throwing ``start()`` / ``poll()`` / ``stop()``
    interface returning shared ``EyeActivity`` and ``HeadPose`` models.
    """

    def __init__(
        self,
        config: BlinkFlowConfig,
        *,
        webcam: WebcamCapture | None = None,
        face_tracker: FaceTracker | None = None,
        eye_analyzer: EyeAnalyzer | None = None,
        neutral_calibration_frames: int = 0,
    ) -> None:
        """Initialize the vision pipeline adapter.

        Args:
            config: Validated root ``BlinkFlowConfig``.
            webcam: Optional ``WebcamCapture`` override (primarily for tests).
            face_tracker: Optional ``FaceTracker`` override (primarily for tests).
            eye_analyzer: Optional ``EyeAnalyzer`` override (primarily for tests).
            neutral_calibration_frames: Optional number of initial valid frames
                for automatic neutral head-pose calibration (``0`` disables
                automatic startup calibration).

        Raises:
            TypeError: If ``config`` is not a ``BlinkFlowConfig`` instance.
        """
        if not isinstance(config, BlinkFlowConfig):
            raise TypeError("config must be a BlinkFlowConfig instance.")

        self._config = config
        self._webcam: WebcamCapture = (
            webcam if webcam is not None else WebcamCapture(config.webcam)
        )
        self._face_tracker: FaceTracker = (
            face_tracker
            if face_tracker is not None
            else FaceTracker(
                config.webcam.face_landmarker_model_path,
                neutral_calibration_frames=neutral_calibration_frames,
            )
        )
        self._eye_analyzer: EyeAnalyzer = (
            eye_analyzer
            if eye_analyzer is not None
            else EyeAnalyzer(config.vision, config.windows)
        )

        self._status_lock = threading.Lock()
        self._status: SensorStatus = SensorStatus.DISABLED

    def start(self) -> SensorStatus:
        """Initialize webcam capture and MediaPipe FaceLandmarker cleanly.

        Returns:
            ``SensorStatus.ACTIVE`` only when both hardware capture and model
            initialization succeed; otherwise a structured failure status.
        """
        try:
            self._eye_analyzer.reset()
        except Exception as exc:
            logger.warning("Failed to reset EyeAnalyzer on start: %s", exc)

        try:
            cam_status = self._webcam.open()
        except Exception as exc:
            logger.warning("Unexpected error opening webcam: %s", exc)
            cam_status = SensorStatus.ERROR

        if cam_status != SensorStatus.ACTIVE:
            self._safe_release_webcam()
            self._set_status(cam_status)
            return cam_status

        try:
            tracker_status = self._face_tracker.initialize()
        except Exception as exc:
            logger.warning("Unexpected error initializing FaceTracker: %s", exc)
            tracker_status = SensorStatus.ERROR

        if tracker_status != SensorStatus.ACTIVE:
            self._safe_release_webcam()
            self._safe_close_tracker()
            self._set_status(tracker_status)
            return tracker_status

        self._set_status(SensorStatus.ACTIVE)
        return SensorStatus.ACTIVE

    def poll(self) -> tuple[EyeActivity, HeadPose, SensorStatus]:
        """Capture and analyze one in-memory frame, returning shared models.

        Never raises on dropped frames, occluded faces, or unexpected runtime
        errors; frame references are dropped before returning.
        """
        ts = utc_now()
        current_status = self.get_status()
        if current_status == SensorStatus.DISABLED:
            return (
                EyeActivity(timestamp=ts, status=SensorStatus.DISABLED, confidence=0.0),
                HeadPose(timestamp=ts, status=SensorStatus.DISABLED, confidence=0.0),
                SensorStatus.DISABLED,
            )

        frame_rgb: Any | None = None
        try:
            frame_rgb, cam_status = self._webcam.read_frame()
            if frame_rgb is None:
                eye_activity = self._eye_analyzer.analyze(None, None, ts, cam_status)
                head_pose = HeadPose(
                    timestamp=ts,
                    status=cam_status,
                    confidence=0.0,
                )
                self._set_status(cam_status)
                return eye_activity, head_pose, cam_status

            tracking = self._face_tracker.process_frame(frame_rgb, ts)
            # Drop ephemeral image buffer immediately after inference.
            del frame_rgb
            frame_rgb = None

            eye_activity = self._eye_analyzer.analyze_tracking(tracking)
            pipeline_status = tracking.status
            self._set_status(pipeline_status)
            return eye_activity, tracking.head_pose, pipeline_status
        except Exception as exc:
            logger.warning("Unexpected VisionAdapter poll error: %s", exc)
            self._set_status(SensorStatus.ERROR)
            return (
                EyeActivity(timestamp=ts, status=SensorStatus.ERROR, confidence=0.0),
                HeadPose(timestamp=ts, status=SensorStatus.ERROR, confidence=0.0),
                SensorStatus.ERROR,
            )
        finally:
            frame_rgb = None

    def get_status(self) -> SensorStatus:
        """Return the current thread-safe ``SensorStatus`` of the vision pipeline."""
        with self._status_lock:
            return self._status

    def stop(self) -> None:
        """Idempotently release webcam and FaceLandmarker resources."""
        self._safe_release_webcam()
        self._safe_close_tracker()
        try:
            self._eye_analyzer.reset()
        except Exception as exc:
            logger.debug("Ignoring EyeAnalyzer reset error during stop: %s", exc)
        self._set_status(SensorStatus.DISABLED)

    def start_neutral_calibration(self, num_frames: int = 5) -> None:
        """Begin collecting ``num_frames`` valid poses as the neutral head reference."""
        self._face_tracker.start_neutral_calibration(num_frames=num_frames)

    def reset_neutral_calibration(self) -> None:
        """Reset any calibrated neutral head-pose reference."""
        self._face_tracker.reset_neutral_calibration()

    @property
    def is_neutral_calibrated(self) -> bool:
        """Return ``True`` if neutral head-pose calibration has completed."""
        return self._face_tracker.is_neutral_calibrated

    def _set_status(self, status: SensorStatus) -> None:
        with self._status_lock:
            self._status = status

    def _safe_release_webcam(self) -> None:
        try:
            self._webcam.release()
        except Exception as exc:
            logger.debug("Ignoring webcam release error: %s", exc)

    def _safe_close_tracker(self) -> None:
        try:
            self._face_tracker.close()
        except Exception as exc:
            logger.debug("Ignoring FaceTracker close error: %s", exc)


__all__ = ["VisionAdapter"]
