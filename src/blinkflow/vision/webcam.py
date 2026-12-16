"""Webcam capture module for BlinkFlow.

Manages local OpenCV ``VideoCapture`` lifecycle strictly in memory, providing
both sequential frame capture (``open`` / ``read_frame`` / ``release``) and
optional background-worker capture (``start_camera`` / ``stop_camera`` /
``get_latest_frame``). Raw video frames are never written to disk or
transmitted outside the local process.
"""

from __future__ import annotations

from datetime import datetime
import logging
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from blinkflow.config import WebcamConfig
from blinkflow.models import SensorStatus, utc_now

logger = logging.getLogger(__name__)


def _classify_camera_exception(exc: BaseException) -> SensorStatus:
    """Map OS or OpenCV capture exceptions to a structured ``SensorStatus``."""
    if isinstance(exc, PermissionError):
        return SensorStatus.PERMISSION_DENIED

    message = str(exc).lower()
    if any(
        token in message
        for token in (
            "permission",
            "access denied",
            "access is denied",
            "not authorized",
            "operation not permitted",
            "privacy",
        )
    ):
        return SensorStatus.PERMISSION_DENIED

    if any(
        token in message
        for token in (
            "busy",
            "in use",
            "already open",
            "device or resource busy",
            "resource temporarily unavailable",
        )
    ):
        return SensorStatus.DEVICE_BUSY

    if any(
        token in message
        for token in (
            "not found",
            "no such device",
            "unavailable",
            "cannot open",
            "failed to open",
        )
    ):
        return SensorStatus.UNAVAILABLE

    return SensorStatus.ERROR


def _to_rgb_frame(frame: Any) -> np.ndarray | None:
    """Convert an OpenCV BGR/grayscale ndarray into an in-memory RGB ndarray."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return None

    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
    return None


class WebcamCapture:
    """Thread-safe local webcam capture wrapper using OpenCV.

    Supports both synchronous polling (``open``, ``read_frame``, ``release``)
    and background-threaded capture (``start_camera``, ``stop_camera``,
    ``get_latest_frame``) while keeping all frame buffers strictly in memory.
    """

    def __init__(
        self,
        config: WebcamConfig = WebcamConfig(),
        *,
        capture_factory: Callable[[int], Any] | None = None,
    ) -> None:
        """Initialize the webcam capture controller.

        Args:
            config: Validated ``WebcamConfig`` instance.
            capture_factory: Optional callable taking ``camera_index`` and
                returning a ``cv2.VideoCapture``-compatible handle (primarily
                for testing).

        Raises:
            TypeError: If ``config`` is not a ``WebcamConfig`` instance or
                ``capture_factory`` is not callable when provided.
        """
        if not isinstance(config, WebcamConfig):
            raise TypeError("config must be a WebcamConfig instance.")
        if capture_factory is not None and not callable(capture_factory):
            raise TypeError("capture_factory must be callable or None.")

        self._config = config
        self._capture_factory: Callable[[int], Any] = (
            capture_factory if capture_factory is not None else cv2.VideoCapture
        )

        self._state_lock = threading.Lock()
        self._capture: Any | None = None
        self._status: SensorStatus = SensorStatus.DISABLED
        self._latest_frame: np.ndarray | None = None
        self._latest_timestamp: datetime | None = None
        self._consecutive_failures: int = 0

        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    @property
    def config(self) -> WebcamConfig:
        """Return the active ``WebcamConfig``."""
        return self._config

    def open(self) -> SensorStatus:
        """Open and configure the local webcam device without starting a thread.

        Returns:
            ``SensorStatus.ACTIVE`` if opened successfully, otherwise one of
            ``UNAVAILABLE``, ``PERMISSION_DENIED``, ``DEVICE_BUSY``, or ``ERROR``.
        """
        with self._state_lock:
            if self._is_open_locked():
                self._status = SensorStatus.ACTIVE
                return self._status

            self._close_capture_locked()
            self._consecutive_failures = 0

            start_time = time.monotonic()
            capture: Any | None = None
            try:
                capture = self._capture_factory(self._config.camera_index)
                elapsed = time.monotonic() - start_time
                if elapsed > self._config.open_timeout_sec:
                    self._safe_release_handle(capture)
                    self._status = SensorStatus.UNAVAILABLE
                    logger.warning(
                        "Timed out opening camera index %s after %.2fs.",
                        self._config.camera_index,
                        elapsed,
                    )
                    return self._status

                if capture is None or not bool(capture.isOpened()):
                    self._safe_release_handle(capture)
                    self._status = SensorStatus.UNAVAILABLE
                    return self._status

                self._configure_capture(capture)
                self._capture = capture
                self._status = SensorStatus.ACTIVE
                return self._status
            except Exception as exc:
                self._safe_release_handle(capture)
                self._capture = None
                self._status = _classify_camera_exception(exc)
                logger.warning(
                    "Failed to open camera index %s (%s): %s",
                    self._config.camera_index,
                    self._status.value,
                    exc,
                )
                return self._status

    def start_camera(self) -> SensorStatus:
        """Open the camera and start the background capture worker thread.

        Returns:
            Current ``SensorStatus`` after startup attempt.
        """
        status = self.open()
        if status != SensorStatus.ACTIVE:
            return status

        with self._state_lock:
            if (
                self._worker_thread is not None
                and self._worker_thread.is_alive()
            ):
                return self._status

            self._stop_event.clear()
            worker = threading.Thread(
                target=self._capture_loop,
                name="BlinkFlow-WebcamWorker",
                daemon=True,
            )
            self._worker_thread = worker
            worker.start()
            return self._status

    def stop_camera(self) -> None:
        """Stop the background capture worker and release the webcam cleanly."""
        self.release()

    def read_frame(self) -> tuple[np.ndarray | None, SensorStatus]:
        """Return an in-memory RGB frame and current ``SensorStatus``.

        When the background worker thread is running, this returns a copy of
        the latest captured frame without contending with the worker on
        ``VideoCapture.read()``. Otherwise it reads a single frame directly.
        """
        with self._state_lock:
            worker_running = (
                self._worker_thread is not None
                and self._worker_thread.is_alive()
            )
            if worker_running:
                frame_copy = (
                    self._latest_frame.copy()
                    if self._latest_frame is not None
                    else None
                )
                return frame_copy, self._status

            if not self._is_open_locked():
                if self._status == SensorStatus.ACTIVE:
                    self._status = SensorStatus.UNAVAILABLE
                return None, self._status

            return self._read_single_frame_locked()

    def get_latest_frame(self) -> np.ndarray | None:
        """Return a defensive copy of the latest in-memory RGB frame, if any."""
        with self._state_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def get_latest_frame_info(
        self,
    ) -> tuple[np.ndarray | None, datetime | None, SensorStatus]:
        """Return ``(rgb_frame_copy, utc_timestamp, status)`` atomically."""
        with self._state_lock:
            frame_copy = (
                self._latest_frame.copy()
                if self._latest_frame is not None
                else None
            )
            return frame_copy, self._latest_timestamp, self._status

    def is_open(self) -> bool:
        """Return ``True`` if the underlying camera device handle is open."""
        with self._state_lock:
            return self._is_open_locked()

    def get_status(self) -> SensorStatus:
        """Return the current thread-safe ``SensorStatus``."""
        with self._state_lock:
            return self._status

    def release(self) -> None:
        """Idempotently stop any worker thread and release camera resources."""
        with self._state_lock:
            worker = self._worker_thread
            self._stop_event.set()

        if worker is not None and worker is not threading.current_thread():
            join_timeout = max(0.5, min(2.0, self._config.open_timeout_sec))
            worker.join(timeout=join_timeout)

        with self._state_lock:
            if (
                self._worker_thread is worker
                and (worker is None or not worker.is_alive())
            ):
                self._worker_thread = None
            self._close_capture_locked()
            self._latest_frame = None
            self._latest_timestamp = None
            self._consecutive_failures = 0
            self._status = SensorStatus.DISABLED

    def __enter__(self) -> WebcamCapture:
        """Enter context manager, returning this ``WebcamCapture`` instance."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Ensure camera worker and hardware handle are released on exit."""
        self.release()

    def _capture_loop(self) -> None:
        """Background worker loop that refreshes the latest in-memory frame."""
        frame_interval = 1.0 / self._config.capture_fps
        while not self._stop_event.is_set():
            tick_start = time.monotonic()

            with self._state_lock:
                if self._stop_event.is_set():
                    break
                if not self._is_open_locked():
                    self._status = SensorStatus.UNAVAILABLE
                    should_backoff = True
                else:
                    _, status = self._read_single_frame_locked()
                    should_backoff = status in (
                        SensorStatus.ERROR,
                        SensorStatus.UNAVAILABLE,
                        SensorStatus.DEVICE_BUSY,
                        SensorStatus.PERMISSION_DENIED,
                    )

            if should_backoff:
                if self._stop_event.wait(self._config.reconnect_backoff_sec):
                    break
                continue

            elapsed = time.monotonic() - tick_start
            remaining = frame_interval - elapsed
            if remaining > 0.0:
                if self._stop_event.wait(remaining):
                    break

    def _read_single_frame_locked(self) -> tuple[np.ndarray | None, SensorStatus]:
        """Read and RGB-convert a single frame while holding ``_state_lock``."""
        capture = self._capture
        if capture is None:
            self._status = SensorStatus.UNAVAILABLE
            return None, self._status

        try:
            ok, raw_frame = capture.read()
        except Exception as exc:
            self._consecutive_failures += 1
            mapped = _classify_camera_exception(exc)
            if mapped != SensorStatus.ERROR or (
                self._consecutive_failures >= max(1, self._config.read_retry_limit)
            ):
                self._status = mapped
            logger.warning("Webcam read raised exception: %s", exc)
            return None, self._status

        rgb_frame = _to_rgb_frame(raw_frame) if ok else None
        del raw_frame

        if rgb_frame is None:
            self._consecutive_failures += 1
            retry_threshold = max(1, self._config.read_retry_limit)
            if self._consecutive_failures >= retry_threshold:
                if not self._is_open_locked():
                    self._status = SensorStatus.UNAVAILABLE
                else:
                    self._status = SensorStatus.ERROR
            return None, self._status

        self._consecutive_failures = 0
        self._latest_frame = rgb_frame
        self._latest_timestamp = utc_now()
        self._status = SensorStatus.ACTIVE
        return rgb_frame.copy(), self._status

    def _configure_capture(self, capture: Any) -> None:
        """Apply requested resolution and FPS properties best-effort."""
        try:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._config.frame_width))
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._config.frame_height))
            capture.set(cv2.CAP_PROP_FPS, float(self._config.capture_fps))
        except Exception as exc:
            logger.debug("Ignoring camera property configuration error: %s", exc)

    def _is_open_locked(self) -> bool:
        """Check whether ``_capture`` is present and open (caller holds lock)."""
        if self._capture is None:
            return False
        try:
            return bool(self._capture.isOpened())
        except Exception:
            return False

    def _close_capture_locked(self) -> None:
        """Release ``_capture`` safely while holding ``_state_lock``."""
        capture = self._capture
        self._capture = None
        self._safe_release_handle(capture)

    @staticmethod
    def _safe_release_handle(capture: Any | None) -> None:
        """Release a VideoCapture-like handle without propagating errors."""
        if capture is None:
            return
        try:
            capture.release()
        except Exception as exc:
            logger.debug("Ignoring camera release error: %s", exc)


__all__ = ["WebcamCapture"]
