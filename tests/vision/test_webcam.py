"""Hardware-independent unit tests for ``blinkflow.vision.webcam``."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import pytest

from blinkflow.config import WebcamConfig
from blinkflow.models import SensorStatus
from blinkflow.vision.webcam import WebcamCapture


class FakeVideoCapture:
    """Mock ``cv2.VideoCapture`` for deterministic hardware-free testing."""

    def __init__(
        self,
        *,
        opened: bool = True,
        frames: list[tuple[bool, np.ndarray | None]] | None = None,
        read_exception: Exception | None = None,
    ) -> None:
        self._opened = opened
        self._frames = list(frames) if frames is not None else []
        self._read_exception = read_exception
        self.released = False
        self.props: dict[int, float] = {}
        self.read_calls = 0

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.read_calls += 1
        if self._read_exception is not None:
            raise self._read_exception
        if not self._opened:
            return False, None
        if self._frames:
            item = self._frames.pop(0)
            if len(self._frames) == 0:
                # Repeat final frame if background worker keeps polling.
                self._frames.append(item)
            return item
        return False, None

    def release(self) -> None:
        self._opened = False
        self.released = True


def _bgr_test_frame(height: int = 16, width: int = 24) -> np.ndarray:
    """Create a synthetic BGR image where B=10, G=120, R=230."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = 10
    frame[:, :, 1] = 120
    frame[:, :, 2] = 230
    return frame


def test_webcam_invalid_constructor_args_raise_type_error() -> None:
    with pytest.raises(TypeError):
        WebcamCapture("invalid")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        WebcamCapture(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        WebcamCapture(WebcamConfig(), capture_factory="not_callable")  # type: ignore[arg-type]


def test_successful_camera_initialization_read_rgb_and_clean_shutdown() -> None:
    bgr = _bgr_test_frame()
    fake_cap = FakeVideoCapture(opened=True, frames=[(True, bgr)])
    cfg = WebcamConfig(frame_width=640, frame_height=480, capture_fps=30.0)
    cam = WebcamCapture(cfg, capture_factory=lambda _idx: fake_cap)

    assert cam.get_status() == SensorStatus.DISABLED
    assert cam.is_open() is False

    status = cam.open()
    assert status == SensorStatus.ACTIVE
    assert cam.is_open() is True
    assert cam.get_status() == SensorStatus.ACTIVE
    assert fake_cap.props[cv2.CAP_PROP_FRAME_WIDTH] == 640.0
    assert fake_cap.props[cv2.CAP_PROP_FRAME_HEIGHT] == 480.0
    assert fake_cap.props[cv2.CAP_PROP_FPS] == 30.0

    frame_rgb, read_status = cam.read_frame()
    assert read_status == SensorStatus.ACTIVE
    assert frame_rgb is not None
    assert frame_rgb.shape == bgr.shape
    # Verify BGR -> RGB channel conversion in memory.
    assert tuple(int(v) for v in frame_rgb[0, 0]) == (230, 120, 10)

    # Verify clean shutdown and idempotency.
    cam.release()
    assert cam.is_open() is False
    assert cam.get_status() == SensorStatus.DISABLED
    assert cam.get_latest_frame() is None
    assert fake_cap.released is True

    cam.release()
    assert cam.get_status() == SensorStatus.DISABLED


def test_camera_unavailable_handled_gracefully() -> None:
    fake_cap = FakeVideoCapture(opened=False)
    cam = WebcamCapture(WebcamConfig(), capture_factory=lambda _idx: fake_cap)

    status = cam.open()
    assert status == SensorStatus.UNAVAILABLE
    assert cam.is_open() is False
    assert fake_cap.released is True

    frame, read_status = cam.read_frame()
    assert frame is None
    assert read_status == SensorStatus.UNAVAILABLE


def test_camera_permission_denied_and_device_busy_mapped() -> None:
    def raise_permission(_idx: int) -> Any:
        raise PermissionError("Camera access denied by OS privacy settings")

    cam_perm = WebcamCapture(WebcamConfig(), capture_factory=raise_permission)
    assert cam_perm.open() == SensorStatus.PERMISSION_DENIED
    assert cam_perm.is_open() is False

    def raise_busy(_idx: int) -> Any:
        raise RuntimeError("Device or resource busy")

    cam_busy = WebcamCapture(WebcamConfig(), capture_factory=raise_busy)
    assert cam_busy.open() == SensorStatus.DEVICE_BUSY
    assert cam_busy.is_open() is False


def test_dropped_frames_respect_retry_limit() -> None:
    bgr = _bgr_test_frame()
    fake_cap = FakeVideoCapture(
        opened=True,
        frames=[(False, None), (False, None), (True, bgr)],
    )
    cfg = WebcamConfig(read_retry_limit=3)
    cam = WebcamCapture(cfg, capture_factory=lambda _idx: fake_cap)
    assert cam.open() == SensorStatus.ACTIVE

    # Two transient drops stay ACTIVE while returning None frames.
    f1, s1 = cam.read_frame()
    f2, s2 = cam.read_frame()
    assert f1 is None and s1 == SensorStatus.ACTIVE
    assert f2 is None and s2 == SensorStatus.ACTIVE

    # Third frame succeeds and resets failure counter.
    f3, s3 = cam.read_frame()
    assert f3 is not None and s3 == SensorStatus.ACTIVE

    # Repeated failures reaching retry_limit transition to ERROR.
    empty_cap = FakeVideoCapture(opened=True, frames=[])
    cam_err = WebcamCapture(
        WebcamConfig(read_retry_limit=2),
        capture_factory=lambda _idx: empty_cap,
    )
    assert cam_err.open() == SensorStatus.ACTIVE
    assert cam_err.read_frame() == (None, SensorStatus.ACTIVE)
    assert cam_err.read_frame() == (None, SensorStatus.ERROR)
    cam.release()
    cam_err.release()


def test_background_worker_start_stop_and_latest_frame_preview() -> None:
    bgr = _bgr_test_frame()
    fake_cap = FakeVideoCapture(opened=True, frames=[(True, bgr)])
    cfg = WebcamConfig(capture_fps=60.0)
    cam = WebcamCapture(cfg, capture_factory=lambda _idx: fake_cap)

    status = cam.start_camera()
    assert status == SensorStatus.ACTIVE

    deadline = time.monotonic() + 1.5
    latest: np.ndarray | None = None
    while time.monotonic() < deadline:
        latest = cam.get_latest_frame()
        if latest is not None:
            break
        time.sleep(0.01)

    assert latest is not None
    assert tuple(int(v) for v in latest[0, 0]) == (230, 120, 10)

    # Defensive copy: mutating returned preview frame must not alter internal buffer.
    latest[:] = 0
    latest_again, ts, info_status = cam.get_latest_frame_info()
    assert latest_again is not None
    assert ts is not None
    assert info_status == SensorStatus.ACTIVE
    assert tuple(int(v) for v in latest_again[0, 0]) == (230, 120, 10)

    cam.stop_camera()
    assert cam.is_open() is False
    assert cam.get_status() == SensorStatus.DISABLED
    assert cam.get_latest_frame() is None
    assert fake_cap.released is True


def test_context_manager_and_no_disk_recordings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    bgr = _bgr_test_frame()
    fake_cap = FakeVideoCapture(opened=True, frames=[(True, bgr)])

    def forbid_imwrite(*_args: Any, **_kwargs: Any) -> bool:
        raise AssertionError("cv2.imwrite must never be called.")

    monkeypatch.setattr(cv2, "imwrite", forbid_imwrite)

    with WebcamCapture(WebcamConfig(), capture_factory=lambda _idx: fake_cap) as cam:
        assert cam.open() == SensorStatus.ACTIVE
        frame, status = cam.read_frame()
        assert frame is not None and status == SensorStatus.ACTIVE

    assert fake_cap.released is True
    assert list(tmp_path.rglob("*")) == []
