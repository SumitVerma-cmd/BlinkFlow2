"""Face tracking and approximate head-pose estimation for BlinkFlow.

Integrates the MediaPipe Tasks ``FaceLandmarker`` API strictly on in-memory
RGB frames to extract:
1. Normalized 6-point eye contour landmarks for Eye Aspect Ratio (EAR).
2. ARKit-compatible eye blendshape scores (when enabled by the task bundle).
3. Approximate head orientation indicators (``pitch_deg``, ``yaw_deg``,
   ``roll_deg``, ``posture_deviation_deg``) using ``blinkflow.models.HeadPose``.

Coordinate System Convention (Verified against MediaPipe 1.4.0):
    MediaPipe ``FaceLandmarkerResult.facial_transformation_matrixes`` returns
    row-major ``4x4`` homogeneous affine transforms (``MpMatrixC.to_numpy()``)
    mapping canonical 3D face model vertices into MediaPipe's right-handed
    Metric 3D Space:
    - Origin ``(0, 0, 0)`` at the virtual perspective camera optical center.
    - ``+X`` points horizontally right; ``+Y`` points vertically up; ``+Z``
      points toward the viewer (camera looks along ``-Z``).
    - Upper-left ``3x3`` submatrix ``R`` (column-normalized to remove scale)
      uses right-handed Tait-Bryan Z-Y-X decomposition ``R = Rz(roll) @ Ry(yaw) @ Rx(pitch)``:
      * ``pitch_deg``: rotation around ``+X`` (up/down nod), in ``[-180, 180]``.
      * ``yaw_deg``: rotation around ``+Y`` (left/right turn), in ``[-180, 180]``.
      * ``roll_deg``: rotation around ``+Z`` (lateral shoulder tilt), in ``[-180, 180]``.
      * ``posture_deviation_deg``: geodesic angular rotation from neutral in ``[0, 180]``.

    All head-pose metrics are approximate orientation indicators relative to the
    camera or calibrated neutral position—never direct measurements of
    physiological neck fatigue or millimetre-scale facial displacement.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import threading
from typing import Any, Callable, Sequence

import cv2
import mediapipe as mp
from mediapipe.tasks.python import core as mp_core
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import face_landmarker as mp_face_landmarker
import numpy as np

from blinkflow.models import HeadPose, SensorStatus

logger = logging.getLogger(__name__)

# Six-point eye contour indices in MediaPipe's 468/478-landmark topology
# ordered for Eye Aspect Ratio (EAR): [outer/inner corners & upper/lower lids].
# Left/right follow the subject's perspective (MediaPipe convention).
LEFT_EYE_LANDMARK_INDICES: tuple[int, ...] = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_LANDMARK_INDICES: tuple[int, ...] = (33, 160, 158, 133, 153, 144)

# Generic 6-point canonical face geometry (unitless reference proportions) used
# only as a fallback when facial_transformation_matrixes is unavailable.
# Axes match OpenCV's solvePnP frame (+Y up in model coordinates places chin at -Y
# so solved rotation aligns near identity for an upright camera-facing subject).
_PNP_LANDMARK_INDICES: tuple[int, ...] = (1, 152, 263, 33, 291, 61)
_GENERIC_FACE_MODEL_POINTS: np.ndarray = np.array(
    [
        (0.0, 0.0, 0.0),           # Nose tip (1)
        (0.0, -330.0, -65.0),      # Chin (152)
        (-225.0, 170.0, -135.0),   # Left eye outer corner (263)
        (225.0, 170.0, -135.0),    # Right eye outer corner (33)
        (-150.0, -150.0, -125.0),  # Left mouth corner (291)
        (150.0, -150.0, -125.0),   # Right mouth corner (61)
    ],
    dtype=np.float64,
)

# Verified MediaPipe FaceLandmarker Blendshapes (indices 9..22).
_EYE_BLENDSHAPE_INDEX_MAP: dict[int, str] = {
    int(mp_face_landmarker.Blendshapes.EYE_BLINK_LEFT): "eye_blink_left",
    int(mp_face_landmarker.Blendshapes.EYE_BLINK_RIGHT): "eye_blink_right",
    int(mp_face_landmarker.Blendshapes.EYE_LOOK_DOWN_LEFT): "eye_look_down_left",
    int(mp_face_landmarker.Blendshapes.EYE_LOOK_DOWN_RIGHT): "eye_look_down_right",
    int(mp_face_landmarker.Blendshapes.EYE_LOOK_IN_LEFT): "eye_look_in_left",
    int(mp_face_landmarker.Blendshapes.EYE_LOOK_IN_RIGHT): "eye_look_in_right",
    int(mp_face_landmarker.Blendshapes.EYE_LOOK_OUT_LEFT): "eye_look_out_left",
    int(mp_face_landmarker.Blendshapes.EYE_LOOK_OUT_RIGHT): "eye_look_out_right",
    int(mp_face_landmarker.Blendshapes.EYE_LOOK_UP_LEFT): "eye_look_up_left",
    int(mp_face_landmarker.Blendshapes.EYE_LOOK_UP_RIGHT): "eye_look_up_right",
    int(mp_face_landmarker.Blendshapes.EYE_SQUINT_LEFT): "eye_squint_left",
    int(mp_face_landmarker.Blendshapes.EYE_SQUINT_RIGHT): "eye_squint_right",
    int(mp_face_landmarker.Blendshapes.EYE_WIDE_LEFT): "eye_wide_left",
    int(mp_face_landmarker.Blendshapes.EYE_WIDE_RIGHT): "eye_wide_right",
}

_EYE_BLENDSHAPE_NAME_MAP: dict[str, str] = {
    "eyeBlinkLeft": "eye_blink_left",
    "eyeBlinkRight": "eye_blink_right",
    "eyeLookDownLeft": "eye_look_down_left",
    "eyeLookDownRight": "eye_look_down_right",
    "eyeLookInLeft": "eye_look_in_left",
    "eyeLookInRight": "eye_look_in_right",
    "eyeLookOutLeft": "eye_look_out_left",
    "eyeLookOutRight": "eye_look_out_right",
    "eyeLookUpLeft": "eye_look_up_left",
    "eyeLookUpRight": "eye_look_up_right",
    "eyeSquintLeft": "eye_squint_left",
    "eyeSquintRight": "eye_squint_right",
    "eyeWideLeft": "eye_wide_left",
    "eyeWideRight": "eye_wide_right",
}

_MIN_REQUIRED_LANDMARKS = max(
    max(LEFT_EYE_LANDMARK_INDICES),
    max(RIGHT_EYE_LANDMARK_INDICES),
    max(_PNP_LANDMARK_INDICES),
) + 1


def _validate_utc_timestamp(timestamp: datetime) -> datetime:
    """Validate that a timestamp is timezone-aware and normalize to UTC."""
    if not isinstance(timestamp, datetime):
        raise TypeError("timestamp must be a datetime instance.")
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC).")
    if timestamp.tzinfo != timezone.utc:
        return timestamp.astimezone(timezone.utc)
    return timestamp


def _validate_confidence_param(value: float, name: str) -> float:
    """Validate a threshold parameter in [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(f"{name} must be finite and within [0.0, 1.0].")
    return fval


def _clamp_unit_score(value: Any) -> float | None:
    """Normalize an optional numeric score into finite [0.0, 1.0] or None."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    return max(0.0, min(1.0, fval))


def _clamp_angle_deg(angle: float) -> float:
    """Clamp finite degrees into [-180.0, 180.0]."""
    return max(-180.0, min(180.0, angle))


@dataclass(frozen=True)
class EyeBlendshapes:
    """Eye-related blendshape scores extracted from MediaPipe FaceLandmarker.

    Each score corresponds to an official MediaPipe FaceLandmarker ARKit-style
    blendshape coefficient in ``[0.0, 1.0]`` (from the subject's perspective),
    or ``None`` when unavailable.
    """

    eye_blink_left: float | None = None
    eye_blink_right: float | None = None
    eye_look_down_left: float | None = None
    eye_look_down_right: float | None = None
    eye_look_in_left: float | None = None
    eye_look_in_right: float | None = None
    eye_look_out_left: float | None = None
    eye_look_out_right: float | None = None
    eye_look_up_left: float | None = None
    eye_look_up_right: float | None = None
    eye_squint_left: float | None = None
    eye_squint_right: float | None = None
    eye_wide_left: float | None = None
    eye_wide_right: float | None = None


@dataclass(frozen=True)
class FaceTrackingOutput:
    """In-memory facial tracking output for a single processed frame.

    Attributes:
        timestamp: Timezone-aware UTC observation timestamp.
        status: Tracking status for this frame.
        left_eye_landmarks: Normalized ``(x, y)`` coordinates for the subject's
            left eye contour, or ``None`` if unavailable/unreliable.
        right_eye_landmarks: Normalized ``(x, y)`` coordinates for the subject's
            right eye contour, or ``None`` if unavailable/unreliable.
        head_pose: Approximate head orientation indicator (never neck fatigue).
        confidence: Aggregate tracking confidence in ``[0.0, 1.0]``.
        eye_blendshapes: Extracted eye-related blendshapes, or ``None``.
        has_transformation_matrix: Whether MediaPipe supplied a valid facial
            transformation matrix for head orientation on this frame.
    """

    timestamp: datetime
    status: SensorStatus
    left_eye_landmarks: tuple[tuple[float, float], ...] | None
    right_eye_landmarks: tuple[tuple[float, float], ...] | None
    head_pose: HeadPose
    confidence: float
    eye_blendshapes: EyeBlendshapes | None = None
    has_transformation_matrix: bool = False


def _extract_eye_landmarks(
    landmarks: Sequence[Any],
    indices: tuple[int, ...],
    min_landmark_score: float,
) -> tuple[tuple[tuple[float, float], ...] | None, float]:
    """Extract finite normalized ``(x, y)`` coordinates and reliability score."""
    if len(landmarks) < _MIN_REQUIRED_LANDMARKS:
        return None, 0.0

    coords: list[tuple[float, float]] = []
    quality_scores: list[float] = []

    for idx in indices:
        lm = landmarks[idx]
        x = getattr(lm, "x", None)
        y = getattr(lm, "y", None)
        if (
            x is None
            or y is None
            or isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
        ):
            return None, 0.0
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return None, 0.0
        if fx < -0.25 or fx > 1.25 or fy < -0.25 or fy > 1.25:
            return None, 0.0
        coords.append((fx, fy))

        for attr_name in ("visibility", "presence"):
            score = _clamp_unit_score(getattr(lm, attr_name, None))
            if score is not None:
                quality_scores.append(score)

    if quality_scores:
        mean_quality = sum(quality_scores) / len(quality_scores)
        if mean_quality < min_landmark_score:
            return None, mean_quality
        return tuple(coords), mean_quality

    return tuple(coords), 1.0


def _extract_eye_blendshapes(
    blendshape_categories: Sequence[Any] | None,
) -> EyeBlendshapes | None:
    """Extract verified eye-related blendshapes from MediaPipe categories."""
    if not blendshape_categories:
        return None

    values: dict[str, float] = {}
    for category in blendshape_categories:
        score = _clamp_unit_score(getattr(category, "score", None))
        if score is None:
            continue

        field_name: str | None = None
        cat_name = getattr(category, "category_name", None)
        if isinstance(cat_name, str) and cat_name in _EYE_BLENDSHAPE_NAME_MAP:
            field_name = _EYE_BLENDSHAPE_NAME_MAP[cat_name]
        else:
            cat_index = getattr(category, "index", None)
            if isinstance(cat_index, int) and not isinstance(cat_index, bool):
                field_name = _EYE_BLENDSHAPE_INDEX_MAP.get(cat_index)

        if field_name is not None:
            values[field_name] = score

    if not values:
        return None
    return EyeBlendshapes(**values)


def _normalize_rotation_matrix(matrix: np.ndarray) -> np.ndarray | None:
    """Project a 3x3 matrix onto SO(3) by column normalization and SVD."""
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return None

    col_norms = np.linalg.norm(matrix, axis=0)
    if np.any(col_norms < 1e-6):
        return None
    scaled = matrix / col_norms

    # Nearest proper rotation matrix (det = +1) removes minor affine shear.
    u, _, vt = np.linalg.svd(scaled)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def _average_rotations_so3(rotations: Sequence[np.ndarray]) -> np.ndarray | None:
    """Compute the chordal L2 mean on SO(3) across multiple 3x3 rotation matrices."""
    if not rotations:
        return None
    acc = np.zeros((3, 3), dtype=np.float64)
    for rot in rotations:
        acc += rot
    return _normalize_rotation_matrix(acc / float(len(rotations)))


def _euler_deg_to_rotation_matrix(
    pitch_deg: float, yaw_deg: float, roll_deg: float
) -> np.ndarray:
    """Construct ``R = Rz(roll) @ Ry(yaw) @ Rx(pitch)`` matching decomposition."""
    px, py, pz = (
        math.radians(pitch_deg),
        math.radians(yaw_deg),
        math.radians(roll_deg),
    )
    cx, sx = math.cos(px), math.sin(px)
    cy, sy = math.cos(py), math.sin(py)
    cz, sz = math.cos(pz), math.sin(pz)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _rotation_matrix_to_head_pose(
    rotation_matrix: np.ndarray,
    timestamp: datetime,
    confidence: float,
    *,
    neutral_rotation: np.ndarray | None = None,
) -> HeadPose:
    """Convert a 3x3 rotation matrix into approximate ``HeadPose`` angles (deg).

    If ``neutral_rotation`` is provided, angles and ``posture_deviation_deg``
    are computed relative to the calibrated neutral orientation via
    ``R_rel = R_neutral.T @ R_current``.
    """
    rot = _normalize_rotation_matrix(rotation_matrix)
    if rot is None:
        return HeadPose(
            timestamp=timestamp,
            status=SensorStatus.ERROR,
            confidence=0.0,
        )

    if neutral_rotation is not None:
        rot = neutral_rotation.T @ rot

    # Tait-Bryan Z-Y-X decomposition (roll around Z, yaw around Y, pitch around X).
    sy = max(-1.0, min(1.0, -float(rot[2, 0])))
    yaw_rad = math.asin(sy)
    cos_yaw = math.cos(yaw_rad)

    if abs(cos_yaw) > 1e-5:
        pitch_rad = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        roll_rad = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        pitch_rad = math.atan2(-float(rot[1, 2]), float(rot[1, 1]))
        roll_rad = 0.0

    pitch_deg = _clamp_angle_deg(math.degrees(pitch_rad))
    yaw_deg = _clamp_angle_deg(math.degrees(yaw_rad))
    roll_deg = _clamp_angle_deg(math.degrees(roll_rad))

    # Geodesic rotation angle from identity / neutral orientation in [0, 180] deg.
    trace_cos = max(-1.0, min(1.0, (float(np.trace(rot)) - 1.0) * 0.5))
    posture_deviation_deg = max(0.0, min(180.0, math.degrees(math.acos(trace_cos))))

    return HeadPose(
        timestamp=timestamp,
        status=SensorStatus.ACTIVE,
        pitch_deg=round(pitch_deg, 4),
        yaw_deg=round(yaw_deg, 4),
        roll_deg=round(roll_deg, 4),
        posture_deviation_deg=round(posture_deviation_deg, 4),
        confidence=confidence,
    )


def _extract_rotation_from_transformation_matrix(matrix: Any) -> np.ndarray | None:
    """Validate MediaPipe's 4x4 transformation matrix and extract 3x3 rotation."""
    if matrix is None:
        return None
    try:
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.size == 16 and arr.shape != (4, 4):
            arr = arr.reshape((4, 4))
        if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
            return None
        return _normalize_rotation_matrix(arr[:3, :3])
    except Exception:
        return None


def _extract_rotation_from_landmarks_pnp(
    landmarks: Sequence[Any],
    frame_width: int,
    frame_height: int,
) -> np.ndarray | None:
    """Fallback approximate 3x3 orientation estimation via ``cv2.solvePnP``."""
    if len(landmarks) < _MIN_REQUIRED_LANDMARKS or frame_width <= 0 or frame_height <= 0:
        return None

    image_points: list[tuple[float, float]] = []
    for idx in _PNP_LANDMARK_INDICES:
        lm = landmarks[idx]
        x = getattr(lm, "x", None)
        y = getattr(lm, "y", None)
        if (
            x is None
            or y is None
            or isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
        ):
            return None
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return None
        image_points.append((fx * frame_width, fy * frame_height))

    pts_2d = np.array(image_points, dtype=np.float64)
    focal_length = float(frame_width)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, frame_width * 0.5],
            [0.0, focal_length, frame_height * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    try:
        success, rvec, _ = cv2.solvePnP(
            _GENERIC_FACE_MODEL_POINTS,
            pts_2d,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return None
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        return _normalize_rotation_matrix(rotation_matrix)
    except Exception:
        return None


class FaceTracker:
    """MediaPipe Tasks ``FaceLandmarker`` wrapper for in-memory frame tracking.

    Configures landmark detection, eye blendshapes, and facial transformation
    matrices (where supported by the model asset) in ``VIDEO`` mode by default,
    with optional short neutral-position head-pose calibration.
    """

    def __init__(
        self,
        model_path: Path,
        *,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        min_landmark_visibility: float = 0.3,
        neutral_calibration_frames: int = 0,
        running_mode: mp_vision.RunningMode = mp_vision.RunningMode.VIDEO,
        landmarker_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        """Initialize the face tracker configuration.

        Args:
            model_path: Local filesystem ``Path`` to ``face_landmarker.task``.
            min_face_detection_confidence: Minimum detection confidence in ``[0, 1]``.
            min_face_presence_confidence: Minimum face presence confidence in ``[0, 1]``.
            min_tracking_confidence: Minimum tracking confidence in ``[0, 1]``.
            min_landmark_visibility: Minimum visibility/presence score when
                populated by MediaPipe before marking eye landmarks occluded.
            neutral_calibration_frames: Number of valid frames to automatically
                collect on startup (or reset) to calibrate a neutral head pose.
                Set to ``0`` (default) to measure relative to camera forward
                until ``start_neutral_calibration()`` or ``set_neutral_pose()``
                is called.
            running_mode: MediaPipe ``RunningMode`` (``VIDEO`` or ``IMAGE``).
            landmarker_factory: Optional factory taking ``FaceLandmarkerOptions``
                for dependency injection in unit tests.

        Raises:
            TypeError: If ``model_path`` is not a ``Path`` or parameters have
                invalid types.
            ValueError: If numeric thresholds are out of bounds or
                ``running_mode`` is unsupported.
        """
        if not isinstance(model_path, Path):
            raise TypeError("model_path must be a pathlib.Path instance.")
        if isinstance(neutral_calibration_frames, bool) or not isinstance(
            neutral_calibration_frames, int
        ):
            raise TypeError("neutral_calibration_frames must be an integer.")
        if neutral_calibration_frames < 0:
            raise ValueError("neutral_calibration_frames must be >= 0.")
        if running_mode not in (
            mp_vision.RunningMode.VIDEO,
            mp_vision.RunningMode.IMAGE,
        ):
            raise ValueError(
                "running_mode must be RunningMode.VIDEO or RunningMode.IMAGE."
            )
        if landmarker_factory is not None and not callable(landmarker_factory):
            raise TypeError("landmarker_factory must be callable or None.")

        self._model_path = model_path
        self._min_face_detection_confidence = _validate_confidence_param(
            min_face_detection_confidence, "min_face_detection_confidence"
        )
        self._min_face_presence_confidence = _validate_confidence_param(
            min_face_presence_confidence, "min_face_presence_confidence"
        )
        self._min_tracking_confidence = _validate_confidence_param(
            min_tracking_confidence, "min_tracking_confidence"
        )
        self._min_landmark_visibility = _validate_confidence_param(
            min_landmark_visibility, "min_landmark_visibility"
        )
        self._default_neutral_frames = neutral_calibration_frames
        self._running_mode = running_mode
        self._landmarker_factory: Callable[[Any], Any] = (
            landmarker_factory
            if landmarker_factory is not None
            else mp_vision.FaceLandmarker.create_from_options
        )

        self._lock = threading.Lock()
        self._landmarker: Any | None = None
        self._status: SensorStatus = SensorStatus.DISABLED
        self._supports_transformation_matrix: bool = True
        self._last_timestamp_ms: int | None = None
        self._latest_features: FaceTrackingOutput | None = None

        self._neutral_target_frames: int = neutral_calibration_frames
        self._neutral_samples: list[np.ndarray] = []
        self._neutral_rotation: np.ndarray | None = None
        self._neutral_calibrated_at: datetime | None = None

    @property
    def model_path(self) -> Path:
        """Return the configured local ``.task`` model path."""
        return self._model_path

    @property
    def is_neutral_calibrated(self) -> bool:
        """Return ``True`` when a neutral head-orientation reference is active."""
        with self._lock:
            return self._neutral_rotation is not None

    @property
    def neutral_calibration_progress(self) -> float:
        """Return neutral calibration progress in ``[0.0, 1.0]``."""
        with self._lock:
            if self._neutral_rotation is not None:
                return 1.0
            if self._neutral_target_frames <= 0:
                return 0.0
            return min(1.0, len(self._neutral_samples) / float(self._neutral_target_frames))

    def start_neutral_calibration(self, num_frames: int = 5) -> None:
        """Begin collecting ``num_frames`` valid head-pose samples as neutral pose.

        Args:
            num_frames: Positive number of valid frames to average into the
                neutral reference orientation.

        Raises:
            TypeError: If ``num_frames`` is not an integer.
            ValueError: If ``num_frames <= 0``.
        """
        if isinstance(num_frames, bool) or not isinstance(num_frames, int):
            raise TypeError("num_frames must be an integer.")
        if num_frames <= 0:
            raise ValueError("num_frames must be > 0.")

        with self._lock:
            self._neutral_target_frames = num_frames
            self._neutral_samples.clear()
            self._neutral_rotation = None
            self._neutral_calibrated_at = None

    def set_neutral_pose(
        self,
        pitch_deg: float,
        yaw_deg: float,
        roll_deg: float,
        timestamp: datetime | None = None,
    ) -> None:
        """Explicitly set the neutral head-pose reference from Euler angles (deg)."""
        for val, name in (
            (pitch_deg, "pitch_deg"),
            (yaw_deg, "yaw_deg"),
            (roll_deg, "roll_deg"),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"{name} must be a real number.")
            if not math.isfinite(float(val)) or abs(float(val)) > 180.0:
                raise ValueError(f"{name} must be finite and within [-180.0, 180.0].")

        utc_ts = (
            _validate_utc_timestamp(timestamp)
            if timestamp is not None
            else datetime.now(timezone.utc)
        )
        rot = _euler_deg_to_rotation_matrix(
            float(pitch_deg), float(yaw_deg), float(roll_deg)
        )
        with self._lock:
            self._neutral_target_frames = 0
            self._neutral_samples.clear()
            self._neutral_rotation = rot
            self._neutral_calibrated_at = utc_ts

    def reset_neutral_calibration(self) -> None:
        """Clear any calibrated neutral reference and restore default behavior."""
        with self._lock:
            self._neutral_target_frames = self._default_neutral_frames
            self._neutral_samples.clear()
            self._neutral_rotation = None
            self._neutral_calibrated_at = None

    def get_neutral_pose(self) -> HeadPose | None:
        """Return the calibrated neutral orientation in camera coordinates, or ``None``."""
        with self._lock:
            if self._neutral_rotation is None or self._neutral_calibrated_at is None:
                return None
            return _rotation_matrix_to_head_pose(
                self._neutral_rotation,
                self._neutral_calibrated_at,
                1.0,
                neutral_rotation=None,
            )

    def initialize(self) -> SensorStatus:
        """Validate the local ``.task`` model asset and create ``FaceLandmarker``.

        Returns:
            ``SensorStatus.ACTIVE`` on success, ``SensorStatus.UNAVAILABLE`` if
            the model asset is missing/empty, or ``SensorStatus.ERROR`` on
            MediaPipe initialization failure.
        """
        with self._lock:
            self._close_landmarker_locked()
            self._last_timestamp_ms = None
            self._neutral_target_frames = self._default_neutral_frames
            self._neutral_samples.clear()
            self._neutral_rotation = None
            self._neutral_calibrated_at = None

            if not self._model_path.exists() or not self._model_path.is_file():
                logger.warning("FaceLandmarker model asset not found.")
                self._status = SensorStatus.UNAVAILABLE
                return self._status

            try:
                if self._model_path.stat().st_size <= 0:
                    logger.warning("FaceLandmarker model asset file is empty.")
                    self._status = SensorStatus.UNAVAILABLE
                    return self._status
            except OSError as exc:
                logger.warning("Cannot access FaceLandmarker model asset: %s", exc)
                self._status = SensorStatus.UNAVAILABLE
                return self._status

            try:
                options = self._build_options(output_matrix=True)
                self._landmarker = self._landmarker_factory(options)
                self._supports_transformation_matrix = True
                self._status = SensorStatus.ACTIVE
                return self._status
            except Exception as primary_exc:
                # Some model variants may omit transformation matrix support;
                # retry with transformation matrices disabled before failing.
                try:
                    fallback_options = self._build_options(output_matrix=False)
                    self._landmarker = self._landmarker_factory(fallback_options)
                    self._supports_transformation_matrix = False
                    self._status = SensorStatus.ACTIVE
                    logger.info(
                        "FaceLandmarker initialized without transformation matrix output: %s",
                        primary_exc,
                    )
                    return self._status
                except Exception as fallback_exc:
                    self._landmarker = None
                    self._status = SensorStatus.ERROR
                    logger.warning(
                        "Failed to initialize MediaPipe FaceLandmarker: %s",
                        fallback_exc,
                    )
                    return self._status

    def process_frame(self, frame_rgb: Any, timestamp: datetime) -> FaceTrackingOutput:
        """Run face landmark, blendshape, and head-orientation inference on an RGB frame.

        Args:
            frame_rgb: In-memory RGB image array of shape ``(H, W, 3)``.
            timestamp: Timezone-aware UTC timestamp for this frame.

        Returns:
            Immutable ``FaceTrackingOutput`` containing eye landmarks, eye
            blendshapes, approximate ``HeadPose``, and ``SensorStatus``.

        Raises:
            ValueError: If ``timestamp`` is timezone-naive.
        """
        utc_ts = _validate_utc_timestamp(timestamp)

        with self._lock:
            if self._landmarker is None or self._status != SensorStatus.ACTIVE:
                unready_status = (
                    self._status
                    if self._status != SensorStatus.DISABLED
                    else SensorStatus.UNAVAILABLE
                )
                output = self._empty_output(utc_ts, unready_status)
                self._latest_features = output
                return output

            prepared = self._prepare_rgb_array(frame_rgb)
            if prepared is None:
                output = self._empty_output(utc_ts, SensorStatus.ERROR)
                self._latest_features = output
                return output

            height, width = int(prepared.shape[0]), int(prepared.shape[1])

            try:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=prepared)
                if self._running_mode == mp_vision.RunningMode.VIDEO:
                    timestamp_ms = self._next_monotonic_timestamp_ms(utc_ts)
                    result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
                else:
                    result = self._landmarker.detect(mp_image)
            except Exception as exc:
                logger.warning("FaceLandmarker inference failed: %s", exc)
                output = self._empty_output(utc_ts, SensorStatus.ERROR)
                self._latest_features = output
                return output
            finally:
                prepared = None  # type: ignore[assignment]

            output = self._interpret_result(result, utc_ts, width, height)
            self._latest_features = output
            return output

    def get_latest_features(self) -> FaceTrackingOutput | None:
        """Return the latest ``FaceTrackingOutput`` produced by ``process_frame``."""
        with self._lock:
            return self._latest_features

    def get_status(self) -> SensorStatus:
        """Return the current thread-safe ``SensorStatus`` of the tracker."""
        with self._lock:
            return self._status

    def close(self) -> None:
        """Idempotently close the MediaPipe ``FaceLandmarker`` resource."""
        with self._lock:
            self._close_landmarker_locked()
            self._last_timestamp_ms = None
            self._status = SensorStatus.DISABLED

    def __enter__(self) -> FaceTracker:
        """Enter context manager."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Close the landmarker resource on context exit."""
        self.close()

    def _build_options(self, *, output_matrix: bool) -> mp_vision.FaceLandmarkerOptions:
        """Construct ``FaceLandmarkerOptions`` for the local task model."""
        base_options = mp_core.base_options.BaseOptions(
            model_asset_path=str(self._model_path)
        )
        return mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=self._running_mode,
            num_faces=1,
            min_face_detection_confidence=self._min_face_detection_confidence,
            min_face_presence_confidence=self._min_face_presence_confidence,
            min_tracking_confidence=self._min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=output_matrix,
        )

    def _next_monotonic_timestamp_ms(self, utc_ts: datetime) -> int:
        """Compute strictly increasing integer milliseconds for MediaPipe VIDEO mode."""
        candidate_ms = int(round(utc_ts.timestamp() * 1000.0))
        if self._last_timestamp_ms is not None and candidate_ms <= self._last_timestamp_ms:
            candidate_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate_ms
        return candidate_ms

    @staticmethod
    def _prepare_rgb_array(frame_rgb: Any) -> np.ndarray | None:
        """Validate and normalize an in-memory RGB uint8 ndarray without extra copies."""
        if frame_rgb is None or not isinstance(frame_rgb, np.ndarray):
            return None
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or frame_rgb.size == 0:
            return None
        if frame_rgb.dtype == np.uint8 and frame_rgb.flags["C_CONTIGUOUS"]:
            return frame_rgb
        if not np.issubdtype(frame_rgb.dtype, np.number):
            return None
        if np.issubdtype(frame_rgb.dtype, np.floating):
            if not np.all(np.isfinite(frame_rgb)):
                return None
            clipped = np.clip(frame_rgb, 0.0, 255.0).astype(np.uint8)
            return np.ascontiguousarray(clipped)
        return np.ascontiguousarray(frame_rgb, dtype=np.uint8)

    def _update_neutral_calibration_locked(
        self, rotation_matrix: np.ndarray, utc_ts: datetime
    ) -> None:
        """Accumulate valid rotation matrices until neutral calibration completes."""
        if (
            self._neutral_rotation is not None
            or self._neutral_target_frames <= 0
        ):
            return

        self._neutral_samples.append(rotation_matrix)
        if len(self._neutral_samples) >= self._neutral_target_frames:
            averaged = _average_rotations_so3(self._neutral_samples)
            self._neutral_samples.clear()
            if averaged is not None:
                self._neutral_rotation = averaged
                self._neutral_calibrated_at = utc_ts

    def _interpret_result(
        self,
        result: Any,
        utc_ts: datetime,
        frame_width: int,
        frame_height: int,
    ) -> FaceTrackingOutput:
        """Translate ``FaceLandmarkerResult`` into ``FaceTrackingOutput``."""
        face_landmarks_list = getattr(result, "face_landmarks", None) if result else None
        if not face_landmarks_list:
            return self._empty_output(utc_ts, SensorStatus.FACE_NOT_DETECTED)

        landmarks = face_landmarks_list[0]
        if not landmarks or len(landmarks) < _MIN_REQUIRED_LANDMARKS:
            return self._empty_output(utc_ts, SensorStatus.OCCLUDED)

        left_eye, left_quality = _extract_eye_landmarks(
            landmarks,
            LEFT_EYE_LANDMARK_INDICES,
            self._min_landmark_visibility,
        )
        right_eye, right_quality = _extract_eye_landmarks(
            landmarks,
            RIGHT_EYE_LANDMARK_INDICES,
            self._min_landmark_visibility,
        )

        blendshapes_list = getattr(result, "face_blendshapes", None)
        eye_blendshapes = (
            _extract_eye_blendshapes(blendshapes_list[0])
            if blendshapes_list and len(blendshapes_list) > 0
            else None
        )

        matrices = getattr(result, "facial_transformation_matrixes", None)
        raw_matrix = matrices[0] if matrices and len(matrices) > 0 else None

        eye_valid = left_eye is not None and right_eye is not None
        eye_confidence = (
            (left_quality + right_quality) * 0.5
            if eye_valid
            else max(left_quality, right_quality) * 0.4
        )
        eye_confidence = max(0.0, min(1.0, eye_confidence))

        rotation_matrix = _extract_rotation_from_transformation_matrix(raw_matrix)
        has_matrix = rotation_matrix is not None

        if rotation_matrix is not None:
            pose_confidence = round(
                max(0.0, min(1.0, eye_confidence if eye_valid else 0.6)), 4
            )
        else:
            rotation_matrix = _extract_rotation_from_landmarks_pnp(
                landmarks, frame_width, frame_height
            )
            pose_confidence = round(
                max(0.0, min(1.0, (eye_confidence if eye_valid else 0.5) * 0.85)), 4
            )

        if rotation_matrix is not None:
            self._update_neutral_calibration_locked(rotation_matrix, utc_ts)
            head_pose = _rotation_matrix_to_head_pose(
                rotation_matrix,
                utc_ts,
                pose_confidence,
                neutral_rotation=self._neutral_rotation,
            )
        else:
            head_pose = HeadPose(
                timestamp=utc_ts,
                status=SensorStatus.OCCLUDED if not eye_valid else SensorStatus.UNAVAILABLE,
                confidence=0.0,
            )

        if not eye_valid:
            return FaceTrackingOutput(
                timestamp=utc_ts,
                status=SensorStatus.OCCLUDED,
                left_eye_landmarks=left_eye,
                right_eye_landmarks=right_eye,
                head_pose=head_pose,
                confidence=round(eye_confidence, 4),
                eye_blendshapes=eye_blendshapes,
                has_transformation_matrix=has_matrix,
            )

        overall_confidence = max(
            0.0,
            min(
                1.0,
                0.7 * eye_confidence + 0.3 * head_pose.confidence,
            ),
        )
        return FaceTrackingOutput(
            timestamp=utc_ts,
            status=SensorStatus.ACTIVE,
            left_eye_landmarks=left_eye,
            right_eye_landmarks=right_eye,
            head_pose=head_pose,
            confidence=round(overall_confidence, 4),
            eye_blendshapes=eye_blendshapes,
            has_transformation_matrix=has_matrix,
        )

    @staticmethod
    def _empty_output(timestamp: datetime, status: SensorStatus) -> FaceTrackingOutput:
        """Build an unavailable/empty ``FaceTrackingOutput`` with ``None`` metrics."""
        return FaceTrackingOutput(
            timestamp=timestamp,
            status=status,
            left_eye_landmarks=None,
            right_eye_landmarks=None,
            head_pose=HeadPose(
                timestamp=timestamp,
                status=status,
                confidence=0.0,
            ),
            confidence=0.0,
            eye_blendshapes=None,
            has_transformation_matrix=False,
        )

    def _close_landmarker_locked(self) -> None:
        """Close the MediaPipe landmarker instance safely while holding ``_lock``."""
        landmarker = self._landmarker
        self._landmarker = None
        if landmarker is None:
            return
        try:
            landmarker.close()
        except Exception as exc:
            logger.debug("Ignoring FaceLandmarker close error: %s", exc)


__all__ = [
    "EyeBlendshapes",
    "FaceTracker",
    "FaceTrackingOutput",
    "LEFT_EYE_LANDMARK_INDICES",
    "RIGHT_EYE_LANDMARK_INDICES",
]
