"""Pytest configuration and shared synthetic helpers for vision tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@dataclass
class FakeLandmark:
    """Minimal MediaPipe NormalizedLandmark substitute for unit tests."""

    x: float
    y: float
    z: float = 0.0
    visibility: float | None = None
    presence: float | None = None


@dataclass
class FakeCategory:
    """Minimal MediaPipe Category substitute for blendshape unit tests."""

    index: int | None = None
    score: float | None = None
    category_name: str | None = None
    display_name: str | None = None


@dataclass
class FakeLandmarkerResult:
    """Minimal MediaPipe FaceLandmarkerResult substitute."""

    face_landmarks: list[list[Any]]
    face_blendshapes: list[list[Any]]
    facial_transformation_matrixes: list[np.ndarray]


def build_synthetic_face_landmarks(count: int = 478) -> list[FakeLandmark]:
    """Create deterministic normalized landmarks with realistic face geometry."""
    landmarks = [FakeLandmark(x=0.5, y=0.5, z=0.0) for _ in range(count)]

    # Six-point eye contours for EAR geometry.
    left_eye_coords = {
        362: (0.56, 0.42),
        385: (0.59, 0.40),
        387: (0.62, 0.40),
        263: (0.65, 0.42),
        373: (0.62, 0.44),
        380: (0.59, 0.44),
    }
    right_eye_coords = {
        33: (0.35, 0.42),
        160: (0.38, 0.40),
        158: (0.41, 0.40),
        133: (0.44, 0.42),
        153: (0.41, 0.44),
        144: (0.38, 0.44),
    }
    # PnP canonical reference points.
    pnp_coords = {
        1: (0.50, 0.54),    # Nose tip
        152: (0.50, 0.78),  # Chin
        291: (0.58, 0.65),  # Left mouth corner
        61: (0.42, 0.65),   # Right mouth corner
    }

    for idx, (x, y) in {**left_eye_coords, **right_eye_coords, **pnp_coords}.items():
        if idx < count:
            landmarks[idx] = FakeLandmark(x=x, y=y, z=0.0)

    return landmarks
