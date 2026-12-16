"""Standalone physical webcam and FaceTracker verification script.

Usage (from repository root):
    python tests/vision/standalone_webcam_test.py
    python tests/vision/standalone_webcam_test.py --duration 10 --preview
    python tests/vision/standalone_webcam_test.py --model-path assets/face_landmarker.task

All video frames are processed strictly in memory and never saved to disk.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from blinkflow.config import WebcamConfig
from blinkflow.models import SensorStatus, utc_now
from blinkflow.vision.face_tracker import FaceTracker
from blinkflow.vision.webcam import WebcamCapture


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the standalone webcam test."""
    parser = argparse.ArgumentParser(
        description="Standalone BlinkFlow webcam + MediaPipe FaceLandmarker check."
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Zero-based OpenCV camera index (default: 0).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("assets/face_landmarker.task"),
        help="Path to local MediaPipe face_landmarker.task model asset.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Maximum run duration in seconds (default: 10.0).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Display an in-memory OpenCV preview window (press 'q' to exit).",
    )
    return parser.parse_args()


def main() -> int:
    """Run live webcam capture and optional FaceTracker verification."""
    args = parse_args()
    cfg = WebcamConfig(
        camera_index=args.camera_index,
        face_landmarker_model_path=args.model_path,
    )

    webcam = WebcamCapture(cfg)
    tracker = FaceTracker(cfg.face_landmarker_model_path)

    cam_status = webcam.start_camera()
    print(f"Webcam startup status: {cam_status.value}")
    if cam_status != SensorStatus.ACTIVE:
        print("Camera unavailable or permission denied; exiting cleanly.")
        webcam.stop_camera()
        return 1

    tracker_status = tracker.initialize()
    print(f"FaceTracker initialization status: {tracker_status.value}")
    if tracker_status != SensorStatus.ACTIVE:
        print(
            f"Note: FaceLandmarker model not active at '{cfg.face_landmarker_model_path}'. "
            "Continuing with webcam-only frame verification."
        )

    start_time = time.monotonic()
    frames_processed = 0

    try:
        while (time.monotonic() - start_time) < args.duration:
            frame_rgb, frame_ts, status = webcam.get_latest_frame_info()
            if frame_rgb is None or frame_ts is None:
                time.sleep(0.03)
                continue

            frames_processed += 1
            if tracker_status == SensorStatus.ACTIVE:
                tracking = tracker.process_frame(frame_rgb, frame_ts or utc_now())
                latest = tracker.get_latest_features()
                pose = latest.head_pose if latest is not None else tracking.head_pose
                blends = tracking.eye_blendshapes
                blink_l = (
                    f"{blends.eye_blink_left:.2f}"
                    if blends and blends.eye_blink_left is not None
                    else "None"
                )
                blink_r = (
                    f"{blends.eye_blink_right:.2f}"
                    if blends and blends.eye_blink_right is not None
                    else "None"
                )
                pitch = f"{pose.pitch_deg:.1f}" if pose.pitch_deg is not None else "None"
                yaw = f"{pose.yaw_deg:.1f}" if pose.yaw_deg is not None else "None"
                roll = f"{pose.roll_deg:.1f}" if pose.roll_deg is not None else "None"
                print(
                    f"[{frames_processed:04d}] cam={status.value} "
                    f"face={tracking.status.value} conf={tracking.confidence:.2f} "
                    f"blinkL={blink_l} blinkR={blink_r} "
                    f"pose(p={pitch}, y={yaw}, r={roll})"
                )
            else:
                print(
                    f"[{frames_processed:04d}] cam={status.value} "
                    f"shape={frame_rgb.shape}"
                )

            if args.preview:
                preview_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                cv2.imshow("BlinkFlow Standalone Webcam Preview (in-memory)", preview_bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        if args.preview:
            cv2.destroyAllWindows()
        tracker.close()
        webcam.stop_camera()
        print("Clean shutdown complete: camera and face tracker released.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
