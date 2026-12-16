
import argparse
import os
import platform
import sys
import time
from pathlib import Path

import cv2

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from src.detector import VehicleDetector
from src.tracker import VehicleTracker
from src.appearance import extract_appearance
from src.camera_motion import CameraMotionEstimator
from src.motion_filter import MovingVehicleFilter
from src.video_utils import (
    open_video,
    create_video_writer,
    draw_tracks,
    draw_status,
)


def hardware_summary():
    """Return best-effort hardware information."""
    cpu = platform.processor() or platform.machine() or "Unknown CPU"
    logical_cores = os.cpu_count() or 0

    ram_gb = None
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        pass

    return cpu, logical_cores, ram_gb


def inspect_video(path):
    """Read video metadata and release the capture."""
    cap = open_video(path)

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        duration = frames / fps if fps > 0 else 0.0

        return {
            "fps": fps,
            "frames": frames,
            "width": width,
            "height": height,
            "duration": duration,
        }

    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(
        description="Custom small two-wheeler detection and tracking"
    )

    parser.add_argument(
        "--input",
        default=str(PROJECT_DIR / "data" / "processed.mp4"),
    )

    parser.add_argument(
        "--output",
        default=str(
            PROJECT_DIR / "outputs" / "tracked_motion_filtered.mp4"
        ),
    )

    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--max-age", type=int, default=10)
    parser.add_argument("--min-hits", type=int, default=3)

    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device: cpu or 0 for the first CUDA GPU",
    )

    parser.add_argument(
        "--strict-input",
        action="store_true",
        help="Require 1280x720, 10 FPS and at least 30 seconds",
    )

    args = parser.parse_args()

    # Validate command-line arguments.
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be between 0 and 1")

    if args.imgsz < 320 or args.imgsz % 32 != 0:
        parser.error("--imgsz must be >=320 and divisible by 32")

    if args.max_age < 1 or args.min_hits < 1:
        parser.error("--max-age and --min-hits must be positive")

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input video not found: {input_path}"
        )

    if input_path == output_path:
        raise ValueError(
            "Input and output paths must be different."
        )

    # Inspect input video.
    info = inspect_video(str(input_path))

    compliance = (
        info["width"] == 1280
        and info["height"] == 720
        and abs(info["fps"] - 10.0) <= 0.05
        and info["duration"] >= 30.0
    )

    print("\nINPUT VIDEO")
    print(
        f"{info['width']}x{info['height']} | "
        f"{info['fps']:.3f} FPS | "
        f"{info['frames']} frames | "
        f"{info['duration']:.2f} seconds"
    )

    print(
        f"Assignment format check: "
        f"{'PASS' if compliance else 'WARNING'}"
    )

    if not compliance:
        message = (
            "Expected 1280x720, 10 FPS and >=30 seconds. "
            "Use the prepared data/processed.mp4 input."
        )

        if args.strict_input:
            raise ValueError(message)

        print(f"WARNING: {message}")

    # Hardware information.
    cpu, cores, ram_gb = hardware_summary()

    print(f"Hardware: {cpu}; logical cores: {cores}")

    if ram_gb is not None:
        print(f"Installed RAM: {ram_gb:.1f} GB")

    print(f"Detector: YOLOv8n | device: {args.device}")
    print(
        f"Confidence: {args.confidence:.2f} | "
        f"imgsz: {args.imgsz}"
    )

    print(
        "Tracker: custom Kalman + Hungarian assignment "
        "+ HSV appearance"
    )

    print(
        "Camera compensation: "
        "Lucas-Kanade optical flow + RANSAC"
    )

    # Initialize detector.
    # Passing None allows Ultralytics to download yolov8n.pt
    # automatically if the weights are not available locally.
    detector = VehicleDetector(
        model_path=None,
        confidence=args.confidence,
        image_size=args.imgsz,
        device=args.device,
    )

    # Initialize custom tracker.
    tracker = VehicleTracker(
        max_age=args.max_age,
        min_hits=args.min_hits,
    )

    camera_estimator = CameraMotionEstimator()

    motion_filter = MovingVehicleFilter(
        min_hits=4,
        motion_threshold=7.0,
        max_match_distance=65.0,
        max_missed=4,
        history_length=5,
    )

    # Prepare output directory.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cap = open_video(str(input_path))

    fps = info["fps"]
    width = info["width"]
    height = info["height"]

    writer = create_video_writer(
        str(output_path),
        fps,
        width,
        height,
    )

    frame_number = 0
    total_detections = 0
    total_moving_detections = 0
    total_confirmed_appearances = 0
    camera_successes = 0

    frames_with_raw_detections = 0
    frames_with_moving_detections = 0

    start_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            frame_number += 1

            # Estimate camera motion.
            camera_transform = camera_estimator.estimate(frame)

            camera_successes += int(
                camera_estimator.last_success
            )

            # Detect vehicles.
            detections = detector.detect(frame)

            total_detections += len(detections)

            frames_with_raw_detections += int(
                bool(detections)
            )

            # Extract appearance descriptors.
            for detection in detections:
                detection["appearance"] = extract_appearance(
                    frame,
                    detection["bbox"],
                )

            # Identify moving detections.
            moving_detections = motion_filter.update(
                detections,
                camera_transform,
            )

            total_moving_detections += len(
                moving_detections
            )

            frames_with_moving_detections += int(
                bool(moving_detections)
            )

            # Update custom tracker.
            # All detections are passed to preserve identity
            # even when a vehicle temporarily becomes stationary.
            tracks = tracker.update(
                detections,
                camera_transform=camera_transform,
            )

            total_confirmed_appearances += len(tracks)

            elapsed = max(
                time.perf_counter() - start_time,
                1e-9,
            )

            processing_fps = frame_number / elapsed

            # Draw tracking results.
            annotated = draw_tracks(
                frame.copy(),
                tracks,
            )

            annotated = draw_status(
                annotated,
                frame_number,
                info["frames"],
                processing_fps,
            )

            camera_status = (
                f"Camera: "
                f"{'OK' if camera_estimator.last_success else 'FALLBACK'}"
                f" | Inliers: {camera_estimator.last_inliers}/"
                f"{camera_estimator.last_points}"
            )

            cv2.putText(
                annotated,
                camera_status,
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
            )

            cv2.putText(
                annotated,
                f"Raw: {len(detections)} | "
                f"Moving: {len(moving_detections)}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

            writer.write(annotated)

            if frame_number % 50 == 0:
                print(
                    f"Frame {frame_number}/{info['frames']} | "
                    f"raw detections: {total_detections} | "
                    f"moving detections: {total_moving_detections} | "
                    f"track appearances: "
                    f"{total_confirmed_appearances} | "
                    f"FPS: {processing_fps:.2f}"
                )

    finally:
        cap.release()
        writer.release()

    # Calculate performance.
    elapsed = time.perf_counter() - start_time

    end_to_end_fps = (
        frame_number / elapsed
        if elapsed > 0
        else 0.0
    )

    # Verify output video.
    if not output_path.is_file():
        raise RuntimeError(
            f"Output video was not created: {output_path}"
        )

    output_info = inspect_video(str(output_path))

    output_ok = (
        output_info["frames"] == frame_number
        and output_info["width"] == width
        and output_info["height"] == height
        and abs(output_info["fps"] - fps) <= 0.05
    )

    # Final report.
    print("\nFINAL RUN REPORT")
    print("=" * 58)

    print(
        f"Frames processed: "
        f"{frame_number}/{info['frames']}"
    )

    print(f"Raw detections: {total_detections}")
    print(f"Moving detections: {total_moving_detections}")

    print(
        f"Frames with raw detections: "
        f"{frames_with_raw_detections}"
    )

    print(
        f"Frames with moving detections: "
        f"{frames_with_moving_detections}"
    )

    print(
        "Confirmed track appearances "
        f"(not unique vehicles): "
        f"{total_confirmed_appearances}"
    )

    print(
        f"Unique track IDs created: "
        f"{tracker.next_track_id - 1}"
    )

    print(
        f"Accepted camera estimates: "
        f"{camera_successes}/"
        f"{max(frame_number - 1, 1)}"
    )

    print(f"Processing time: {elapsed:.2f} seconds")
    print(
        f"End-to-end throughput: "
        f"{end_to_end_fps:.2f} FPS"
    )

    print(
        f"Output video verification: "
        f"{'PASS' if output_ok else 'FAIL'}"
    )

    print(f"Output: {output_path}")

    tracker.print_association_summary()

    if end_to_end_fps < fps:
        print(
            "PERFORMANCE NOTE: processing is slower than "
            "input playback; this is offline processing, "
            "not real-time throughput."
        )

    if not output_ok:
        raise RuntimeError(
            "Output video failed post-write verification."
        )

    if frame_number != info["frames"]:
        raise RuntimeError(
            f"Processed {frame_number} frames, "
            f"expected {info['frames']}."
        )

    print("=" * 58)


if __name__ == "__main__":
    main()
