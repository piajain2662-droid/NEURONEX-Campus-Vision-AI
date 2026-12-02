"""Run the detection, tracking, and line-counting pipeline on an MP4 video."""

import argparse
import sys
from pathlib import Path

import cv2

from counting import LineCounter
from detection import PersonDetector
from tracking import PersonTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the campus people-counting pipeline on a video."
    )
    parser.add_argument(
        "video",
        help="Path to an input video file, for example campus.mp4",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO weights path (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Person detection confidence threshold from 0 to 1 (default: 0.25)",
    )
    parser.add_argument(
        "--deadband",
        type=float,
        default=5.0,
        help="Counting-line deadband in pixels (default: 5)",
    )
    parser.add_argument(
        "--output",
        default="output/processed_video.mp4",
        help="Processed video output path (default: output/processed_video.mp4)",
    )
    return parser.parse_args()


def run(
    video_path: str,
    model_path: str,
    confidence: float,
    deadband: float,
    output_path: str,
) -> None:
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not open video '{video_path}'. Check the path and video codec."
        )

    writer = None
    window_name = "CampusFlow AI - press Q to exit"
    processing_completed = False
    try:
        has_frame, frame = capture.read()
        if not has_frame or frame is None:
            raise RuntimeError(f"No readable video frames found in '{video_path}'.")

        height, width = frame.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        frame_rate = max(1, round(fps))

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_file),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(
                f"Could not create output video '{output_file}'. "
                "Check that the MP4 codec is available."
            )

        detector = PersonDetector(
            model_path=model_path,
            confidence_threshold=confidence,
        )
        tracker = PersonTracker(frame_rate=frame_rate)
        line_y = height // 2
        counter = LineCounter(
            line_start=(0, line_y),
            line_end=(width - 1, line_y),
            # For a left-to-right horizontal line, positive is downward.
            entry_direction="positive",
            deadband=deadband,
        )

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        while has_frame and frame is not None:
            detections = detector.detect(frame)
            tracks = tracker.update(detections)
            statistics = counter.update(tracks)

            processed = frame.copy()
            cv2.line(
                processed,
                (0, line_y),
                (width - 1, line_y),
                (0, 0, 0),
                7,
            )
            cv2.line(
                processed,
                (0, line_y),
                (width - 1, line_y),
                (0, 255, 255),
                3,
            )
            for track in tracks:
                x1, y1, x2, y2 = (int(value) for value in track.bbox)
                cv2.rectangle(processed, (x1, y1), (x2, y2), (0, 255, 0), 2)
                track_label = f"ID {track.track_id}"
                (label_width, label_height), baseline = cv2.getTextSize(
                    track_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )
                label_top = max(0, y1 - label_height - baseline - 8)
                cv2.rectangle(
                    processed,
                    (x1, label_top),
                    (x1 + label_width + 10, label_top + label_height + baseline + 8),
                    (0, 150, 0),
                    cv2.FILLED,
                )
                cv2.putText(
                    processed,
                    track_label,
                    (x1 + 5, label_top + label_height + 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

            panel_height = 54
            cv2.rectangle(
                processed,
                (0, 0),
                (width, panel_height),
                (25, 25, 25),
                cv2.FILLED,
            )
            metrics = (
                (f"ENTRY: {statistics['total_in']} (down)", (70, 235, 100)),
                (f"EXIT: {statistics['total_out']} (up)", (80, 110, 255)),
                (
                    f"CURRENT OCCUPANCY: {statistics['current_occupancy']}",
                    (255, 230, 80),
                ),
            )
            section_width = max(1, width // len(metrics))
            for index, (text, color) in enumerate(metrics):
                x = 12 + index * section_width
                cv2.putText(
                    processed,
                    text,
                    (x, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            writer.write(processed)
            cv2.imshow(window_name, processed)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            has_frame, frame = capture.read()
        else:
            processing_completed = True
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    if processing_completed:
        print(f"Video processing complete. Saved processed video to '{output_path}'.")
    else:
        print(f"Processing stopped by user. Partial output saved to '{output_path}'.")


def main() -> int:
    args = parse_args()
    try:
        run(
            video_path=args.video,
            model_path=args.model,
            confidence=args.confidence,
            deadband=args.deadband,
            output_path=args.output,
        )
    except (
        cv2.error,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"AI pipeline error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
