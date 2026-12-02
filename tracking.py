"""ByteTrack multi-object tracking for person detections."""

from dataclasses import dataclass

import numpy as np

from detection import DetectionResult


@dataclass(frozen=True)
class TrackedPerson:
    """A tracked person in one frame."""

    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    center: tuple[float, float]


class PersonTracker:
    """Keep ByteTrack state between frames and expose simple tracked records."""

    def __init__(
        self,
        frame_rate: int = 30,
        lost_track_buffer: int = 30,
    ) -> None:
        if frame_rate <= 0:
            raise ValueError("frame_rate must be positive.")
        if lost_track_buffer < 0:
            raise ValueError("lost_track_buffer cannot be negative.")

        try:
            import supervision as sv
            from trackers.core.bytetrack.tracker import ByteTrackTracker
        except ImportError as exc:
            raise ImportError(
                "PersonTracker requires Supervision and the trackers package "
                "for ByteTrack. Install them with `pip install -r requirements.txt`."
            ) from exc

        self._supervision = sv
        self._tracker_class = ByteTrackTracker
        self._frame_rate = frame_rate
        self._lost_track_buffer = lost_track_buffer
        self._tracker = self._create_tracker()

    def update(self, detections: DetectionResult) -> list[TrackedPerson]:
        """Update tracker state from this frame's person detections."""
        if not isinstance(detections, DetectionResult):
            raise TypeError("detections must be a DetectionResult.")

        boxes = np.asarray(detections.boxes, dtype=np.float32)
        confidences = np.asarray(detections.confidences, dtype=np.float32)
        class_ids = np.asarray(detections.class_ids, dtype=np.int64)
        if boxes.ndim != 2 or boxes.shape[1:] != (4,):
            raise ValueError("detections.boxes must have shape (N, 4).")
        if confidences.shape != (len(boxes),) or class_ids.shape != (len(boxes),):
            raise ValueError(
                "boxes, confidences, and class_ids must contain the same "
                "number of detections."
            )

        frame_detections = self._supervision.Detections(
            xyxy=boxes,
            confidence=confidences,
            class_id=class_ids,
        )
        tracked = self._tracker.update(frame_detections)
        if tracked.tracker_id is None or tracked.xyxy is None:
            return []

        tracked_confidences = tracked.confidence
        if tracked_confidences is None:
            raise RuntimeError("ByteTrack returned tracks without confidence scores.")

        output: list[TrackedPerson] = []
        for box, confidence, tracker_id in zip(
            tracked.xyxy, tracked_confidences, tracked.tracker_id
        ):
            if tracker_id is None or int(tracker_id) < 0:
                continue
            x1, y1, x2, y2 = (float(value) for value in box)
            output.append(
                TrackedPerson(
                    track_id=int(tracker_id),
                    bbox=(x1, y1, x2, y2),
                    confidence=float(confidence),
                    center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                )
            )
        return output

    def reset(self) -> None:
        """Discard tracker state before processing a new video."""
        self._tracker = self._create_tracker()

    def _create_tracker(self):
        return self._tracker_class(
            frame_rate=self._frame_rate,
            lost_track_buffer=self._lost_track_buffer,
            track_activation_threshold=0.25,
            minimum_consecutive_frames=1,
        )
