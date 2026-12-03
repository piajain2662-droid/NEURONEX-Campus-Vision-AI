"""Person detection with a reusable Ultralytics YOLO model."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DetectionResult:
    """Person detections for one frame, with boxes in x1, y1, x2, y2 order."""

    boxes: np.ndarray
    confidences: np.ndarray
    class_ids: np.ndarray


class PersonDetector:
    """Load YOLO weights once and detect COCO person instances in BGR frames."""

    def __init__(
        self,
        model_path: str | Path = "yolov8n.pt",
        confidence_threshold: float = 0.25,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "PersonDetector requires Ultralytics. Install it with "
                "`pip install ultralytics`."
            ) from exc

        self.confidence_threshold = confidence_threshold
        self.model = YOLO(str(model_path))

    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: float | None = None,
    ) -> DetectionResult:
        """Detect people in one OpenCV BGR frame."""
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a NumPy array.")
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise ValueError("frame must be a non-empty BGR image with 3 channels.")

        threshold = (
            self.confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")

        predictions = self.model.predict(
            source=frame,
            classes=[0],
            conf=threshold,
            verbose=False,
        )
        boxes = predictions[0].boxes
        if boxes is None or len(boxes) == 0:
            return self._empty_result()

        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32, copy=False)
        confidences = boxes.conf.cpu().numpy().astype(np.float32, copy=False)
        class_ids = boxes.cls.cpu().numpy().astype(np.int64, copy=False)

        person_mask = (class_ids == 0) & (
            confidences >= threshold
        )
        return DetectionResult(
            boxes=xyxy[person_mask],
            confidences=confidences[person_mask],
            class_ids=class_ids[person_mask],
        )

    @staticmethod
    def _empty_result() -> DetectionResult:
        return DetectionResult(
            boxes=np.empty((0, 4), dtype=np.float32),
            confidences=np.empty((0,), dtype=np.float32),
            class_ids=np.empty((0,), dtype=np.int64),
        )
