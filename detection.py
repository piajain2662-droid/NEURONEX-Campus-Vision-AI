"""YOLO-based person detection helpers."""


class PersonDetector:
    """Load YOLOv8n and detect only the person class in video frames."""

    def __init__(self, model_name: str = "yolov8n.pt") -> None:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Ultralytics is not installed. Install the packages in requirements.txt."
            ) from error

        self.model = YOLO(model_name)

    def detect_people(self, frame, confidence: float):
        """Return a frame annotated with person boxes and the number of people."""
        results = self.model.predict(
            source=frame,
            classes=[0],
            conf=confidence,
            verbose=False,
        )
        result = results[0]
        people_count = len(result.boxes) if result.boxes is not None else 0
        return result.plot(), people_count
