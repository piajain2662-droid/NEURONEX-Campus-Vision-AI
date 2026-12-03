import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, patch

import numpy as np
import pandas as pd

import app
import database
from detection import DetectionResult
from tracking import PersonTracker, TrackedPerson


class FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeBoxes:
    def __init__(self):
        self.xyxy = FakeTensor([[1, 2, 8, 9], [2, 3, 7, 8]])
        self.conf = FakeTensor([0.9, 0.5])
        self.cls = FakeTensor([0, 0])

    def __len__(self):
        return len(self.xyxy.values)


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def predict(self, **kwargs):
        self.kwargs = kwargs
        return [SimpleNamespace(boxes=FakeBoxes())]


class FakeTracker:
    def __init__(self, track_sequence):
        self.track_sequence = iter(track_sequence)

    def update(self, _detections):
        if not isinstance(_detections, DetectionResult):
            raise TypeError("expected DetectionResult")
        return [next(self.track_sequence)]


class DashboardPipelineIntegrationTests(unittest.TestCase):
    def test_detector_uses_sidebar_threshold_and_keeps_person_class_filter(self):
        detector = app.PersonDetector.__new__(app.PersonDetector)
        detector.confidence_threshold = 0.25
        detector.model = FakeModel()

        result = detector.detect(
            np.zeros((10, 10, 3), dtype=np.uint8),
            confidence_threshold=0.6,
        )

        self.assertEqual(0.6, detector.model.kwargs["conf"])
        self.assertEqual([0], detector.model.kwargs["classes"])
        self.assertEqual(1, len(result.boxes))
        self.assertAlmostEqual(0.9, float(result.confidences[0]))

    def test_tracker_frame_rate_uses_source_or_safe_fallback(self):
        self.assertEqual(12, app.tracker_frame_rate(12.0))
        self.assertEqual(5, app.tracker_frame_rate(5.0))
        self.assertEqual(1, app.tracker_frame_rate(0.5))
        self.assertEqual(30, app.tracker_frame_rate(0))
        self.assertEqual(30, app.tracker_frame_rate(float("nan")))

    def test_normalized_line_scales_to_low_resolution_frames(self):
        config = {
            "counting_line": {"x1": 0.5, "y1": 0.1, "x2": 0.5, "y2": 0.9}
        }

        self.assertEqual(
            ((32, 5), (32, 42)),
            app.pixel_counting_line(config, frame_width=64, frame_height=48),
        )

    def test_zone_polygon_initializes_zone_manager_without_fabricated_identity(self):
        camera_config = {
            "camera_id": "CAM-0001",
            "camera_name": "North Entrance",
            "zone_id": "ZONE-0001",
            "door_id": "DOOR-A1",
            "source_config": {
                "zone_polygon": [
                    [0.1, 0.1],
                    [0.9, 0.1],
                    [0.9, 0.9],
                    [0.1, 0.9],
                ]
            },
            "counting_line": {"x1": 0.0, "y1": 0.5, "x2": 1.0, "y2": 0.5},
            "entry_direction": "A to B",
        }
        state = SimpleNamespace(
            tracker=None,
            counter=None,
            camera_config=None,
            cross_camera_deduplicator=None,
            cross_camera_occupancy=None,
            cross_camera_initial_occupancy=None,
            zone_manager=None,
            integration_warning=None,
            boxes_notice=None,
            tracked_ids=None,
            current_occupancy=None,
            total_entries=None,
            total_exits=None,
            last_saved_entries=0,
            last_saved_exits=0,
        )

        with tempfile.TemporaryDirectory() as directory:
            db_path = str(Path(directory) / "zone.sqlite3")
            with (
                patch.dict(os.environ, {"NEURONEX_DB_PATH": db_path}),
                patch.object(app.st, "session_state", state),
                patch.object(app, "PersonTracker"),
            ):
                zone = database.create_zone("Polygon Zone")
                camera_config["zone_id"] = zone["zone_id"]
                app.create_runtime_processors(
                    10,
                    100,
                    100,
                    camera_config,
                    initial_occupancy=None,
                )

        self.assertIsNotNone(state.zone_manager)

    def test_configured_line_is_scaled_and_crossing_delta_is_persisted_once(self):
        camera_config = {
            "camera_id": "CAM-0001",
            "camera_name": "North Entrance",
            "zone_id": "ZONE-0001",
            "door_id": "DOOR-A1",
            "counting_line": {"x1": 0.0, "y1": 0.5, "x2": 1.0, "y2": 0.5},
            "entry_direction": "A to B",
        }
        tracker = FakeTracker(
            [
                TrackedPerson(7, (40, 10, 60, 30), 0.9, (50, 20)),
                TrackedPerson(7, (40, 70, 60, 90), 0.9, (50, 80)),
                TrackedPerson(7, (40, 70, 60, 90), 0.9, (50, 80)),
            ]
        )
        state = SimpleNamespace(
            tracker=None,
            counter=None,
            camera_config=None,
            integration_warning=None,
            boxes_notice=None,
            tracked_ids=None,
            current_occupancy=None,
            total_entries=None,
            total_exits=None,
            last_saved_entries=0,
            last_saved_exits=0,
        )
        no_detections = DetectionResult(
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

        with (
            patch.object(app.st, "session_state", state),
            patch.object(app, "PersonTracker", return_value=tracker),
            patch.object(app.database, "save_occupancy_record") as save_record,
        ):
            app.create_runtime_processors(10, 100, 100, camera_config, initial_occupancy=0)

            self.assertEqual((0.0, 50.0), state.counter.line_start)
            self.assertEqual((99.0, 50.0), state.counter.line_end)
            self.assertEqual("positive", state.counter.entry_direction)

            app.apply_tracking_and_counting(no_detections)
            app.apply_tracking_and_counting(no_detections)
            app.apply_tracking_and_counting(no_detections)

        self.assertEqual(1, state.total_entries)
        self.assertEqual(0, state.total_exits)
        self.assertEqual(1, state.current_occupancy)
        save_record.assert_called_once_with(
            {
                "camera_id": "CAM-0001",
                "camera_name": "North Entrance",
                "zone_id": "ZONE-0001",
                "door_id": "DOOR-A1",
                "entries": 1,
                "exits": 0,
                "current_occupancy": 1,
                "occupancy_status": "valid",
                "total_in": 1,
                "total_out": 0,
                "source_signature": None,
                "source_frame": None,
                "session_id": None,
                "processing_config_signature": ANY,
            }
        )

    def test_real_line_crossing_is_persisted_to_sqlite(self):
        track_sequence = [
            TrackedPerson(11, (40, 10, 60, 30), 0.9, (50, 20)),
            TrackedPerson(11, (40, 70, 60, 90), 0.9, (50, 80)),
        ]
        tracker = FakeTracker(track_sequence)
        state = SimpleNamespace(
            tracker=None,
            counter=None,
            camera_config=None,
            integration_warning=None,
            boxes_notice=None,
            tracked_ids=None,
            current_occupancy=None,
            total_entries=None,
            total_exits=None,
            last_saved_entries=0,
            last_saved_exits=0,
            video_signature="test-video-sha256",
            frame_count=1,
        )
        no_detections = DetectionResult(
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

        with tempfile.TemporaryDirectory() as directory:
            db_path = str(Path(directory) / "occupancy.sqlite3")
            with (
                patch.dict(os.environ, {"NEURONEX_DB_PATH": db_path}),
                patch.object(app.st, "session_state", state),
                patch.object(app, "PersonTracker", return_value=tracker),
            ):
                zone = database.create_zone("Test Zone")
                camera = database.register_camera(
                    {
                        "name": "Test Door",
                        "location": "Building entrance",
                        "zone_id": zone["zone_id"],
                        "door_id": "DOOR-T1",
                        "source_type": "Uploaded Video",
                        "source_config": {},
                        "status": "Active",
                        "counting_line": {
                            "x1": 0.0,
                            "y1": 0.5,
                            "x2": 1.0,
                            "y2": 0.5,
                        },
                        "entry_direction": "A to B",
                        "exit_direction": "B to A",
                        "confidence": 0.45,
                    }
                )
                camera_config = database.get_camera_configuration(camera["camera_id"])
                app.create_runtime_processors(
                    10,
                    100,
                    100,
                    camera_config,
                    initial_occupancy=0,
                )
                app.apply_tracking_and_counting(no_detections)
                app.apply_tracking_and_counting(no_detections)

                history = database.fetch_occupancy_history()

        self.assertEqual(1, len(history))
        record = history.iloc[0]
        self.assertEqual(camera["camera_id"], record["camera_id"])
        self.assertEqual(zone["zone_id"], record["zone_id"])
        self.assertEqual("DOOR-T1", record["door_id"])
        self.assertEqual(1, record["entries"])
        self.assertEqual(0, record["exits"])
        self.assertEqual(1, record["occupancy"])
        self.assertEqual(1, record["current_occupancy"])
        self.assertEqual(1, record["total_in"])
        self.assertEqual(0, record["total_out"])
        self.assertTrue(str(record["timestamp"]).endswith("+00:00"))

    def test_actual_track_crossing_persists_entry_event_to_sqlite(self):
        track_sequence = [
            TrackedPerson(23, (40, 10, 60, 30), 0.9, (50, 20)),
            TrackedPerson(23, (40, 70, 60, 90), 0.9, (50, 80)),
        ]
        tracker = FakeTracker(track_sequence)
        state = SimpleNamespace(
            tracker=None,
            counter=None,
            camera_config=None,
            cross_camera_deduplicator=None,
            cross_camera_occupancy=None,
            integration_warning=None,
            boxes_notice=None,
            tracked_ids=None,
            current_occupancy=None,
            total_entries=None,
            total_exits=None,
            last_saved_entries=0,
            last_saved_exits=0,
            video_signature="track-event-video",
            frame_count=2,
            processing_session_id=None,
        )
        no_detections = DetectionResult(
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

        with tempfile.TemporaryDirectory() as directory:
            db_path = str(Path(directory) / "track-events.sqlite3")
            with (
                patch.dict(os.environ, {"NEURONEX_DB_PATH": db_path}),
                patch.object(app.st, "session_state", state),
                patch.object(app, "PersonTracker", return_value=tracker),
            ):
                zone = database.create_zone("Track Event Zone")
                camera = database.register_camera(
                    {
                        "name": "Track Event Door",
                        "location": "Test entrance",
                        "zone_id": zone["zone_id"],
                        "door_id": "DOOR-TRACK",
                        "source_type": "Uploaded Video",
                        "source_config": {},
                        "status": "Active",
                        "counting_line": {
                            "x1": 0.0,
                            "y1": 0.5,
                            "x2": 1.0,
                            "y2": 0.5,
                        },
                        "entry_direction": "A to B",
                        "exit_direction": "B to A",
                        "confidence": 0.45,
                    }
                )
                database.register_door(
                    "DOOR-TRACK",
                    zone["zone_id"],
                    "Track Event Door",
                )
                session = database.start_processing_session(
                    {
                        "camera_id": camera["camera_id"],
                        "zone_id": zone["zone_id"],
                        "door_id": "DOOR-TRACK",
                        "source_type": "Uploaded Video",
                        "source_signature": "track-event-video",
                    }
                )
                state.processing_session_id = session["session_id"]
                camera_config = database.get_camera_configuration(camera["camera_id"])
                app.create_runtime_processors(
                    10,
                    100,
                    100,
                    camera_config,
                    initial_occupancy=0,
                )
                app.apply_tracking_and_counting(no_detections)
                app.apply_tracking_and_counting(no_detections)
                events = database.get_person_events(
                    camera_id=camera["camera_id"],
                    zone_id=zone["zone_id"],
                )

        self.assertEqual(1, len(events))
        self.assertEqual("ENTRY", events[0]["event_type"])
        self.assertEqual(23, events[0]["track_id"])
        self.assertEqual("track-event-video", events[0]["source_signature"])
        self.assertEqual(2, events[0]["source_frame"])
        self.assertEqual(session["session_id"], events[0]["session_id"])

    def test_unknown_baseline_records_crossings_without_fabricating_occupancy(self):
        state = SimpleNamespace(
            tracker=None,
            counter=None,
            camera_config=None,
            integration_warning=None,
            boxes_notice=None,
            tracked_ids=None,
            current_occupancy=None,
            total_entries=None,
            total_exits=None,
            last_saved_entries=0,
            last_saved_exits=0,
            video_signature="unknown-baseline-video",
            frame_count=3,
        )
        tracker = FakeTracker(
            [
                TrackedPerson(5, (40, 10, 60, 30), 0.9, (50, 20)),
                TrackedPerson(5, (40, 70, 60, 90), 0.9, (50, 80)),
            ]
        )
        no_detections = DetectionResult(
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.dict(
                    os.environ,
                    {"NEURONEX_DB_PATH": str(Path(directory) / "occupancy.sqlite3")},
                ),
                patch.object(app.st, "session_state", state),
                patch.object(app, "PersonTracker", return_value=tracker),
            ):
                zone = database.create_zone("Uncalibrated Zone")
                camera = database.register_camera(
                    {
                        "name": "Uncalibrated Door",
                        "location": "Building entrance",
                        "zone_id": zone["zone_id"],
                        "door_id": "DOOR-U1",
                        "source_type": "Uploaded Video",
                        "source_config": {},
                        "status": "Active",
                        "counting_line": {
                            "x1": 0.0,
                            "y1": 0.5,
                            "x2": 1.0,
                            "y2": 0.5,
                        },
                        "entry_direction": "A to B",
                        "exit_direction": "B to A",
                        "confidence": 0.45,
                    }
                )
                camera_config = database.get_camera_configuration(camera["camera_id"])
                app.create_runtime_processors(5, 64, 48, camera_config)
                app.apply_tracking_and_counting(no_detections)
                app.apply_tracking_and_counting(no_detections)
                history = database.fetch_occupancy_history()

        self.assertEqual(1, len(history))
        self.assertTrue(pd.isna(history.iloc[0]["occupancy"]))
        self.assertEqual("unknown", history.iloc[0]["occupancy_status"])
        self.assertEqual(1, history.iloc[0]["entries"])
        self.assertIsNone(state.current_occupancy)

    def test_actual_bytetrack_accepts_detection_result_and_empty_frames(self):
        tracker = PersonTracker(frame_rate=5, lost_track_buffer=5)
        detections = DetectionResult(
            np.array([[10, 10, 50, 80]], dtype=np.float32),
            np.array([0.95], dtype=np.float32),
            np.array([0], dtype=np.int64),
        )
        empty_detections = DetectionResult(
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

        frame_ids = [
            tuple(track.track_id for track in tracker.update(detections))
            for _ in range(5)
        ]
        empty_result = tracker.update(empty_detections)

        self.assertEqual((), frame_ids[0])
        self.assertTrue(all(ids == frame_ids[1] for ids in frame_ids[1:]))
        self.assertEqual(1, len(frame_ids[1]))
        self.assertEqual([], empty_result)


if __name__ == "__main__":
    unittest.main()
