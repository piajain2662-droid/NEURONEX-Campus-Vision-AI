import os
import tempfile
import unittest
from pathlib import Path

import database


class DatabaseIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.original_database_path = os.environ.get("NEURONEX_DB_PATH")
        os.environ["NEURONEX_DB_PATH"] = str(
            Path(self.directory.name) / "integration.sqlite3"
        )
        self.zone_a = database.create_zone("Zone A", "First test zone")
        self.zone_b = database.create_zone("Zone B", "Second test zone")
        self.camera_a = database.register_camera(
            {
                "name": "Camera A",
                "location": "Entrance A",
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "source_type": "Uploaded Video",
                "source_config": {},
                "status": "Active",
                "counting_line": {"x1": 0, "y1": 0.5, "x2": 1, "y2": 0.5},
                "entry_direction": "A to B",
                "exit_direction": "B to A",
                "confidence": 0.45,
            }
        )
        database.register_door("DOOR-A", self.zone_a["zone_id"], "Entrance A")

    def tearDown(self):
        if self.original_database_path is None:
            os.environ.pop("NEURONEX_DB_PATH", None)
        else:
            os.environ["NEURONEX_DB_PATH"] = self.original_database_path
        self.directory.cleanup()

    def test_database_initialization_creates_required_tables(self):
        with database._connect() as connection:
            tables = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        self.assertTrue(
            {
                "zones",
                "cameras",
                "doors",
                "processing_sessions",
                "person_events",
                "zone_transitions",
                "cross_camera_associations",
                "occupancy_events",
            }.issubset(tables)
        )

    def test_processing_session_insertion_and_completion(self):
        session = database.start_processing_session(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "source_type": "Uploaded Video",
                "source_signature": "test-video",
            }
        )
        completed = database.finish_processing_session(session["session_id"], "completed")
        self.assertEqual("completed", completed["status"])
        self.assertIsNotNone(completed["ended_at"])

    def test_entry_and_exit_event_insertion_and_retrieval(self):
        entry = database.save_entry_exit_event(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "track_id": 12,
                "event_type": "ENTRY",
                "timestamp": "2026-12-03T14:05:23Z",
                "event_key": "entry-12-1",
            }
        )
        exit_event = database.save_entry_exit_event(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "track_id": 12,
                "event_type": "EXIT",
                "timestamp": "2026-12-03T14:06:23Z",
                "event_key": "exit-12-1",
            }
        )
        events = database.get_person_events(
            zone_id=self.zone_a["zone_id"],
            camera_id=self.camera_a["camera_id"],
        )
        self.assertTrue(entry)
        self.assertTrue(exit_event)
        self.assertEqual(["ENTRY", "EXIT"], [event["event_type"] for event in events])

    def test_entry_exit_and_occupancy_calculation(self):
        database.save_occupancy_snapshot(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "timestamp": "2026-12-03T14:00:00Z",
                "entries": 2,
                "exits": 0,
                "current_occupancy": 12,
                "occupancy_status": "valid",
            }
        )
        database.save_occupancy_snapshot(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "timestamp": "2026-12-03T14:01:00Z",
                "entries": 1,
                "exits": 3,
                "occupancy": 10,
                "occupancy_status": "valid",
            }
        )
        self.assertEqual(
            10,
            database.get_current_occupancy(
                zone_id=self.zone_a["zone_id"],
                camera_id=self.camera_a["camera_id"],
            ),
        )
        self.assertEqual(
            {"entries": 3, "exits": 3},
            database.get_entry_exit_summary(zone_id=self.zone_a["zone_id"]),
        )

    def test_duplicate_event_key_is_prevented_but_repeat_times_are_allowed(self):
        record = {
            "camera_id": self.camera_a["camera_id"],
            "zone_id": self.zone_a["zone_id"],
            "door_id": "DOOR-A",
            "track_id": 12,
            "event_type": "ENTRY",
            "timestamp": "2026-12-03T14:05:23Z",
            "event_key": "repeat-test",
        }
        self.assertTrue(database.save_entry_exit_event(record))
        self.assertFalse(database.save_entry_exit_event(record))
        later = {**record, "timestamp": "2026-12-03T14:10:23Z", "event_key": None}
        self.assertTrue(database.save_entry_exit_event(later))

    def test_multiple_zones_and_cameras_are_isolated(self):
        camera_b = database.register_camera(
            {
                "name": "Camera B",
                "location": "Entrance B",
                "zone_id": self.zone_b["zone_id"],
                "door_id": "DOOR-B",
                "source_type": "Uploaded Video",
                "source_config": {},
                "status": "Active",
                "counting_line": {"x1": 0, "y1": 0.5, "x2": 1, "y2": 0.5},
                "entry_direction": "A to B",
                "exit_direction": "B to A",
                "confidence": 0.45,
            }
        )
        for camera, zone, door in (
            (self.camera_a, self.zone_a, "DOOR-A"),
            (camera_b, self.zone_b, "DOOR-B"),
        ):
            database.save_occupancy_snapshot(
                {
                    "camera_id": camera["camera_id"],
                    "zone_id": zone["zone_id"],
                    "door_id": door,
                    "entries": 1,
                    "exits": 0,
                    "occupancy": 1,
                    "occupancy_status": "valid",
                }
            )
        self.assertEqual(
            1,
            database.get_current_occupancy(zone_id=self.zone_a["zone_id"]),
        )
        self.assertEqual(
            1,
            database.get_current_occupancy(zone_id=self.zone_b["zone_id"]),
        )

    def test_invalid_event_and_timestamp_are_rejected(self):
        base = {
            "camera_id": self.camera_a["camera_id"],
            "zone_id": self.zone_a["zone_id"],
            "door_id": "DOOR-A",
            "event_type": "OTHER",
        }
        with self.assertRaisesRegex(ValueError, "Event type"):
            database.save_entry_exit_event(base)
        with self.assertRaisesRegex(ValueError, "valid ISO 8601"):
            database.save_entry_exit_event(
                {**base, "event_type": "ENTRY", "timestamp": "not-a-time"}
            )

    def test_unknown_initial_occupancy_is_not_fabricated(self):
        database.save_occupancy_snapshot(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "entries": 1,
                "exits": 0,
                "occupancy": None,
                "occupancy_status": "unknown",
            }
        )
        self.assertIsNone(
            database.get_current_occupancy(zone_id=self.zone_a["zone_id"])
        )

    def test_zone_transition_and_cross_camera_association(self):
        session = database.start_processing_session(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "source_type": "Uploaded Video",
            }
        )
        self.assertTrue(
            database.associate_cross_camera_identity(
                {
                    "camera_id": self.camera_a["camera_id"],
                    "track_id": 12,
                    "global_id": "PERSON-001",
                    "confidence": 0.9,
                }
            )
        )
        self.assertTrue(
            database.save_zone_transition(
                {
                    "camera_id": self.camera_a["camera_id"],
                    "track_id": 12,
                    "global_id": "PERSON-001",
                    "from_zone_id": self.zone_a["zone_id"],
                    "to_zone_id": self.zone_b["zone_id"],
                    "session_id": session["session_id"],
                    "event_key": "transition-1",
                }
            )
        )

    def test_invalid_snapshot_rolls_back_without_partial_insert(self):
        with self.assertRaises(ValueError):
            database.save_occupancy_snapshot(
                {
                    "camera_id": self.camera_a["camera_id"],
                    "zone_id": self.zone_a["zone_id"],
                    "door_id": "DOOR-A",
                    "entries": -1,
                    "exits": 0,
                    "occupancy": 1,
                }
            )
        self.assertTrue(database.get_occupancy_history().empty)

    def test_historical_filtering_and_peak_zone_statistics(self):
        for hour, occupancy in ((10, 5), (11, 9), (12, 7)):
            database.save_occupancy_snapshot(
                {
                    "camera_id": self.camera_a["camera_id"],
                    "zone_id": self.zone_a["zone_id"],
                    "door_id": "DOOR-A",
                    "timestamp": f"2026-12-03T{hour}:00:00Z",
                    "entries": 1,
                    "exits": 0,
                    "occupancy": occupancy,
                    "occupancy_status": "valid",
                }
            )
        history = database.get_occupancy_history(
            zone_id=self.zone_a["zone_id"],
            start_time="2026-12-03T10:30:00Z",
            end_time="2026-12-03T12:30:00Z",
        )
        self.assertEqual(2, len(history))
        peak = database.get_peak_occupancy(zone_id=self.zone_a["zone_id"])
        self.assertEqual(9, peak["occupancy"])
        zone_stats = database.get_zone_statistics(self.zone_a["zone_id"])
        self.assertEqual(9, zone_stats[0]["peak_occupancy"])

    def test_duplicate_source_event_prevention_and_same_frame_multiple_people(self):
        session = database.start_processing_session(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "source_type": "Uploaded Video",
                "source_signature": "same-frame-video",
            }
        )
        common = {
            "camera_id": self.camera_a["camera_id"],
            "zone_id": self.zone_a["zone_id"],
            "door_id": "DOOR-A",
            "session_id": session["session_id"],
            "source_signature": "same-frame-video",
            "source_frame": 42,
            "event_type": "ENTRY",
            "timestamp": "2026-12-03T14:05:23Z",
        }
        self.assertTrue(
            database.save_entry_exit_event({**common, "track_id": 12})
        )
        self.assertFalse(
            database.save_entry_exit_event({**common, "track_id": 12})
        )
        self.assertTrue(
            database.save_entry_exit_event({**common, "track_id": 13})
        )
        events = database.get_person_events(
            session_id=session["session_id"],
            camera_id=self.camera_a["camera_id"],
            door_id="DOOR-A",
        )
        self.assertEqual(2, len(events))
        self.assertEqual({12, 13}, {event["track_id"] for event in events})

    def test_invalid_camera_zone_and_door_references_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not exist"):
            database.save_entry_exit_event(
                {
                    "camera_id": "CAM-MISSING",
                    "zone_id": self.zone_a["zone_id"],
                    "door_id": "DOOR-A",
                    "track_id": 12,
                    "event_type": "ENTRY",
                }
            )
        with self.assertRaisesRegex(ValueError, "does not match camera"):
            database.save_entry_exit_event(
                {
                    "camera_id": self.camera_a["camera_id"],
                    "zone_id": self.zone_b["zone_id"],
                    "door_id": "DOOR-A",
                    "track_id": 12,
                    "event_type": "ENTRY",
                }
            )
        with self.assertRaisesRegex(ValueError, "does not match camera"):
            database.save_entry_exit_event(
                {
                    "camera_id": self.camera_a["camera_id"],
                    "zone_id": self.zone_a["zone_id"],
                    "door_id": "DOOR-MISSING",
                    "track_id": 12,
                    "event_type": "ENTRY",
                }
            )

    def test_known_and_unknown_zone_initial_occupancy(self):
        known = database.set_zone_initial_occupancy(
            self.zone_a["zone_id"],
            25,
        )
        self.assertEqual("known", known["status"])
        self.assertEqual(25, known["initial_occupancy"])

        unknown = database.set_zone_initial_occupancy(
            self.zone_b["zone_id"],
            None,
        )
        self.assertEqual("unknown", unknown["status"])
        self.assertIsNone(unknown["initial_occupancy"])
        self.assertIsNone(
            database.get_current_occupancy(zone_id=self.zone_b["zone_id"])
        )

    def test_initial_occupancy_calculates_previous_plus_flow(self):
        database.set_zone_initial_occupancy(self.zone_a["zone_id"], 10)
        session = database.start_processing_session(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "source_type": "Uploaded Video",
            }
        )
        database.save_entry_exit_event(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "track_id": 12,
                "event_type": "ENTRY",
                "session_id": session["session_id"],
            }
        )
        database.save_entry_exit_event(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "track_id": 13,
                "event_type": "EXIT",
                "session_id": session["session_id"],
            }
        )
        self.assertEqual(
            10,
            database.get_current_occupancy(zone_id=self.zone_a["zone_id"]),
        )

    def test_door_filtered_event_retrieval(self):
        camera_b = database.register_camera(
            {
                "name": "Camera B",
                "location": "Entrance B",
                "zone_id": self.zone_b["zone_id"],
                "door_id": "DOOR-B",
                "source_type": "Uploaded Video",
                "source_config": {},
                "status": "Active",
                "counting_line": {"x1": 0, "y1": 0.5, "x2": 1, "y2": 0.5},
                "entry_direction": "A to B",
                "exit_direction": "B to A",
                "confidence": 0.45,
            }
        )
        database.register_door("DOOR-B", self.zone_b["zone_id"], "Entrance B")
        database.save_entry_exit_event(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "track_id": 12,
                "event_type": "ENTRY",
            }
        )
        database.save_entry_exit_event(
            {
                "camera_id": camera_b["camera_id"],
                "zone_id": self.zone_b["zone_id"],
                "door_id": "DOOR-B",
                "track_id": 15,
                "event_type": "EXIT",
            }
        )
        door_a_events = database.get_person_events(door_id="DOOR-A")
        door_b_events = database.get_person_events(door_id="DOOR-B")
        self.assertEqual(["ENTRY"], [event["event_type"] for event in door_a_events])
        self.assertEqual(["EXIT"], [event["event_type"] for event in door_b_events])

    def test_occupancy_timestamp_timezone_naive_is_normalized_to_utc(self):
        database.save_occupancy_snapshot(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "timestamp": "2026-12-03T14:05:23",
                "entries": 1,
                "exits": 0,
                "occupancy": 1,
                "occupancy_status": "valid",
            }
        )
        history = database.get_occupancy_history(
            zone_id=self.zone_a["zone_id"]
        )
        self.assertTrue(history.iloc[0]["timestamp"].endswith("+00:00"))

    def test_replay_in_separate_session_allows_same_source_frame(self):
        first_session = database.start_processing_session(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "source_type": "Uploaded Video",
                "source_signature": "repeat-video",
            }
        )
        second_session = database.start_processing_session(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "source_type": "Uploaded Video",
                "source_signature": "repeat-video",
            }
        )
        record = {
            "camera_id": self.camera_a["camera_id"],
            "zone_id": self.zone_a["zone_id"],
            "door_id": "DOOR-A",
            "entries": 1,
            "exits": 0,
            "current_occupancy": 1,
            "occupancy_status": "valid",
            "total_in": 1,
            "total_out": 0,
            "source_signature": "repeat-video",
            "source_frame": 42,
        }
        self.assertTrue(
            database.save_occupancy_snapshot(
                {**record, "session_id": first_session["session_id"]}
            )
        )
        self.assertTrue(
            database.save_occupancy_snapshot(
                {**record, "session_id": second_session["session_id"]}
            )
        )
        history = database.get_occupancy_history(
            zone_id=self.zone_a["zone_id"]
        )
        self.assertEqual(2, len(history))

    def test_conflict_within_one_session_is_rejected_without_overwrite(self):
        session = database.start_processing_session(
            {
                "camera_id": self.camera_a["camera_id"],
                "zone_id": self.zone_a["zone_id"],
                "door_id": "DOOR-A",
                "source_type": "Uploaded Video",
                "source_signature": "conflict-video",
            }
        )
        record = {
            "camera_id": self.camera_a["camera_id"],
            "zone_id": self.zone_a["zone_id"],
            "door_id": "DOOR-A",
            "entries": 1,
            "exits": 0,
            "current_occupancy": 1,
            "occupancy_status": "valid",
            "total_in": 1,
            "total_out": 0,
            "source_signature": "conflict-video",
            "source_frame": 42,
            "session_id": session["session_id"],
        }
        self.assertTrue(database.save_occupancy_snapshot(record))
        with self.assertRaisesRegex(ValueError, "different counting results"):
            database.save_occupancy_snapshot(
                {**record, "entries": 2, "total_in": 2, "current_occupancy": 2}
            )
        history = database.get_occupancy_history(
            session_id=session["session_id"]
        )
        self.assertEqual(1, len(history))
        self.assertEqual(1, history.iloc[0]["occupancy"])


if __name__ == "__main__":
    unittest.main()
