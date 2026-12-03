import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

import database
import pandas as pd


class CameraDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.original_database_path = os.environ.get("NEURONEX_DB_PATH")
        os.environ["NEURONEX_DB_PATH"] = str(
            Path(self.temporary_directory.name) / "campus.sqlite3"
        )

    def tearDown(self):
        if self.original_database_path is None:
            os.environ.pop("NEURONEX_DB_PATH", None)
        else:
            os.environ["NEURONEX_DB_PATH"] = self.original_database_path
        self.temporary_directory.cleanup()

    def create_zone(self):
        return database.create_zone("Block A", "North teaching block")

    def camera_payload(self, zone_id):
        return {
            "name": "North Entrance",
            "location": "Ground floor",
            "zone_id": zone_id,
            "door_id": "DOOR-A1",
            "source_type": "Uploaded Video",
            "source_config": {"video_name": "entrance-sample.mp4"},
            "status": "Active",
            "counting_line": {"x1": 0.5, "y1": 0.1, "x2": 0.5, "y2": 0.9},
            "entry_direction": "A to B",
            "exit_direction": "B to A",
            "confidence": 0.45,
        }

    def test_registration_generates_unique_ids_and_persists_configuration(self):
        zone = self.create_zone()
        first = database.register_camera(self.camera_payload(zone["zone_id"]))
        second_payload = self.camera_payload(zone["zone_id"])
        second_payload["name"] = "South Entrance"
        second_payload["door_id"] = "DOOR-A2"
        second = database.register_camera(second_payload)

        self.assertNotEqual(first["camera_id"], second["camera_id"])
        self.assertEqual("CAM-0001", first["camera_id"])
        self.assertEqual("CAM-0002", second["camera_id"])
        self.assertEqual(
            {"video_name": "entrance-sample.mp4"},
            database.get_camera(first["camera_id"])["source_config"],
        )
        self.assertEqual(2, database.get_zone(zone["zone_id"])["camera_count"])
        self.assertEqual(2, len(database.list_cameras()))

    def test_edit_and_delete_camera_are_persistent(self):
        zone = self.create_zone()
        camera = database.register_camera(self.camera_payload(zone["zone_id"]))
        updated_payload = self.camera_payload(zone["zone_id"])
        updated_payload.update(
            {
                "name": "Renamed Entrance",
                "door_id": "DOOR-A3",
                "status": "Inactive",
                "confidence": 0.7,
            }
        )

        updated = database.update_camera(camera["camera_id"], updated_payload)
        self.assertEqual("Renamed Entrance", updated["name"])
        self.assertEqual("DOOR-A3", updated["door_id"])
        self.assertEqual("Inactive", updated["status"])
        self.assertEqual(0.7, updated["confidence"])
        self.assertEqual("Renamed Entrance", database.get_camera(camera["camera_id"])["name"])

        self.assertTrue(database.delete_camera(camera["camera_id"]))
        self.assertIsNone(database.get_camera(camera["camera_id"]))
        self.assertFalse(database.delete_camera(camera["camera_id"]))

        next_camera = database.register_camera(self.camera_payload(zone["zone_id"]))
        self.assertEqual("CAM-0002", next_camera["camera_id"])

    def test_camera_configuration_contract_contains_zone_door_and_counting_settings(self):
        zone = self.create_zone()
        camera = database.register_camera(self.camera_payload(zone["zone_id"]))

        config = database.get_camera_configuration(camera["camera_id"])

        self.assertEqual(camera["camera_id"], config["camera_id"])
        self.assertEqual(zone["zone_id"], config["zone_id"])
        self.assertEqual("DOOR-A1", config["door_id"])
        self.assertEqual("A to B", config["entry_direction"])
        self.assertEqual("B to A", config["exit_direction"])
        self.assertEqual(0.45, config["confidence"])
        self.assertEqual({"x1": 0.5, "x2": 0.5, "y1": 0.1, "y2": 0.9}, config["counting_line"])

    def test_occupancy_records_preserve_camera_zone_door_and_timestamp(self):
        record = {
            "camera_id": "CAM-0001",
            "zone_id": "ZONE-0001",
            "door_id": "DOOR-A1",
            "camera_name": "North Entrance",
            "timestamp": "2026-12-02T12:00:00Z",
            "entries": 3,
            "exits": 1,
            "current_occupancy": 2,
            "total_in": 3,
            "total_out": 1,
        }

        database.save_occupancy_record(record)
        history = database.fetch_occupancy_history()

        self.assertEqual(1, len(history))
        saved = history.iloc[0].to_dict()
        self.assertEqual("CAM-0001", saved["camera_id"])
        self.assertEqual("ZONE-0001", saved["zone_id"])
        self.assertEqual("DOOR-A1", saved["door_id"])
        self.assertEqual(3, saved["entries"])
        self.assertEqual(1, saved["exits"])
        self.assertEqual(2, saved["occupancy"])
        self.assertEqual(2, saved["current_occupancy"])
        self.assertEqual(3, saved["total_in"])
        self.assertEqual(1, saved["total_out"])
        self.assertEqual("valid", saved["occupancy_status"])
        self.assertTrue(saved["timestamp"].endswith("+00:00"))

    def test_unknown_and_inconsistent_occupancy_are_explicit_and_video_frames_idempotent(self):
        unknown_record = {
            "camera_id": "CAM-0001",
            "zone_id": "ZONE-0001",
            "door_id": "DOOR-A1",
            "entries": 1,
            "exits": 0,
            "timestamp": "2026-03-01T12:00:00Z",
            "current_occupancy": None,
            "occupancy_status": "unknown",
            "total_in": 1,
            "total_out": 0,
            "source_signature": "video-sha256",
            "source_frame": 15,
        }

        self.assertTrue(database.save_occupancy_record(unknown_record))
        replay = {**unknown_record, "timestamp": "2026-03-02T12:00:00Z"}
        self.assertFalse(database.save_occupancy_record(replay))

        inconsistent_record = {
            **unknown_record,
            "entries": 0,
            "exits": 1,
            "timestamp": "2026-03-03T12:00:00Z",
            "current_occupancy": -1,
            "occupancy_status": "inconsistent",
            "total_in": 0,
            "total_out": 1,
            "source_frame": 16,
        }
        self.assertTrue(database.save_occupancy_record(inconsistent_record))

        history = database.fetch_occupancy_history()
        self.assertEqual(2, len(history))
        self.assertTrue(pd.isna(history.iloc[0]["occupancy"]))
        self.assertEqual("unknown", history.iloc[0]["occupancy_status"])
        self.assertEqual(-1, history.iloc[1]["occupancy"])
        self.assertEqual("inconsistent", history.iloc[1]["occupancy_status"])

    def test_replay_conflict_is_reported_instead_of_silently_overwriting(self):
        record = {
            "camera_id": "CAM-0001",
            "zone_id": "ZONE-0001",
            "door_id": "DOOR-A1",
            "entries": 1,
            "exits": 0,
            "current_occupancy": 1,
            "total_in": 1,
            "total_out": 0,
            "source_signature": "video-sha256",
            "source_frame": 15,
        }
        database.save_occupancy_record(record)
        with self.assertRaisesRegex(ValueError, "different counting results"):
            database.save_occupancy_record({**record, "entries": 2, "total_in": 2})

    def test_legacy_occupancy_rows_survive_additive_total_columns_migration(self):
        database_path = Path(os.environ["NEURONEX_DB_PATH"])
        connection = sqlite3.connect(database_path)
        try:
            connection.execute(
                """
                CREATE TABLE occupancy_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    camera_name TEXT,
                    zone_id TEXT NOT NULL,
                    door_id TEXT NOT NULL,
                    occupancy INTEGER NOT NULL,
                    entries INTEGER NOT NULL,
                    exits INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO occupancy_events(
                    timestamp, camera_id, camera_name, zone_id, door_id,
                    occupancy, entries, exits
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "2026-03-01T10:00:00+00:00",
                    "CAM-0001",
                    "North Entrance",
                    "ZONE-0001",
                    "DOOR-A1",
                    4,
                    5,
                    1,
                ),
            )
            connection.commit()
        finally:
            connection.close()

        history = database.fetch_occupancy_history()

        self.assertEqual(1, len(history))
        self.assertEqual(4, history.iloc[0]["current_occupancy"])
        self.assertEqual(5, history.iloc[0]["entries"])
        self.assertEqual(1, history.iloc[0]["exits"])
        self.assertTrue(pd.isna(history.iloc[0]["total_in"]))
        self.assertTrue(pd.isna(history.iloc[0]["total_out"]))
        self.assertEqual("unverified", history.iloc[0]["occupancy_status"])

        database.save_occupancy_record(
            {
                "camera_id": "CAM-0001",
                "zone_id": "ZONE-0001",
                "door_id": "DOOR-A1",
                "entries": 0,
                "exits": 1,
                "current_occupancy": None,
                "occupancy_status": "unknown",
                "source_signature": "legacy-migration-video",
                "source_frame": 9,
            }
        )
        migrated_history = database.fetch_occupancy_history()
        self.assertEqual(2, len(migrated_history))
        unknown = migrated_history.loc[
            migrated_history["occupancy_status"] == "unknown"
        ].iloc[0]
        self.assertTrue(pd.isna(unknown["occupancy"]))

    def test_camera_requires_an_existing_zone_and_valid_counting_directions(self):
        payload = self.camera_payload("ZONE-MISSING")
        with self.assertRaisesRegex(ValueError, "does not exist"):
            database.register_camera(payload)

        zone = self.create_zone()
        payload = self.camera_payload(zone["zone_id"])
        payload["exit_direction"] = payload["entry_direction"]
        with self.assertRaisesRegex(ValueError, "must be opposite"):
            database.register_camera(payload)
        self.assertEqual([], database.list_cameras())


if __name__ == "__main__":
    unittest.main()
