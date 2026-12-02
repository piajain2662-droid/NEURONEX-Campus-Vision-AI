import os
import tempfile
import unittest
from pathlib import Path

import database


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
        self.assertTrue(saved["timestamp"].endswith("+00:00"))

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
