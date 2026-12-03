
import unittest

from cross_camera import (
    CrossCameraDeduplicator,
    OccupancyManager,
    OccupancyValidator,
    ZoneManager
)


class TestCrossCamera(unittest.TestCase):

    def test_deduplication(self):
        tracker = CrossCameraDeduplicator()

        tracker.register_match(
            "CAM_01", 7, "PERSON_001"
        )

        tracker.register_match(
            "CAM_02", 12, "PERSON_001"
        )

        self.assertEqual(
            tracker.get_global_id("CAM_01", 7),
            tracker.get_global_id("CAM_02", 12)
        )

    def test_unmatched_tracks_have_no_global_identity(self):
        tracker = CrossCameraDeduplicator()

        self.assertIsNone(tracker.get_global_id("CAM_01", 7))

    def test_entry(self):
        manager = OccupancyManager()
        manager.calibrate_zone("Library", 0)

        event = {
            "event": "ENTRY",
            "zone": "Library"
        }

        manager.process_event(event, "PERSON_001")

        self.assertEqual(
            manager.get_occupancy("Library"), 1
        )

    def test_duplicate_entry(self):
        manager = OccupancyManager()
        manager.calibrate_zone("Library", 0)

        event = {
            "event": "ENTRY",
            "zone": "Library"
        }

        manager.process_event(event, "PERSON_001")
        manager.process_event(event, "PERSON_001")

        self.assertEqual(
            manager.get_occupancy("Library"), 1
        )

    def test_exit(self):
        manager = OccupancyManager()
        manager.calibrate_zone("Library", 0)

        manager.process_event(
            {"event": "ENTRY", "zone": "Library"},
            "PERSON_001"
        )

        manager.process_event(
            {"event": "EXIT", "zone": "Library"},
            "PERSON_001"
        )

        self.assertEqual(
            manager.get_occupancy("Library"), 0
        )

    def test_validation(self):
        result = OccupancyValidator.validate(
            20, 5, 3, 22
        )

        self.assertTrue(result["valid"])

    def test_invalid_occupancy(self):
        result = OccupancyValidator.validate(
            20, 5, 3, 25
        )

        self.assertFalse(result["valid"])

    def test_zone_entry(self):
        zones = {
            "CAM_01": {
                "zone_id": "Library",
                "polygon": [
                    (0, 0),
                    (100, 0),
                    (100, 100),
                    (0, 100)
                ]
            }
        }

        manager = ZoneManager(zones)

        initial_observation = manager.update_position(
            "CAM_01", 7, (50, 50)
        )
        self.assertIsNone(initial_observation)
        manager.update_position("CAM_01", 7, (150, 150))
        event = manager.update_position("CAM_01", 7, (50, 50))

        self.assertEqual(event["event"], "ENTRY")

    def test_zone_exit(self):
        zones = {
            "CAM_01": {
                "zone_id": "Library",
                "polygon": [
                    (0, 0),
                    (100, 0),
                    (100, 100),
                    (0, 100)
                ]
            }
        }

        manager = ZoneManager(zones)

        initial_observation = manager.update_position(
            "CAM_01", 7, (50, 50)
        )
        self.assertIsNone(initial_observation)

        event = manager.update_position(
            "CAM_01", 7, (150, 150)
        )

        self.assertEqual(event["event"], "EXIT")

    def test_unknown_identity_does_not_change_zone_occupancy(self):
        manager = OccupancyManager()

        self.assertFalse(
            manager.process_event(
                {"event": "ENTRY", "zone": "Library"},
                None,
            )
        )
        self.assertIsNone(manager.get_occupancy("Library"))

    def test_uncalibrated_zone_keeps_occupancy_unknown_after_flow_events(self):
        manager = OccupancyManager()
        manager.process_event(
            {"event": "ENTRY", "zone": "Library"},
            "PERSON_001",
        )

        self.assertIsNone(manager.get_occupancy("Library"))
        self.assertEqual("unknown", manager.get_statistics("Library")["occupancy_status"])


if __name__ == "__main__":
    unittest.main()
