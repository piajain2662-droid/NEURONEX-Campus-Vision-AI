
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
        tracker.register_match("CAM_01", 7, "PERSON_001")
        tracker.register_match("CAM_02", 12, "PERSON_001")

        self.assertEqual(
            tracker.get_global_id("CAM_01", 7),
            tracker.get_global_id("CAM_02", 12)
        )

    def test_entry(self):
        manager = OccupancyManager({"Library": 0})
        event = {"event": "ENTRY", "zone": "Library"}

        self.assertTrue(manager.process_event(event, "PERSON_001"))
        self.assertEqual(manager.get_occupancy("Library"), 1)

    def test_duplicate_entry(self):
        manager = OccupancyManager({"Library": 0})
        event = {"event": "ENTRY", "zone": "Library"}

        manager.process_event(event, "PERSON_001")
        manager.process_event(event, "PERSON_001")

        self.assertEqual(manager.get_occupancy("Library"), 1)

    def test_exit(self):
        manager = OccupancyManager({"Library": 0})

        manager.process_event(
            {"event": "ENTRY", "zone": "Library"}, "PERSON_001"
        )
        manager.process_event(
            {"event": "EXIT", "zone": "Library"}, "PERSON_001"
        )

        self.assertEqual(manager.get_occupancy("Library"), 0)

    def test_validation(self):
        result = OccupancyValidator.validate(20, 5, 3, 22)
        self.assertTrue(result["valid"])

    def test_invalid_occupancy(self):
        result = OccupancyValidator.validate(20, 5, 3, 25)
        self.assertFalse(result["valid"])

    def test_zone_entry(self):
        zones = {
            "CAM_01": {
                "zone_id": "Library",
                "polygon": [
                    (0, 0), (100, 0),
                    (100, 100), (0, 100)
                ]
            }
        }

        manager = ZoneManager(zones)
        event = manager.update_position("CAM_01", 7, (50, 50))

        self.assertEqual(event["event"], "ENTRY")

    def test_zone_exit(self):
        zones = {
            "CAM_01": {
                "zone_id": "Library",
                "polygon": [
                    (0, 0), (100, 0),
                    (100, 100), (0, 100)
                ]
            }
        }

        manager = ZoneManager(zones)
        manager.update_position("CAM_01", 7, (50, 50))
        event = manager.update_position("CAM_01", 7, (150, 150))

        self.assertEqual(event["event"], "EXIT")

    def test_unknown_initial_occupancy(self):
        manager = OccupancyManager()
        self.assertIsNone(manager.get_occupancy("Library"))

    def test_initial_occupancy(self):
        manager = OccupancyManager({"Library": 20})
        self.assertEqual(manager.get_occupancy("Library"), 20)

    def test_negative_initial_occupancy_rejected(self):
        manager = OccupancyManager()
        with self.assertRaises(ValueError):
            manager.set_initial_occupancy("Library", -1)


if __name__ == "__main__":
    unittest.main()
