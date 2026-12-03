import unittest
from datetime import date, time

import pandas as pd

import reports
import visualization


class OccupancyAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.DataFrame(
            [
                {
                    "timestamp": "2026-03-01T07:30:00+00:00",
                    "camera_id": "CAM-1",
                    "camera_name": "North",
                    "zone_id": "ZONE-A",
                    "door_id": "DOOR-1",
                    "occupancy": 2,
                    "entries": 1,
                    "exits": 0,
                },
                {
                    "timestamp": "2026-03-01T13:15:00+00:00",
                    "camera_id": "CAM-2",
                    "camera_name": "South",
                    "zone_id": "ZONE-A",
                    "door_id": "DOOR-1",
                    "occupancy": 4,
                    "entries": 2,
                    "exits": 1,
                },
                {
                    "timestamp": "2026-03-02T18:30:00+00:00",
                    "camera_id": "CAM-1",
                    "camera_name": "North",
                    "zone_id": "ZONE-B",
                    "door_id": "DOOR-2",
                    "occupancy": 1,
                    "entries": 3,
                    "exits": 2,
                },
            ]
        )

    def test_filter_applies_date_time_camera_and_zone(self):
        filtered = reports.filter_occupancy_history(
            self.history,
            start_date=date(2026, 3, 1),
            end_date=date(2026, 3, 1),
            start_time=time(12),
            end_time=time(18),
            camera_ids=["CAM-2"],
            zone_ids=["ZONE-A"],
            door_ids=["DOOR-1"],
        )

        self.assertEqual(["CAM-2"], filtered["camera_id"].tolist())
        self.assertEqual(["ZONE-A"], filtered["zone_id"].tolist())
        self.assertEqual([2], filtered["entries"].tolist())
        by_door = reports.filter_occupancy_history(
            self.history,
            door_ids=["DOOR-2"],
        )
        self.assertEqual(["CAM-1"], by_door["camera_id"].tolist())
        self.assertEqual(["DOOR-2"], by_door["door_id"].tolist())

    def test_summary_and_door_statistics_use_measured_events(self):
        summary = reports.summarize_history(self.history)
        door_stats = reports.build_door_statistics(self.history)

        self.assertEqual(4, summary["peak_occupancy"])
        self.assertEqual(6, summary["total_entries"])
        self.assertEqual(3, summary["total_exits"])
        door_one = door_stats.loc[door_stats["door_id"] == "DOOR-1"].iloc[0]
        self.assertEqual(3, door_one["total_entries"])
        self.assertEqual(1, door_one["total_exits"])

    def test_unknown_and_inconsistent_occupancy_do_not_enter_occupancy_statistics(self):
        history = pd.DataFrame(
            [
                {
                    "timestamp": "2026-03-01T10:00:00+00:00",
                    "camera_id": "CAM-1",
                    "zone_id": "ZONE-A",
                    "door_id": "DOOR-1",
                    "occupancy": None,
                    "occupancy_status": "unknown",
                    "entries": 1,
                    "exits": 0,
                },
                {
                    "timestamp": "2026-03-01T10:01:00+00:00",
                    "camera_id": "CAM-1",
                    "zone_id": "ZONE-A",
                    "door_id": "DOOR-1",
                    "occupancy": -1,
                    "occupancy_status": "inconsistent",
                    "entries": 0,
                    "exits": 1,
                },
            ]
        )

        summary = reports.summarize_history(history)
        figures = visualization.charts_from_history(history)

        self.assertIsNone(summary["peak_occupancy"])
        self.assertIsNone(summary["average_occupancy"])
        self.assertEqual(1, summary["total_entries"])
        self.assertEqual(1, summary["total_exits"])
        self.assertNotIn("occupancy", figures)
        self.assertIn("flow", figures)

    def test_zone_statistics_label_camera_readings_without_summing_them(self):
        summary = reports.build_zone_statistics(self.history)
        zone_a = summary.loc[summary["zone_id"] == "ZONE-A"].iloc[0]

        self.assertEqual(2, zone_a["camera_count"])
        self.assertEqual(3, zone_a["total_entries"])
        self.assertEqual(4, zone_a["peak_camera_occupancy"])

    def test_legacy_unverified_occupancy_is_not_reported_as_calibrated(self):
        legacy = pd.DataFrame(
            [
                {
                    "timestamp": "2026-03-01T10:00:00+00:00",
                    "camera_id": "CAM-1",
                    "zone_id": "ZONE-A",
                    "door_id": "DOOR-1",
                    "occupancy": 4,
                    "occupancy_status": "unverified",
                    "entries": 5,
                    "exits": 1,
                }
            ]
        )

        summary = reports.summarize_history(legacy)

        self.assertIsNone(summary["peak_occupancy"])
        self.assertIsNone(summary["average_occupancy"])
        self.assertEqual(5, summary["total_entries"])
        self.assertEqual(1, summary["total_exits"])


if __name__ == "__main__":
    unittest.main()
