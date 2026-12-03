import unittest

from counting import LineCounter
from tracking import TrackedPerson


class LineCounterTests(unittest.TestCase):
    def setUp(self):
        self.above = TrackedPerson(1, (45, 10, 55, 30), 0.9, (50, 20))
        self.below = TrackedPerson(1, (45, 70, 55, 90), 0.9, (50, 80))

    def test_unknown_baseline_keeps_occupancy_unknown_but_counts_flow(self):
        counter = LineCounter((0, 50), (100, 50))

        counter.update([self.above])
        stats = counter.update([self.below])

        self.assertIsNone(stats["current_occupancy"])
        self.assertEqual("unknown", stats["occupancy_status"])
        self.assertEqual(1, stats["total_in"])

    def test_negative_occupancy_is_reported_instead_of_clamped(self):
        counter = LineCounter(
            (0, 50),
            (100, 50),
            entry_direction="positive",
            initial_occupancy=0,
        )

        counter.update([self.below])
        stats = counter.update([self.above])

        self.assertEqual(-1, stats["current_occupancy"])
        self.assertEqual("inconsistent", stats["occupancy_status"])
        self.assertEqual(1, stats["total_out"])

    def test_crossing_event_queue_contains_actual_track_id(self):
        counter = LineCounter((0, 50), (100, 50))

        counter.update([self.above])
        counter.update([self.below])
        events = counter.pop_events()

        self.assertEqual(
            [{"track_id": 1, "event_type": "ENTRY"}],
            events,
        )
        self.assertEqual([], counter.pop_events())

    def test_person_moving_parallel_to_line_generates_no_event(self):
        counter = LineCounter((0, 50), (100, 50))
        track1 = TrackedPerson(3, (45, 60, 55, 80), 0.9, (50, 70))
        track2 = TrackedPerson(3, (45, 70, 55, 90), 0.9, (50, 80))
        counter.update([track1])
        counter.update([track2])
        self.assertEqual(0, counter.total_in)
        self.assertEqual(0, counter.total_out)

    def test_crossing_outside_finite_segment_generates_no_event(self):
        counter = LineCounter((20, 50), (80, 50), entry_direction="positive")
        outside_track = TrackedPerson(4, (95, 10, 105, 30), 0.9, (100, 20))
        outside_track_below = TrackedPerson(4, (95, 70, 105, 90), 0.9, (100, 80))
        counter.update([outside_track])
        counter.update([outside_track_below])
        self.assertEqual(0, counter.total_in)
        self.assertEqual(0, counter.total_out)

    def test_track_can_genuinely_cross_back(self):
        counter = LineCounter((0, 50), (100, 50), entry_direction="positive")
        above = TrackedPerson(5, (45, 10, 55, 30), 0.9, (50, 20))
        below = TrackedPerson(5, (45, 70, 55, 90), 0.9, (50, 80))
        counter.update([above])
        counter.update([below])
        counter.update([above])
        self.assertEqual(1, counter.total_in)
        self.assertEqual(1, counter.total_out)

    def test_multiple_people_cross_in_one_frame(self):
        counter = LineCounter((0, 50), (100, 50), entry_direction="positive")
        first_above = TrackedPerson(10, (20, 10, 30, 30), 0.9, (25, 20))
        second_above = TrackedPerson(11, (70, 10, 80, 30), 0.9, (75, 20))
        first_below = TrackedPerson(10, (20, 70, 30, 90), 0.9, (25, 80))
        second_below = TrackedPerson(11, (70, 70, 80, 90), 0.9, (75, 80))
        counter.update([first_above, second_above])
        counter.update([first_below, second_below])
        self.assertEqual(2, counter.total_in)


if __name__ == "__main__":
    unittest.main()
