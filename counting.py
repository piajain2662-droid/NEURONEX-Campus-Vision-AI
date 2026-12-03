"""Entry and exit counting for tracks crossing a configurable virtual line."""

from collections.abc import Iterable
from typing import Literal

from tracking import TrackedPerson


CrossingDirection = Literal["positive", "negative"]


class LineCounter:
    """Count track crossings of a line, using its oriented positive side.

    With a left-to-right horizontal line, the positive side is below the line.
    Therefore the default positive-direction entry counts downward crossings.
    """

    def __init__(
        self,
        line_start: tuple[float, float],
        line_end: tuple[float, float],
        entry_direction: CrossingDirection = "positive",
        deadband: float = 5.0,
        initial_occupancy: int | None = None,
    ) -> None:
        if line_start == line_end:
            raise ValueError("line_start and line_end must be different points.")
        if entry_direction not in ("positive", "negative"):
            raise ValueError("entry_direction must be 'positive' or 'negative'.")
        if deadband < 0:
            raise ValueError("deadband cannot be negative.")
        if initial_occupancy is not None and (
            isinstance(initial_occupancy, bool)
            or not isinstance(initial_occupancy, int)
            or initial_occupancy < 0
        ):
            raise ValueError("initial_occupancy must be a non-negative integer or None.")

        self.line_start = (float(line_start[0]), float(line_start[1]))
        self.line_end = (float(line_end[0]), float(line_end[1]))
        self.entry_direction = entry_direction
        self.deadband = float(deadband)
        self.initial_occupancy = initial_occupancy
        self.reset()

    @property
    def total_in(self) -> int:
        return self._total_in

    @property
    def total_out(self) -> int:
        return self._total_out

    @property
    def current_occupancy(self) -> int | None:
        if self.initial_occupancy is None:
            return None
        return self.initial_occupancy + self._total_in - self._total_out

    def update(self, tracks: Iterable[TrackedPerson]) -> dict[str, int | str | None]:
        """Update crossing history and return the current occupancy statistics."""
        seen_track_ids: set[int] = set()
        if not hasattr(self, "_missing_frames"):
            self._missing_frames: dict[int, int] = {}
        for track in tracks:
            seen_track_ids.add(int(track.track_id))
            self._missing_frames[int(track.track_id)] = 0
            center = (float(track.center[0]), float(track.center[1]))
            side = self._stable_side(center)
            if side == 0:
                continue

            previous_side = self._last_stable_side.get(track.track_id)
            if previous_side is None:
                self._last_stable_side[track.track_id] = side
                self._last_stable_position[track.track_id] = center
                continue
            if previous_side == side:
                self._last_stable_position[track.track_id] = center
                continue

            previous_position = self._last_stable_position[track.track_id]
            if self._segments_intersect(
                previous_position, center, self.line_start, self.line_end
            ):
                crossed_in_entry_direction = (
                    side == 1 if self.entry_direction == "positive" else side == -1
                )
                if crossed_in_entry_direction:
                    self._total_in += 1
                    self._pending_events.append(
                        {
                            "track_id": int(track.track_id),
                            "event_type": "ENTRY",
                        }
                    )
                else:
                    self._total_out += 1
                    self._pending_events.append(
                        {
                            "track_id": int(track.track_id),
                            "event_type": "EXIT",
                        }
                    )
            self._last_stable_side[track.track_id] = side
            self._last_stable_position[track.track_id] = center

        stale_track_ids = set(self._last_stable_side.keys()) - seen_track_ids
        for track_id in stale_track_ids:
            missing_frames = self._missing_frames.get(track_id, 0) + 1
            self._missing_frames[track_id] = missing_frames
            if missing_frames >= 30:
                self._last_stable_side.pop(track_id, None)
                self._last_stable_position.pop(track_id, None)
                self._missing_frames.pop(track_id, None)

        return self.statistics()

    def pop_events(self) -> list[dict[str, int | str]]:
        """Return and clear crossing events detected since the previous call."""
        events = list(self._pending_events)
        self._pending_events.clear()
        return events

    def statistics(self) -> dict[str, int | str | None]:
        occupancy = self.current_occupancy
        return {
            "total_in": self.total_in,
            "total_out": self.total_out,
            "current_occupancy": occupancy,
            "occupancy_status": (
                "unknown"
                if occupancy is None
                else "inconsistent"
                if occupancy < 0
                else "valid"
            ),
        }

    def reset(self) -> None:
        """Clear counts and per-track crossing history for a new video."""
        self._total_in = 0
        self._total_out = 0
        self._pending_events: list[dict[str, int | str]] = []
        self._last_stable_side: dict[int, int] = {}
        self._last_stable_position: dict[int, tuple[float, float]] = {}
        self._missing_frames: dict[int, int] = {}

    def _stable_side(self, point: tuple[float, float]) -> int:
        x1, y1 = self.line_start
        x2, y2 = self.line_end
        px, py = float(point[0]), float(point[1])
        line_length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        signed_distance = ((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1))
        signed_distance /= line_length

        if signed_distance > self.deadband:
            return 1
        if signed_distance < -self.deadband:
            return -1
        return 0

    @staticmethod
    def _segments_intersect(
        movement_start: tuple[float, float],
        movement_end: tuple[float, float],
        line_start: tuple[float, float],
        line_end: tuple[float, float],
    ) -> bool:
        ax, ay = movement_start
        bx, by = movement_end
        cx, cy = line_start
        dx, dy = line_end
        movement = (bx - ax, by - ay)
        line = (dx - cx, dy - cy)
        denominator = movement[0] * line[1] - movement[1] * line[0]
        if denominator == 0:
            return False

        offset = (cx - ax, cy - ay)
        movement_fraction = (
            offset[0] * line[1] - offset[1] * line[0]
        ) / denominator
        line_fraction = (
            offset[0] * movement[1] - offset[1] * movement[0]
        ) / denominator
        return (
            0.0 <= movement_fraction <= 1.0
            and 0.0 <= line_fraction <= 1.0
        )
