
from datetime import datetime, timezone


class ZoneManager:

    def __init__(self, zones):
        self.zones = zones
        self.previous_state = {}

    def is_inside(self, point, polygon):
        if len(polygon) < 3:
            raise ValueError("A polygon must have at least 3 points")

        x, y = point
        inside = False
        j = len(polygon) - 1

        for i in range(len(polygon)):
            xi, yi = polygon[i]
            xj, yj = polygon[j]

            if (yi > y) != (yj > y):
                intersect_x = (
                    (xj - xi) * (y - yi) /
                    (yj - yi) + xi
                )

                if x < intersect_x:
                    inside = not inside

            j = i

        return inside

    def update_position(
        self, camera_id, track_id, center,
        global_id=None, confidence=None, timestamp=None
    ):
        if camera_id not in self.zones:
            return None

        zone = self.zones[camera_id]
        zone_id = zone["zone_id"]

        inside = self.is_inside(center, zone["polygon"])

        key = (camera_id, track_id)
        previous = self.previous_state.get(key, False)

        self.previous_state[key] = inside

        if previous == inside:
            return None

        event_type = "ENTRY" if inside else "EXIT"

        return {
            "event": event_type,
            "zone": zone_id,
            "track_id": track_id,
            "global_id": global_id,
            "camera_id": camera_id,
            "timestamp": timestamp or datetime.now(
                timezone.utc
            ).isoformat(),
            "confidence": confidence
        }

    def remove_track(self, camera_id, track_id):
        key = (camera_id, track_id)
        return self.previous_state.pop(key, None) is not None

    def get_track_state(self, camera_id, track_id):
        return self.previous_state.get((camera_id, track_id))
