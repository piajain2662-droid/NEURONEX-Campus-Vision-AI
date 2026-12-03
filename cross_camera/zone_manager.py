
class ZoneManager:
    def __init__(self, zones):
        """
        zones format:
        {
            "CAM_01": {
                "zone_id": "Library",
                "polygon": [(0, 0), (500, 0),
                            (500, 500), (0, 500)]
            }
        }
        """
        self.zones = zones
        self.previous_state = {}

    def is_inside(self, point, polygon):
        x, y = point
        inside = False

        j = len(polygon) - 1

        for i in range(len(polygon)):
            xi, yi = polygon[i]
            xj, yj = polygon[j]

            if ((yi > y) != (yj > y)):
                intersect_x = (
                    (xj - xi) * (y - yi) /
                    (yj - yi) + xi
                )

                if x < intersect_x:
                    inside = not inside

            j = i

        return inside

    def update_position(self, camera_id, track_id, center):
        if camera_id not in self.zones:
            return None

        zone = self.zones[camera_id]
        zone_id = zone["zone_id"]

        inside = self.is_inside(
            center, zone["polygon"]
        )

        key = (camera_id, track_id)
        previous = self.previous_state.get(key)

        self.previous_state[key] = inside

        if previous is False and inside:
            return {
                "event": "ENTRY",
                "zone": zone_id,
                "track_id": track_id
            }

        elif previous is True and not inside:
            return {
                "event": "EXIT",
                "zone": zone_id,
                "track_id": track_id
            }

        return None
