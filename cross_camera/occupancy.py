
class OccupancyManager:
    def __init__(self, initial_occupancy=None):
        self.people_inside = {}
        self.entries = {}
        self.exits = {}
        self.initial_occupancy = initial_occupancy or {}
        self.processed_events = set()

    def set_initial_occupancy(self, zone, count):
        if not isinstance(count, int) or count < 0:
            raise ValueError("Initial occupancy must be a non-negative integer")

        self.initial_occupancy[zone] = count
        self.people_inside.setdefault(zone, set())
        self.entries.setdefault(zone, 0)
        self.exits.setdefault(zone, 0)

    def process_event(self, event, global_id):
        zone = event["zone"]
        event_type = event["event"]

        if event_type not in ("ENTRY", "EXIT"):
            return False

        self.people_inside.setdefault(zone, set())
        self.entries.setdefault(zone, 0)
        self.exits.setdefault(zone, 0)

        people = self.people_inside[zone]
        event_key = (zone, event_type, global_id)

        if event_type == "ENTRY":
            if global_id in people:
                return False

            people.add(global_id)
            self.entries[zone] += 1
            return True

        if global_id not in people:
            return False

        people.remove(global_id)
        self.exits[zone] += 1
        return True

    def get_occupancy(self, zone):
        if zone not in self.initial_occupancy:
            return None

        return (
            self.initial_occupancy[zone]
            + self.entries.get(zone, 0)
            - self.exits.get(zone, 0)
        )

    def get_all_occupancy(self):
        zones = set(self.people_inside) | set(self.initial_occupancy)
        return {zone: self.get_occupancy(zone) for zone in zones}

    def get_statistics(self, zone):
        return {
            "occupancy": self.get_occupancy(zone),
            "entries": self.entries.get(zone, 0),
            "exits": self.exits.get(zone, 0),
            "baseline_known": zone in self.initial_occupancy
        }
