
class OccupancyManager:
    def __init__(self):
        self.people_inside = {}
        self.entries = {}
        self.exits = {}
        self.initial_occupancy = {}
        self.exited_people = {}

    def calibrate_zone(self, zone, initial_occupancy):
        """Set a measured starting count before processing zone events."""
        if (
            isinstance(initial_occupancy, bool)
            or not isinstance(initial_occupancy, int)
            or initial_occupancy < 0
        ):
            raise ValueError("Initial occupancy must be a non-negative integer.")
        if self.entries.get(zone, 0) or self.exits.get(zone, 0):
            raise ValueError("A zone can only be calibrated before its first event.")
        self.initial_occupancy[zone] = initial_occupancy

    def process_event(self, event, global_id):
        if not global_id:
            return False
        zone = event["zone"]
        event_type = event["event"]

        if zone not in self.people_inside:
            self.people_inside[zone] = set()
            self.entries[zone] = 0
            self.exits[zone] = 0
            self.exited_people[zone] = set()
        self.initial_occupancy.setdefault(zone, None)

        people = self.people_inside[zone]

        if event_type == "ENTRY":

            if global_id not in people:
                people.add(global_id)
                self.exited_people[zone].discard(global_id)
                self.entries[zone] += 1
                return True

        elif event_type == "EXIT":

            occupancy = self.get_occupancy(zone)
            can_exit_calibrated_occupant = (
                self.initial_occupancy[zone] is not None
                and occupancy is not None
                and occupancy > 0
                and global_id not in self.exited_people[zone]
            )
            if global_id in people or can_exit_calibrated_occupant:
                people.discard(global_id)
                self.exited_people[zone].add(global_id)
                self.exits[zone] += 1
                return True

        return False

    def get_occupancy(self, zone):
        if zone not in self.initial_occupancy or self.initial_occupancy[zone] is None:
            return None
        return (
            self.initial_occupancy[zone]
            + self.entries.get(zone, 0)
            - self.exits.get(zone, 0)
        )

    def get_all_occupancy(self):
        return {
            zone: self.get_occupancy(zone)
            for zone in self.initial_occupancy
        }

    def get_statistics(self, zone):
        occupancy = self.get_occupancy(zone)
        return {
            "occupancy": occupancy,
            "entries": self.entries.get(zone, 0),
            "exits": self.exits.get(zone, 0),
            "occupancy_status": (
                "unknown"
                if occupancy is None
                else "inconsistent"
                if occupancy < 0
                else "valid"
            ),
        }
