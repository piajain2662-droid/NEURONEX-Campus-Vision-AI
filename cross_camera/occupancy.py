
class OccupancyManager:
    def __init__(self):
        self.people_inside = {}
        self.entries = {}
        self.exits = {}

    def process_event(self, event, global_id):
        zone = event["zone"]
        event_type = event["event"]

        if zone not in self.people_inside:
            self.people_inside[zone] = set()
            self.entries[zone] = 0
            self.exits[zone] = 0

        people = self.people_inside[zone]

        if event_type == "ENTRY":

            if global_id not in people:
                people.add(global_id)
                self.entries[zone] += 1
                return True

        elif event_type == "EXIT":

            if global_id in people:
                people.remove(global_id)
                self.exits[zone] += 1
                return True

        return False

    def get_occupancy(self, zone):
        return len(self.people_inside.get(zone, set()))

    def get_all_occupancy(self):
        return {
            zone: len(people)
            for zone, people in self.people_inside.items()
        }

    def get_statistics(self, zone):
        return {
            "occupancy": self.get_occupancy(zone),
            "entries": self.entries.get(zone, 0),
            "exits": self.exits.get(zone, 0)
        }
