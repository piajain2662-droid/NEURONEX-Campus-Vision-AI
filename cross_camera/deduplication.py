
class CrossCameraDeduplicator:

    def __init__(self):
        self.identity_map = {}
        self.global_counter = 1

    def generate_global_id(self):
        global_id = f"PERSON_{self.global_counter:03d}"
        self.global_counter += 1
        return global_id

    def register_match(self, camera_id, track_id, global_id):
        if not camera_id or track_id is None or not global_id:
            raise ValueError("Camera ID, Track ID and Global ID are required")

        key = (camera_id, track_id)

        if key in self.identity_map:
            if self.identity_map[key] != global_id:
                raise ValueError(
                    "This camera track is already assigned to another person"
                )
            return False

        self.identity_map[key] = global_id
        return True

    def get_global_id(self, camera_id, track_id):
        key = (camera_id, track_id)

        if key not in self.identity_map:
            self.identity_map[key] = self.generate_global_id()

        return self.identity_map[key]

    def is_duplicate(self, camera_id, track_id, global_id):
        key = (camera_id, track_id)

        if key in self.identity_map:
            return self.identity_map[key] == global_id

        self.identity_map[key] = global_id
        return False

    def remove_track(self, camera_id, track_id):
        key = (camera_id, track_id)

        if key in self.identity_map:
            del self.identity_map[key]
            return True

        return False

    def get_all_matches(self):
        return dict(self.identity_map)
