
class CrossCameraDeduplicator:
    def __init__(self):
        # Stores camera-specific IDs and their global IDs
        self.identity_map = {}

    def register_match(self, camera_id, track_id, global_id):
        """
        Connect a camera-specific track ID
        to a common global person ID.
        """
        key = (camera_id, track_id)
        self.identity_map[key] = global_id

    def get_global_id(self, camera_id, track_id):
        """
        Return the global ID if a match exists.
        Otherwise create a camera-specific ID.
        """
        key = (camera_id, track_id)

        if key in self.identity_map:
            return self.identity_map[key]

        return f"{camera_id}_{track_id}"

    def is_duplicate(self, camera_id, track_id, global_id):
        """
        Check whether this observation is
        already associated with a global person.
        """
        key = (camera_id, track_id)

        if key in self.identity_map:
            return self.identity_map[key] == global_id

        self.identity_map[key] = global_id
        return False
