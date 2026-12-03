
class CrossCameraDeduplicator:
    def __init__(self):
        self.identity_map = {}

    def register_match(self, camera_id, track_id, global_id):
        """Register an explicit, externally verified camera-track association."""
        key = (camera_id, track_id)
        existing_global_id = self.identity_map.get(key)
        if existing_global_id is not None and existing_global_id != global_id:
            raise ValueError("A camera track cannot be reassigned to another global ID.")
        self.identity_map[key] = global_id

    def get_global_id(self, camera_id, track_id):
        """Return a global ID only when an explicit association is registered."""
        return self.identity_map.get((camera_id, track_id))

    def is_duplicate(self, camera_id, track_id, global_id):
        """Check or register an explicit global identity for this camera track."""
        key = (camera_id, track_id)

        if key in self.identity_map:
            return self.identity_map[key] == global_id

        self.identity_map[key] = global_id
        return False
