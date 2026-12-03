
class OccupancyValidator:

    @staticmethod
    def calculate_expected(initial, entries, exits):
        if initial is None:
            return None

        if min(initial, entries, exits) < 0:
            raise ValueError("Occupancy values cannot be negative")

        return initial + entries - exits

    @staticmethod
    def validate(initial, entries, exits, actual):

        if initial is None:
            return {
                "valid": None,
                "expected": None,
                "actual": actual,
                "message": "Initial occupancy is unknown"
            }

        values = (initial, entries, exits, actual)

        if any(not isinstance(value, int) or isinstance(value, bool)
               for value in values):
            return {
                "valid": False,
                "message": "Occupancy values must be integers"
            }

        if min(values) < 0:
            return {
                "valid": False,
                "message": "Invalid negative values"
            }

        expected = initial + entries - exits

        if expected < 0:
            return {
                "valid": False,
                "expected": expected,
                "actual": actual,
                "message": "Invalid occupancy: exits exceed available people"
            }

        if expected == actual:
            return {
                "valid": True,
                "expected": expected,
                "actual": actual,
                "message": "Occupancy is correct"
            }

        return {
            "valid": False,
            "expected": expected,
            "actual": actual,
            "message": "Occupancy mismatch detected"
        }
