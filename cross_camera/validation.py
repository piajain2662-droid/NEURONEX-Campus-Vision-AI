

class OccupancyValidator:

    @staticmethod
    def calculate_expected(initial, entries, exits):
        return initial + entries - exits

    @staticmethod
    def validate(initial, entries, exits, actual):
        expected = (
            initial + entries - exits
        )

        if min(initial, entries, exits, actual) < 0:
            return {
                "valid": False,
                "message": "Invalid negative values"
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
