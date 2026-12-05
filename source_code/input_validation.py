
def validate_emergency_record(distance, traffic, severity, weather, road_condition):

    if not 1 <= distance <= 49:
        raise ValueError("Distance must be between 1 and 49.")

    if not 1 <= traffic <= 9:
        raise ValueError("Traffic must be between 1 and 9.")

    if not 1 <= severity <= 5:
        raise ValueError("Severity must be between 1 and 5.")

    if weather not in [0, 1, 2]:
        raise ValueError("Weather code must be 0, 1, or 2.")

    if road_condition not in [0, 1, 2]:
        raise ValueError("Road condition code must be 0, 1, or 2.")

    return True
