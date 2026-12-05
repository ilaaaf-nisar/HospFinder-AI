
import math

from dataclasses import dataclass
from numbers import Real


EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class BoundingBox:

    min_latitude: float
    max_latitude: float
    min_longitude: float
    max_longitude: float

    def contains(
        self,
        latitude: float,
        longitude: float,
    ) -> bool:

        return (
            self.min_latitude
            <= latitude
            <= self.max_latitude
            and
            self.min_longitude
            <= longitude
            <= self.max_longitude
        )


# Approximate screening boundaries.
# These are not official administrative boundaries.

UAE_BOUNDING_BOX = BoundingBox(
    min_latitude=22.5,
    max_latitude=26.5,
    min_longitude=51.0,
    max_longitude=57.0,
)


ABU_DHABI_BOUNDING_BOX = BoundingBox(
    min_latitude=22.5,
    max_latitude=25.5,
    min_longitude=51.0,
    max_longitude=56.0,
)


def validate_coordinates(
    latitude: float,
    longitude: float,
) -> None:

    for name, value in (
        ("latitude", latitude),
        ("longitude", longitude),
    ):

        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
        ):

            raise ValueError(
                f"{name} must be numeric."
            )

        if not math.isfinite(value):

            raise ValueError(
                f"{name} must be finite."
            )

    if not -90 <= latitude <= 90:

        raise ValueError(
            "Latitude must be between -90 and 90."
        )

    if not -180 <= longitude <= 180:

        raise ValueError(
            "Longitude must be between -180 and 180."
        )


def is_within_uae_screening_bounds(
    latitude: float,
    longitude: float,
) -> bool:

    validate_coordinates(
        latitude,
        longitude,
    )

    return UAE_BOUNDING_BOX.contains(
        latitude,
        longitude,
    )


def is_within_abu_dhabi_screening_bounds(
    latitude: float,
    longitude: float,
) -> bool:

    validate_coordinates(
        latitude,
        longitude,
    )

    return ABU_DHABI_BOUNDING_BOX.contains(
        latitude,
        longitude,
    )


def detect_swapped_coordinates(
    latitude: float,
    longitude: float,
) -> bool:

    validate_coordinates(
        latitude,
        longitude,
    )

    original_valid = (
        UAE_BOUNDING_BOX.contains(
            latitude,
            longitude,
        )
    )

    swapped_valid = (
        UAE_BOUNDING_BOX.contains(
            longitude,
            latitude,
        )
    )

    return not original_valid and swapped_valid


def haversine_distance_km(
    latitude_1: float,
    longitude_1: float,
    latitude_2: float,
    longitude_2: float,
) -> float:

    validate_coordinates(
        latitude_1,
        longitude_1,
    )

    validate_coordinates(
        latitude_2,
        longitude_2,
    )

    lat1 = math.radians(latitude_1)
    lat2 = math.radians(latitude_2)

    delta_latitude = math.radians(
        latitude_2 - latitude_1
    )

    delta_longitude = math.radians(
        longitude_2 - longitude_1
    )

    a = (
        math.sin(delta_latitude / 2) ** 2
        +
        math.cos(lat1)
        * math.cos(lat2)
        * math.sin(delta_longitude / 2) ** 2
    )

    a = min(1.0, max(0.0, a))

    c = 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a),
    )

    return EARTH_RADIUS_KM * c


def inspect_coordinates(
    latitude: float | None,
    longitude: float | None,
) -> dict:

    if latitude is None and longitude is None:

        return {
            "status": "missing",
            "valid": False,
            "message": "Coordinates are unavailable.",
        }

    if latitude is None or longitude is None:

        return {
            "status": "incomplete",
            "valid": False,
            "message": "Both coordinates are required.",
        }

    try:

        validate_coordinates(
            latitude,
            longitude,
        )

    except ValueError as error:

        return {
            "status": "invalid",
            "valid": False,
            "message": str(error),
        }

    if detect_swapped_coordinates(
        latitude,
        longitude,
    ):

        return {
            "status": "possibly_swapped",
            "valid": False,
            "message": (
                "Latitude and longitude may be reversed."
            ),
        }

    if not is_within_uae_screening_bounds(
        latitude,
        longitude,
    ):

        return {
            "status": "outside_uae_bounds",
            "valid": False,
            "message": (
                "Coordinates are outside UAE screening bounds."
            ),
        }

    if not is_within_abu_dhabi_screening_bounds(
        latitude,
        longitude,
    ):

        return {
            "status": "outside_target_bounds",
            "valid": False,
            "message": (
                "Coordinates are outside target screening bounds."
            ),
        }

    return {
        "status": "valid",
        "valid": True,
        "message": (
            "Coordinates passed geographic screening."
        ),
    }
