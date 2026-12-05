
from typing import Literal

from pydantic import field_validator

from app.schemas.common import (
    GeographicCoordinates,
    Name100,
    Name150,
)

from app.schemas.data_source import DataSourceSchema


class LocationSchema(GeographicCoordinates):

    country: Name100 = "UAE"
    emirate: Name100 = "Abu Dhabi"

    city: Name150
    area: Name150

    coordinate_type: Literal[
        "area_centroid",
        "unknown",
    ] = "unknown"

    source: DataSourceSchema | None = None

    @field_validator("country")
    @classmethod
    def normalize_country(cls, value):

        aliases = {
            "uae": "UAE",
            "u.a.e.": "UAE",
            "united arab emirates": "UAE",
        }

        return aliases.get(value.casefold(), value)

    @field_validator("emirate")
    @classmethod
    def normalize_emirate(cls, value):

        aliases = {
            "abu dhabi": "Abu Dhabi",
            "abudhabi": "Abu Dhabi",
            "abu-dhabi": "Abu Dhabi",
        }

        return aliases.get(value.casefold(), value)
