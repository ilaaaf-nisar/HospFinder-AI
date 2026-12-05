
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    StringConstraints,
    field_validator,
    model_validator,
)


# Reusable string types

NonEmptyString = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
    ),
]

Name100 = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=100,
    ),
]

Name150 = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=150,
    ),
]

Name255 = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=255,
    ),
]


class VerificationStatus(str, Enum):
    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    PENDING = "pending"
    OUTDATED = "outdated"


class SourceType(str, Enum):
    GOVERNMENT = "government"
    HOSPITAL = "hospital"
    INSURANCE_PROVIDER = "insurance_provider"
    OFFICIAL_DIRECTORY = "official_directory"
    MANUAL_VERIFICATION = "manual_verification"
    OTHER = "other"


class CoverageStatus(str, Enum):
    ACCEPTED = "accepted"
    NOT_ACCEPTED = "not_accepted"
    CONDITIONAL = "conditional"
    UNKNOWN = "unknown"


class IngestionBaseModel(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        validate_assignment=True,
        allow_inf_nan=False,
    )


def validate_verification_timestamp(
    value: datetime | None,
) -> datetime | None:

    if value is None:
        return None

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(
            "Verification timestamp must include timezone information."
        )

    value = value.astimezone(timezone.utc)

    if value > datetime.now(timezone.utc):
        raise ValueError(
            "Verification timestamp cannot be in the future."
        )

    return value


class GeographicCoordinates(IngestionBaseModel):

    latitude: float | None = None
    longitude: float | None = None

    @field_validator("latitude")
    @classmethod
    def validate_latitude(cls, value):

        if value is not None and not -90 <= value <= 90:
            raise ValueError(
                "Latitude must be between -90 and 90."
            )

        return value

    @field_validator("longitude")
    @classmethod
    def validate_longitude(cls, value):

        if value is not None and not -180 <= value <= 180:
            raise ValueError(
                "Longitude must be between -180 and 180."
            )

        return value

    @model_validator(mode="after")
    def validate_coordinate_pair(self):

        if (self.latitude is None) != (self.longitude is None):
            raise ValueError(
                "Latitude and longitude must both be provided "
                "or both be omitted."
            )

        return self
