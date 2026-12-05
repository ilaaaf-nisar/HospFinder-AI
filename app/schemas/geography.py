
from datetime import datetime
from typing import Literal

from pydantic import (
    HttpUrl,
    field_validator,
    model_validator,
)

from app.schemas.common import (
    IngestionBaseModel,
    Name100,
    Name150,
    Name255,
    VerificationStatus,
    validate_verification_timestamp,
)

from app.utils.geospatial import inspect_coordinates


class HospitalGeographySchema(IngestionBaseModel):

    hospital_name: Name255

    country: Name100 = "UAE"
    emirate: Name100 = "Abu Dhabi"

    city: Name150 | None = None
    area: Name150 | None = None
    address: str | None = None

    hospital_latitude: float | None = None
    hospital_longitude: float | None = None

    area_latitude: float | None = None
    area_longitude: float | None = None

    hospital_coordinate_type: Literal[
        "facility_point",
        "entrance",
        "unknown",
    ] = "unknown"

    area_coordinate_type: Literal[
        "area_centroid",
        "unknown",
    ] = "unknown"

    address_source_url: HttpUrl | None = None
    coordinate_source_url: HttpUrl | None = None
    area_source_url: HttpUrl | None = None

    evidence_file: str | None = None

    last_verified_at: datetime | None = None

    verification_status: VerificationStatus = (
        VerificationStatus.PENDING
    )

    notes: str | None = None

    @field_validator(
        "hospital_latitude",
        "hospital_longitude",
        "area_latitude",
        "area_longitude",
        mode="before",
    )
    @classmethod
    def validate_numeric_type(cls, value):

        if value is not None:

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):

                raise ValueError(
                    "Coordinates must be numeric."
                )

        return value

    @field_validator("last_verified_at")
    @classmethod
    def validate_timestamp(cls, value):

        return validate_verification_timestamp(
            value
        )

    @model_validator(mode="after")
    def validate_geographic_information(self):

        hospital_result = inspect_coordinates(
            self.hospital_latitude,
            self.hospital_longitude,
        )

        area_result = inspect_coordinates(
            self.area_latitude,
            self.area_longitude,
        )

        if hospital_result["status"] != "missing":

            if not hospital_result["valid"]:

                raise ValueError(
                    hospital_result["message"]
                )

            if self.hospital_coordinate_type == "unknown":

                raise ValueError(
                    "Hospital coordinate type is required."
                )

            if self.coordinate_source_url is None:

                raise ValueError(
                    "Hospital coordinate source is required."
                )

        elif self.hospital_coordinate_type != "unknown":

            raise ValueError(
                "Hospital coordinates are missing."
            )

        if area_result["status"] != "missing":

            if not area_result["valid"]:

                raise ValueError(
                    area_result["message"]
                )

            if self.area_coordinate_type != "area_centroid":

                raise ValueError(
                    "Area coordinates must be area centroids."
                )

            if self.area_source_url is None:

                raise ValueError(
                    "Area coordinate source is required."
                )

            if not self.area:

                raise ValueError(
                    "Area name is required."
                )

        elif self.area_coordinate_type != "unknown":

            raise ValueError(
                "Area coordinates are missing."
            )

        if self.verification_status == (
            VerificationStatus.VERIFIED
        ):

            required_fields = {
                "city": self.city,
                "area": self.area,
                "address": self.address,
                "hospital_latitude": self.hospital_latitude,
                "hospital_longitude": self.hospital_longitude,
                "address_source_url": self.address_source_url,
                "coordinate_source_url": self.coordinate_source_url,
                "area_source_url": self.area_source_url,
                "last_verified_at": self.last_verified_at,
                "evidence_file": self.evidence_file,
            }

            missing = [
                name
                for name, value in required_fields.items()
                if value is None or value == ""
            ]

            if missing:

                raise ValueError(
                    "Verified geographic record is missing: "
                    + ", ".join(missing)
                )

            if self.area.casefold() == "unknown":

                raise ValueError(
                    "Verified area cannot be unknown."
                )

        return self
