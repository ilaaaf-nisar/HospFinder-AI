
from pydantic import Field, field_validator

from app.schemas.common import (
    IngestionBaseModel,
    Name150,
    Name255,
    NonEmptyString,
)

from app.schemas.data_source import VerificationSchema


class SpecialitySchema(IngestionBaseModel):

    speciality_name: Name150

    speciality_name_ar: Name150 | None = None

    description: str | None = None

    aliases: list[NonEmptyString] = Field(
        default_factory=list
    )

    is_active: bool = True

    @field_validator("aliases")
    @classmethod
    def normalize_aliases(cls, values):

        normalized = [
            " ".join(value.casefold().split())
            for value in values
        ]

        return list(dict.fromkeys(normalized))


class HospitalSpecialitySchema(VerificationSchema):

    speciality_name: Name150

    department_name: Name255 | None = None

    description: str | None = None

    is_available: bool | None = None
