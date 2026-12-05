
from typing import Annotated

from pydantic import (
    EmailStr,
    Field,
    HttpUrl,
    StringConstraints,
)

from app.schemas.common import (
    GeographicCoordinates,
    Name255,
)

from app.schemas.data_source import VerificationSchema
from app.schemas.location import LocationSchema
from app.schemas.speciality import HospitalSpecialitySchema


HospitalType = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=50,
    ),
]

PhoneNumber = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=50,
    ),
]


class HospitalSchema(
    GeographicCoordinates,
    VerificationSchema,
):

    hospital_name: Name255

    hospital_name_ar: Name255 | None = None

    hospital_type: HospitalType = "general"

    description: str | None = None

    location: LocationSchema

    address: str | None = None

    phone_number: PhoneNumber | None = None

    email: EmailStr | None = None

    website: HttpUrl | None = None

    emergency_available: bool | None = None

    is_active: bool = True

    specialities: list[HospitalSpecialitySchema] = Field(
        default_factory=list
    )
