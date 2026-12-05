
from datetime import datetime

from pydantic import HttpUrl, field_validator

from app.schemas.common import (
    IngestionBaseModel,
    Name255,
    SourceType,
    VerificationStatus,
    validate_verification_timestamp,
)

from pydantic import model_validator


class DataSourceSchema(IngestionBaseModel):

    source_name: Name255
    source_url: HttpUrl
    source_type: SourceType

    last_verified_at: datetime | None = None
    notes: str | None = None

    @field_validator("last_verified_at")
    @classmethod
    def validate_timestamp(cls, value):

        return validate_verification_timestamp(value)


class VerificationSchema(IngestionBaseModel):

    verification_status: VerificationStatus = (
        VerificationStatus.UNVERIFIED
    )

    source: DataSourceSchema | None = None

    last_verified_at: datetime | None = None

    @field_validator("last_verified_at")
    @classmethod
    def validate_timestamp(cls, value):

        return validate_verification_timestamp(value)

    @model_validator(mode="after")
    def validate_verification_evidence(self):

        if self.verification_status == VerificationStatus.VERIFIED:

            if self.source is None:
                raise ValueError(
                    "Verified records require a data source."
                )

            if self.last_verified_at is None:
                raise ValueError(
                    "Verified records require a verification timestamp."
                )

        return self
