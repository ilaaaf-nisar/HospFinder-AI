
from datetime import date, datetime

from pydantic import (
    Field,
    HttpUrl,
    field_validator,
    model_validator,
)

from app.schemas.common import (
    CoverageStatus,
    IngestionBaseModel,
    Name255,
    NonEmptyString,
    VerificationStatus,
    validate_verification_timestamp,
)

from app.schemas.data_source import (
    DataSourceSchema,
    VerificationSchema,
)


class InsuranceProviderSchema(IngestionBaseModel):

    provider_name: Name255

    provider_name_ar: Name255 | None = None

    aliases: list[NonEmptyString] = Field(
        default_factory=list
    )

    description: str | None = None

    website: HttpUrl | None = None

    customer_service_number: str | None = Field(
        default=None,
        max_length=50,
    )

    source: DataSourceSchema | None = None

    last_verified_at: datetime | None = None

    is_active: bool = True

    @field_validator("last_verified_at")
    @classmethod
    def validate_timestamp(cls, value):

        return validate_verification_timestamp(value)


class InsurancePlanSchema(IngestionBaseModel):

    provider_name: Name255

    plan_name: Name255

    network_name: Name255 | None = None

    description: str | None = None

    aliases: list[NonEmptyString] = Field(
        default_factory=list
    )

    source: DataSourceSchema | None = None

    last_verified_at: datetime | None = None

    is_active: bool = True

    @field_validator("last_verified_at")
    @classmethod
    def validate_timestamp(cls, value):

        return validate_verification_timestamp(value)


class HospitalInsuranceSchema(VerificationSchema):

    hospital_name: Name255

    provider_name: Name255

    plan_name: Name255

    network_name: Name255 | None = None

    coverage_status: CoverageStatus = (
        CoverageStatus.UNKNOWN
    )

    direct_billing_available: bool | None = None

    preauthorization_required: bool | None = None

    inpatient_covered: bool | None = None

    outpatient_covered: bool | None = None

    emergency_covered: bool | None = None

    coverage_notes: str | None = None

    exclusions: str | None = None

    effective_from: date | None = None

    effective_until: date | None = None

    @model_validator(mode="after")
    def validate_coverage_dates(self):

        if (
            self.effective_from is not None
            and self.effective_until is not None
            and self.effective_until < self.effective_from
        ):

            raise ValueError(
                "Coverage expiry cannot precede "
                "the effective date."
            )

        return self

    @model_validator(mode="after")
    def validate_coverage_verification(self):

        if (
            self.verification_status
            == VerificationStatus.VERIFIED
            and self.coverage_status
            == CoverageStatus.UNKNOWN
        ):

            raise ValueError(
                "Unknown coverage cannot be marked "
                "as verified coverage."
            )

        return self

    def is_effective_on(
        self,
        check_date: date,
    ) -> bool | None:

        if (
            self.effective_from is not None
            and check_date < self.effective_from
        ):
            return False

        if (
            self.effective_until is not None
            and check_date > self.effective_until
        ):
            return False

        if (
            self.effective_from is None
            or self.effective_until is None
        ):
            return None

        return True
