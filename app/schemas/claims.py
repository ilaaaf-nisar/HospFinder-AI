"""Bounded, non-medical intake contracts."""
import re
from enum import Enum
from decimal import Decimal
from typing import Annotated
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, field_validator


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class ClaimType(str, Enum):
    UNKNOWN = "unknown"
    INPATIENT = "inpatient"
    OUTPATIENT = "outpatient"
    MATERNITY = "maternity"
    DENTAL = "dental"
    OTHER = "other"


class ProcessingStatus(str, Enum):
    UPLOADED = "uploaded"
    AWAITING_EXTRACTION = "awaiting_extraction"
    FAILED = "failed"


class ClaimOwnership(Strict):
    tenant: UUID
    actor: UUID


class ClaimCreate(Strict):
    reference: Annotated[str, StringConstraints(pattern=r"^BENIGN-[A-Z0-9-]{1,60}$")] | None = None
    claim_type: ClaimType = ClaimType.UNKNOWN


class ClaimReference(Strict):
    id: UUID
    reference: str | None = None
    claim_type: ClaimType
    created_at: AwareDatetime


class FinancialObservation(Strict):
    # Reserved for later stages. Creation and upload do not accept financial data.
    amount: Decimal | None = Field(default=None, ge=0, max_digits=15, decimal_places=2)


class UploadMetadata(Strict):
    filename: Annotated[str, StringConstraints(min_length=1, max_length=120)]
    mime: Annotated[str, StringConstraints(pattern=r"^(application/pdf|image/png|image/jpeg)$")]

    @field_validator("filename")
    @classmethod
    def safe_filename(cls, name):
        stem = name.partition(".")[0].upper()
        reserved = {"CON", "PRN", "AUX", "NUL", *(f"{p}{n}" for p in ("COM", "LPT") for n in range(10))}
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]*\.(?:[Pp][Dd][Ff]|[Pp][Nn][Gg]|[Jj][Pp][Ee]?[Gg])", name) or (
            stem.rstrip() in reserved or ".." in name
        ):
            raise ValueError("Unsupported filename.")
        return name


class DocumentMetadata(Strict):
    id: UUID
    status: ProcessingStatus
    mime: str
    size: int
    pages: int | None
    uploaded_at: AwareDatetime


class IngestionResult(Strict):
    document: DocumentMetadata
    duplicate: bool


class SafeError(Strict):
    code: str
