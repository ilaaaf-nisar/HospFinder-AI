"""Read-only bridge from an assigned claims worker job to protected source bytes."""
from dataclasses import dataclass
from hashlib import sha256
from uuid import UUID

from sqlalchemy import select, text

from app.database.claims import Principal, claims_transaction
from app.models.claims import Claim, ClaimDocument
from app.schemas.claims import ProcessingStatus
from app.schemas.document_extraction import ExtractionRequest
from app.services.claim_intelligence.extraction_process import ExtractionError
from app.services.claim_intelligence.storage import BlobKey
from app.services.claim_intelligence.validation import IntakeError, MAX_UPLOAD_BYTES


@dataclass(frozen=True)
class AssignedExtraction:
    """Immutable server-issued ticket; never populated from an HTTP request.

    A trusted dispatcher copies the verified digest from intake metadata.
    The Phase 8.2 worker lookup intentionally has no hash-column grant.
    """
    principal: Principal
    job: UUID
    claim: UUID
    request: ExtractionRequest


def authorize_worker(engine, ticket):
    try:
        with claims_transaction(engine,ticket.principal,job=ticket.job) as session:
            if session.execute(text("SELECT purpose FROM claims_private.binding()")).scalar_one() != "worker":
                raise ExtractionError("unauthorized")
            row = session.execute(select(ClaimDocument.mime_type, ClaimDocument.file_size_bytes,
                                         ClaimDocument.processing_status)
                                  .join(Claim,Claim.claim_id == ClaimDocument.claim_id)
                                  .where(Claim.public_id == ticket.claim,
                                         ClaimDocument.public_id == ticket.request.document_id)).one_or_none()
            if row is None:
                raise ExtractionError("unauthorized")
            return tuple(row)
    except PermissionError:
        raise ExtractionError("unauthorized") from None


def extract_assigned(ticket, engine, storage, runner, *, authorize=authorize_worker):
    if not isinstance(ticket,AssignedExtraction) or not isinstance(ticket.principal,Principal) or (
        not isinstance(ticket.job,UUID) or ticket.job not in ticket.principal.jobs
        or not isinstance(ticket.claim,UUID) or not isinstance(ticket.request,ExtractionRequest)
    ):
        raise ExtractionError("unauthorized")
    mime,size,status = authorize(engine,ticket)
    if status != ProcessingStatus.AWAITING_EXTRACTION.value:
        raise ExtractionError("invalid_state")
    if not isinstance(size,int) or not 0 < size <= MAX_UPLOAD_BYTES:
        raise ExtractionError("resource_limit")
    if mime != ticket.request.mime:
        raise ExtractionError("integrity_mismatch")
    try:
        contents = storage.read(BlobKey(ticket.principal.tenant,ticket.claim,ticket.request.document_id))
    except FileNotFoundError:
        raise ExtractionError("source_missing") from None
    except (OSError,IntakeError):
        raise ExtractionError("temporary_storage_failed") from None
    if len(contents) != size or sha256(contents).hexdigest() != ticket.request.source_sha256:
        raise ExtractionError("integrity_mismatch")
    return runner.extract(ticket.request,contents)
