"""Strict, versioned schemas for deterministic English medical document classification."""
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, model_validator

from app.schemas.document_extraction import Digest, ExtractionResult, Nonnegative

CLASSIFICATION_SCHEMA_VERSION = "claims-classification-v1"
CLASSIFIER_VERSION = "deterministic-rules-v1.0.0"
RULE_CONFIG_VERSION = "en-medical-rules-v1.0.1"

DocumentCategory = Literal[
    "medical_invoice",
    "claim_form",
    "discharge_summary",
    "prescription",
    "laboratory_report",
    "diagnostic_report",
    "consultation_report",
    "insurance_authorization",
    "explanation_of_benefits",
    "claim_settlement",
    "unknown",
]

KNOWN_DOCUMENT_CATEGORIES: tuple[str, ...] = (
    "medical_invoice",
    "claim_form",
    "discharge_summary",
    "prescription",
    "laboratory_report",
    "diagnostic_report",
    "consultation_report",
    "insurance_authorization",
    "explanation_of_benefits",
    "claim_settlement",
)

LegacyDbDocumentType = Literal[
    "invoice",
    "claim_form",
    "discharge_summary",
    "prescription",
    "other",
    "unknown",
]

# Explicit reconciliation with claims_data.claim_documents.document_type check constraint.
# Does not alter database enum meanings or require a Phase 8.4 migration.
LEGACY_DB_DOCUMENT_TYPE_MAP: dict[str, LegacyDbDocumentType] = {
    "medical_invoice": "invoice",
    "claim_form": "claim_form",
    "discharge_summary": "discharge_summary",
    "prescription": "prescription",
    "laboratory_report": "other",
    "diagnostic_report": "other",
    "consultation_report": "other",
    "insurance_authorization": "other",
    "explanation_of_benefits": "other",
    "claim_settlement": "other",
    "unknown": "unknown",
}

ClassificationMethod = Literal[
    "deterministic_rules",
    "continuation_grouping",
    "abstained",
    "ineligible",
]

ReviewStatus = Literal[
    "accepted",
    "review_required",
    "unknown",
    "unsupported",
    "ineligible",
]

EvidenceSignalType = Literal[
    "heading",
    "keyword",
    "phrase",
    "section_heading",
    "identifier",
    "table_header",
    "field_combo",
    "layout_position",
    "supporting_combo",
    "conflict",
    "exclusion",
    "continuation",
]

ClassificationWarning = Literal[
    "insufficient_evidence",
    "ambiguous_category_margin",
    "conflicting_signals",
    "blank_page",
    "sparse_content",
    "corrupted_text",
    "unusable_ocr",
    "extraction_incomplete",
    "extraction_failed",
    "extraction_review_required",
    "unsupported_language",
    "mixed_language_suspected",
    "uncertain_boundary",
    "mixed_document_categories",
    "repeated_header_capped",
    "prompt_injection_pattern_ignored",
    "partial_eligibility",
    "text_truncated_for_classification",
]

ClassificationFailure = Literal[
    "ineligible_extraction",
    "integrity_mismatch",
    "unsupported_schema",
    "unsupported_language",
    "resource_limit",
    "malformed_input",
    "unauthorized",
    "invalid_state",
    "source_missing",
    "temporary_storage_failed",
]

ShortText = Annotated[str, StringConstraints(min_length=1, max_length=160)]


class ClassificationContract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class ClassificationRequest(ClassificationContract):
    document_id: UUID
    source_sha256: Digest
    extraction_schema_version: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    extraction_compatibility_key: Digest
    extraction: ExtractionResult

    @model_validator(mode="after")
    def verify_extraction_binding(self):
        ext = self.extraction
        if ext.document_id != self.document_id:
            raise ValueError("Extraction document_id does not match classification request.")
        if ext.source_sha256 != self.source_sha256:
            raise ValueError("Extraction source_sha256 does not match classification request.")
        if ext.schema_version != self.extraction_schema_version:
            raise ValueError("Extraction schema_version does not match classification request.")
        if ext.compatibility_key != self.extraction_compatibility_key:
            raise ValueError("Extraction compatibility_key does not match classification request.")
        return self


class EvidenceSignal(ClassificationContract):
    rule_id: Annotated[str, StringConstraints(min_length=1, max_length=80)]
    category: DocumentCategory
    signal_type: EvidenceSignalType
    page_number: Annotated[int, Field(gt=0)]
    block_locator: Annotated[str, StringConstraints(min_length=1, max_length=80)] | None = None
    line_locator: Annotated[str, StringConstraints(min_length=1, max_length=80)] | None = None
    table_locator: Annotated[str, StringConstraints(min_length=1, max_length=80)] | None = None
    matched_text: ShortText
    weight: FiniteFloat
    occurrences_observed: Annotated[int, Field(ge=1)] = 1
    occurrences_scored: Annotated[int, Field(ge=1)] = 1
    is_exclusion: bool = False

    @model_validator(mode="after")
    def verify_locator_page_prefix(self):
        prefix = f"p{self.page_number}/"
        for loc in (self.block_locator, self.line_locator, self.table_locator):
            if loc is not None and not loc.startswith(prefix):
                raise ValueError("Evidence locator must match its page number.")
        if self.occurrences_scored > self.occurrences_observed:
            raise ValueError("Scored occurrences cannot exceed observed occurrences.")
        return self


class CategoryScore(ClassificationContract):
    category: DocumentCategory
    raw_score: FiniteFloat
    positive_score: Nonnegative
    penalty_score: Nonnegative
    evidence_count: Annotated[int, Field(ge=0)]
    distinct_signal_types: Annotated[int, Field(ge=0)]
    # Heuristic rule scores are NOT calibrated probabilities.
    score_is_calibrated_probability: Literal[False] = False


class PageClassificationResult(ClassificationContract):
    page_number: Annotated[int, Field(gt=0)]
    extraction_status: Literal["completed", "blank", "failed", "review_required"]
    eligible: bool
    category: DocumentCategory
    legacy_db_document_type: LegacyDbDocumentType
    method: ClassificationMethod
    review_status: ReviewStatus
    top_score: FiniteFloat
    runner_up_category: DocumentCategory | None = None
    runner_up_score: FiniteFloat | None = None
    margin: FiniteFloat | None = None
    category_scores: list[CategoryScore] = Field(default_factory=list)
    evidence: list[EvidenceSignal] = Field(default_factory=list)
    warnings: list[ClassificationWarning] = Field(default_factory=list)
    detected_references: list[str] = Field(default_factory=list)
    page_marker: tuple[int, int] | None = None
    milliseconds: Nonnegative = 0

    @model_validator(mode="after")
    def verify_page_contract(self):
        if self.legacy_db_document_type != LEGACY_DB_DOCUMENT_TYPE_MAP[self.category]:
            raise ValueError("Legacy database document type does not match category mapping.")
        if self.review_status == "accepted" and (self.category == "unknown" or not self.eligible):
            raise ValueError("Accepted page classification requires an eligible known category.")
        for signal in self.evidence:
            if signal.page_number != self.page_number:
                raise ValueError("Page evidence signal must belong to that page.")
        return self


class LogicalDocumentGroup(ClassificationContract):
    group_index: Annotated[int, Field(gt=0)]
    start_page: Annotated[int, Field(gt=0)]
    end_page: Annotated[int, Field(gt=0)]
    page_numbers: list[Annotated[int, Field(gt=0)]]
    category: DocumentCategory
    legacy_db_document_type: LegacyDbDocumentType
    review_status: ReviewStatus
    boundary_uncertain: bool = False
    grouping_reasons: list[str] = Field(default_factory=list)
    supporting_references: list[str] = Field(default_factory=list)
    warnings: list[ClassificationWarning] = Field(default_factory=list)

    @model_validator(mode="after")
    def verify_page_range(self):
        if self.end_page < self.start_page:
            raise ValueError("Logical group end_page must be >= start_page.")
        expected = list(range(self.start_page, self.end_page + 1))
        if self.page_numbers != expected:
            raise ValueError("Logical group page_numbers must be contiguous from start_page to end_page.")
        if self.legacy_db_document_type != LEGACY_DB_DOCUMENT_TYPE_MAP[self.category]:
            raise ValueError("Logical group legacy_db_document_type mismatch.")
        return self


class ClassifierMetadata(ClassificationContract):
    classification_schema_version: Literal["claims-classification-v1"] = CLASSIFICATION_SCHEMA_VERSION
    classifier_version: Annotated[str, StringConstraints(min_length=1, max_length=64)] = CLASSIFIER_VERSION
    rule_config_version: Annotated[str, StringConstraints(min_length=1, max_length=64)] = RULE_CONFIG_VERSION
    qualified_languages: tuple[str, ...] = ("eng",)
    score_is_calibrated_probability: Literal[False] = False


class ClassificationMetrics(ClassificationContract):
    total_pages: Annotated[int, Field(ge=0)]
    eligible_pages: Annotated[int, Field(ge=0)]
    classified_pages: Annotated[int, Field(ge=0)]
    blank_pages: Annotated[int, Field(ge=0)]
    ineligible_pages: Annotated[int, Field(ge=0)]
    logical_document_count: Annotated[int, Field(ge=0)]
    milliseconds: Nonnegative


class DocumentClassificationResult(ClassificationContract):
    document_id: UUID
    source_sha256: Digest
    extraction_schema_version: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    extraction_compatibility_key: Digest
    classification_compatibility_key: Digest
    metadata: ClassifierMetadata = Field(default_factory=ClassifierMetadata)
    document_category: DocumentCategory
    legacy_db_document_type: LegacyDbDocumentType
    method: ClassificationMethod
    review_status: ReviewStatus
    top_score: FiniteFloat
    runner_up_category: DocumentCategory | None = None
    runner_up_score: FiniteFloat | None = None
    margin: FiniteFloat | None = None
    category_scores: list[CategoryScore] = Field(default_factory=list)
    matched_evidence: list[EvidenceSignal] = Field(default_factory=list)
    pages: list[PageClassificationResult] = Field(default_factory=list)
    logical_documents: list[LogicalDocumentGroup] = Field(default_factory=list)
    warnings: list[ClassificationWarning] = Field(default_factory=list)
    failure: ClassificationFailure | None = None
    metrics: ClassificationMetrics

    @model_validator(mode="after")
    def prevent_overclaim(self):
        if self.legacy_db_document_type != LEGACY_DB_DOCUMENT_TYPE_MAP[self.document_category]:
            raise ValueError("Document legacy_db_document_type does not match category mapping.")
        if self.pages and [p.page_number for p in self.pages] != list(range(1, len(self.pages) + 1)):
            raise ValueError("Pages must preserve original 1..N sequence.")
        if self.review_status == "accepted":
            if self.document_category == "unknown" or self.failure is not None:
                raise ValueError("Accepted classification requires a known category without failure.")
            if not self.matched_evidence:
                raise ValueError("Accepted classification requires grounded evidence.")
            if self.metrics.ineligible_pages > 0:
                raise ValueError("Document with failed or withheld pages cannot be silently accepted.")
        return self
