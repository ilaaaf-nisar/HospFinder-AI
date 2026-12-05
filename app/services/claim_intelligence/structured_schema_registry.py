"""Versioned structured extraction schema registry, routing, compatibility keys, and JSON Schema export."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from app.schemas.document_classification import (
    CLASSIFICATION_SCHEMA_VERSION,
    DocumentClassificationResult,
    KNOWN_DOCUMENT_CATEGORIES,
    LEGACY_DB_DOCUMENT_TYPE_MAP,
)
from app.schemas.document_extraction import ExtractionResult, SCHEMA_VERSION
from app.schemas.structured_claims import (
    ClaimFormExtraction,
    ClaimSettlementExtraction,
    ConsultationReportExtraction,
    DiagnosticReportExtraction,
    DischargeSummaryExtraction,
    ExplanationOfBenefitsExtraction,
    InsuranceAuthorizationExtraction,
    LaboratoryReportExtraction,
    MedicalInvoiceExtraction,
    ModelExecutionMetadata,
    PrescriptionExtraction,
    STRUCTURED_EXTRACTION_SCHEMA_VERSION,
    SchemaRouteDecision,
    StructuredExtractionEnvelope,
    VALIDATION_CONFIG_VERSION,
)


@dataclass(frozen=True)
class SchemaRegistryEntry:
    category: str
    schema_name: str
    schema_version: str
    model_cls: type
    required_core_fields: tuple[str, ...]
    legacy_db_document_type: str
    persistence_note: str


SCHEMA_REGISTRY: dict[str, SchemaRegistryEntry] = {
    "medical_invoice": SchemaRegistryEntry(
        category="medical_invoice",
        schema_name="MedicalInvoiceExtraction",
        schema_version=STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        model_cls=MedicalInvoiceExtraction,
        required_core_fields=("invoice_reference", "invoice_total"),
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP["medical_invoice"],
        persistence_note="Structured payload stored in claim_extractions.validated_json; do not overwrite claim_amount directly.",
    ),
    "claim_form": SchemaRegistryEntry(
        category="claim_form",
        schema_name="ClaimFormExtraction",
        schema_version=STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        model_cls=ClaimFormExtraction,
        required_core_fields=("claim_reference", "requested_reimbursement"),
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP["claim_form"],
        persistence_note="Stored in claim_extractions.validated_json; claim_type/claim_amount projection deferred to Phase 9.5.",
    ),
    "discharge_summary": SchemaRegistryEntry(
        category="discharge_summary",
        schema_name="DischargeSummaryExtraction",
        schema_version=STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        model_cls=DischargeSummaryExtraction,
        required_core_fields=("admission_date", "discharge_date"),
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP["discharge_summary"],
        persistence_note="Stored in claim_extractions.validated_json; preserves clinical uncertainty without mutating claims.diagnosis.",
    ),
    "prescription": SchemaRegistryEntry(
        category="prescription",
        schema_name="PrescriptionExtraction",
        schema_version=STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        model_cls=PrescriptionExtraction,
        required_core_fields=("medications",),
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP["prescription"],
        persistence_note="Stored in claim_extractions.validated_json; medication array has no legacy scalar column.",
    ),
    "laboratory_report": SchemaRegistryEntry(
        category="laboratory_report",
        schema_name="LaboratoryReportExtraction",
        schema_version=STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        model_cls=LaboratoryReportExtraction,
        required_core_fields=("results",),
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP["laboratory_report"],
        persistence_note="Stored in claim_extractions.validated_json; legacy document_type projects to 'other'.",
    ),
    "diagnostic_report": SchemaRegistryEntry(
        category="diagnostic_report",
        schema_name="DiagnosticReportExtraction",
        schema_version=STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        model_cls=DiagnosticReportExtraction,
        required_core_fields=("findings", "impression"),
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP["diagnostic_report"],
        persistence_note="Stored in claim_extractions.validated_json; legacy document_type projects to 'other'.",
    ),
    "consultation_report": SchemaRegistryEntry(
        category="consultation_report",
        schema_name="ConsultationReportExtraction",
        schema_version=STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        model_cls=ConsultationReportExtraction,
        required_core_fields=("presenting_complaint", "assessment"),
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP["consultation_report"],
        persistence_note="Stored in claim_extractions.validated_json; legacy document_type projects to 'other'.",
    ),
    "insurance_authorization": SchemaRegistryEntry(
        category="insurance_authorization",
        schema_name="InsuranceAuthorizationExtraction",
        schema_version=STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        model_cls=InsuranceAuthorizationExtraction,
        required_core_fields=("authorization_reference", "authorization_status"),
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP["insurance_authorization"],
        persistence_note="Stored in claim_extractions.validated_json; authorization does not update claims.claim_status.",
    ),
    "explanation_of_benefits": SchemaRegistryEntry(
        category="explanation_of_benefits",
        schema_name="ExplanationOfBenefitsExtraction",
        schema_version=STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        model_cls=ExplanationOfBenefitsExtraction,
        required_core_fields=("billed_amount", "allowed_amount"),
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP["explanation_of_benefits"],
        persistence_note="Stored in claim_extractions.validated_json; EOB line items require JSONB or future Phase 9.5 tables.",
    ),
    "claim_settlement": SchemaRegistryEntry(
        category="claim_settlement",
        schema_name="ClaimSettlementExtraction",
        schema_version=STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        model_cls=ClaimSettlementExtraction,
        required_core_fields=("settlement_reference", "settlement_amount"),
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP["claim_settlement"],
        persistence_note="Stored in claim_extractions.validated_json; settlement differs from approved_amount and actual payment.",
    ),
}

assert set(SCHEMA_REGISTRY) == set(KNOWN_DOCUMENT_CATEGORIES)

# Runtime validation constraints that JSON Schema alone cannot enforce and must run post-generation.
RUNTIME_ONLY_CONSTRAINTS: tuple[str, ...] = (
    "Duplicate JSON key rejection during strict parsing.",
    "Non-finite JSON constant (NaN/Infinity/-Infinity) rejection at parser level.",
    "Evidence locator existence against the immutable canonical ExtractionResult snapshot.",
    "Evidence page_number inclusion within the authorized logical document-group page_range.",
    "Cross-document and cross-tenant source_sha256 / document_id binding.",
    "Source-text normalization match and value-to-evidence semantic support verification.",
    "Currency-aware Decimal arithmetic reconciliation (line items, subtotals, tax/discount, EOB, settlement).",
    "Cross-field temporal ordering (admission <= discharge, effective <= expiry, collection <= report).",
    "Compatibility-key verification against extraction, classification, schema, validation, and model versions.",
)


def structured_compatibility_key(
    *,
    source_sha256: str,
    extraction_compatibility_key: str,
    classification_compatibility_key: str,
    logical_group_index: int,
    page_range: tuple[int, int],
    category: str,
    schema_version: str = STRUCTURED_EXTRACTION_SCHEMA_VERSION,
    validation_config_version: str = VALIDATION_CONFIG_VERSION,
    model_metadata: ModelExecutionMetadata | None = None,
) -> str:
    meta = (model_metadata or ModelExecutionMetadata()).model_dump(mode="json")
    payload = (
        source_sha256,
        extraction_compatibility_key,
        classification_compatibility_key,
        logical_group_index,
        list(page_range),
        category,
        schema_version,
        validation_config_version,
        meta,
    )
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def structured_compatible(
    expected_key: str,
    envelope: StructuredExtractionEnvelope,
    *,
    extraction: ExtractionResult,
    classification: DocumentClassificationResult,
) -> bool:
    return (
        envelope.structured_compatibility_key == expected_key
        and envelope.document_id == extraction.document_id == classification.document_id
        and envelope.source_sha256 == extraction.source_sha256 == classification.source_sha256
        and envelope.extraction_compatibility_key == extraction.compatibility_key == classification.extraction_compatibility_key
        and envelope.classification_compatibility_key == classification.classification_compatibility_key
        and envelope.schema_version == STRUCTURED_EXTRACTION_SCHEMA_VERSION
    )


def route_extraction_schemas(
    extraction: ExtractionResult,
    classification: DocumentClassificationResult,
) -> list[SchemaRouteDecision]:
    """Select category-specific structured schemas strictly per eligible logical document group."""
    if extraction.schema_version != SCHEMA_VERSION:
        raise ValueError("Unsupported extraction schema version.")
    if classification.metadata.classification_schema_version != CLASSIFICATION_SCHEMA_VERSION:
        raise ValueError("Unsupported classification schema version.")
    if (
        classification.document_id != extraction.document_id
        or classification.source_sha256 != extraction.source_sha256
        or classification.extraction_compatibility_key != extraction.compatibility_key
    ):
        raise ValueError("Extraction and classification artifacts do not match.")

    pages_by_num = {p.number: p for p in extraction.pages}
    cls_pages_by_num = {p.page_number: p for p in classification.pages}
    decisions: list[SchemaRouteDecision] = []

    def withhold(group_idx: int, page_range: tuple[int, int], category: str, reason: str) -> SchemaRouteDecision:
        return SchemaRouteDecision(
            document_id=extraction.document_id,
            source_sha256=extraction.source_sha256,
            logical_group_index=group_idx,
            page_range=page_range,
            category=category,
            eligible=False,
            schema_name=None,
            schema_version=None,
            withheld_reason=reason,
            extraction_compatibility_key=extraction.compatibility_key,
            classification_compatibility_key=classification.classification_compatibility_key,
        )

    # English-only and extraction-level eligibility gates.
    if extraction.requested_languages != ("eng",) or classification.metadata.qualified_languages != ("eng",):
        page_end = max(1, len(extraction.pages))
        return [withhold(1, (1, page_end), "unknown", "unsupported_language")]
    if extraction.status == "failed" or classification.review_status in ("ineligible", "unsupported"):
        page_end = max(1, len(extraction.pages))
        return [withhold(1, (1, page_end), "unknown", classification.failure or "ineligible_extraction")]
    if not classification.logical_documents:
        page_end = max(1, len(extraction.pages))
        return [withhold(1, (1, page_end), "unknown", "no_logical_documents")]

    for group in classification.logical_documents:
        prange = (group.start_page, group.end_page)
        if group.category not in SCHEMA_REGISTRY:
            decisions.append(withhold(group.group_index, prange, group.category, "unknown_or_unsupported_category"))
            continue
        if group.review_status != "accepted" or group.boundary_uncertain:
            reason = "uncertain_boundary" if group.boundary_uncertain else f"classification_{group.review_status}"
            decisions.append(withhold(group.group_index, prange, group.category, reason))
            continue
        # Verify every page inside the logical group passed extraction and classification eligibility.
        bad_page = None
        for pnum in group.page_numbers:
            ep = pages_by_num.get(pnum)
            cp = cls_pages_by_num.get(pnum)
            if ep is None or cp is None or ep.status != "completed" or not cp.eligible:
                bad_page = pnum
                break
        if bad_page is not None:
            decisions.append(withhold(group.group_index, prange, group.category, f"ineligible_page_{bad_page}"))
            continue
        # For single-group documents, also require document-level accepted status.
        if len(classification.logical_documents) == 1 and classification.review_status != "accepted":
            decisions.append(withhold(group.group_index, prange, group.category, f"document_{classification.review_status}"))
            continue

        entry = SCHEMA_REGISTRY[group.category]
        decisions.append(
            SchemaRouteDecision(
                document_id=extraction.document_id,
                source_sha256=extraction.source_sha256,
                logical_group_index=group.group_index,
                page_range=prange,
                category=entry.category,
                eligible=True,
                schema_name=entry.schema_name,
                schema_version=entry.schema_version,
                withheld_reason=None,
                extraction_compatibility_key=extraction.compatibility_key,
                classification_compatibility_key=classification.classification_compatibility_key,
            )
        )
    return decisions


def export_json_schemas(output_dir: Path) -> dict:
    """Export Pydantic-generated JSON Schemas for all 10 supported categories plus a versioned registry index."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exported = {}
    for category, entry in SCHEMA_REGISTRY.items():
        schema_doc = entry.model_cls.model_json_schema(mode="serialization")
        schema_doc["$id"] = f"urn:hospital-ai:claims:schema:{entry.schema_version}:{category}"
        schema_doc["x-schema-version"] = entry.schema_version
        schema_doc["x-document-category"] = category
        schema_doc["x-legacy-db-document-type"] = entry.legacy_db_document_type
        schema_doc["x-runtime-only-constraints"] = list(RUNTIME_ONLY_CONSTRAINTS)
        filename = f"{category}.schema.json"
        raw = json.dumps(schema_doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        (output_dir / filename).write_text(raw, encoding="utf-8")
        exported[category] = {
            "schema_name": entry.schema_name,
            "schema_version": entry.schema_version,
            "file": filename,
            "sha256": sha256(raw.encode("utf-8")).hexdigest(),
            "required_core_fields": list(entry.required_core_fields),
            "legacy_db_document_type": entry.legacy_db_document_type,
        }
    manifest = {
        "schema_version": STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        "validation_config_version": VALIDATION_CONFIG_VERSION,
        "category_count": len(exported),
        "schema_constrained_decoding_implemented": False,
        "runtime_only_constraints": list(RUNTIME_ONLY_CONSTRAINTS),
        "schemas": exported,
    }
    (output_dir / "registry.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
