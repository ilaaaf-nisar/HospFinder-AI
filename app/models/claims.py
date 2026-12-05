"""Mappings for the dedicated claims schema; migrations own DDL."""
from sqlalchemy import (
    BigInteger, Boolean, CheckConstraint, Date, DateTime, Double, ForeignKey, ForeignKeyConstraint,
    Identity, Index, Integer, Numeric, String, Text, UniqueConstraint, Uuid, text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, mapped_column


class ClaimsBase(DeclarativeBase):
    pass


class Claim(ClaimsBase):
    __tablename__ = 'claims'
    __table_args__ = (
        CheckConstraint('(((claim_amount IS NULL) AND (approved_amount IS NULL)) OR (currency IS NOT NULL))', name='chk_claim_currency'),
        CheckConstraint('((admission_date IS NULL) OR (discharge_date IS NULL) OR (discharge_date >= admission_date))', name='chk_claim_dates'),
        CheckConstraint('(approved_amount >= (0)::numeric)', name='claims_approved_amount_check'),
        CheckConstraint('(claim_amount >= (0)::numeric)', name='claims_claim_amount_check'),
        CheckConstraint("((claim_status)::text = ANY ((ARRAY['submitted'::character varying, 'pending'::character varying, 'approved'::character varying, 'partially_approved'::character varying, 'rejected'::character varying, 'unknown'::character varying])::text[]))", name='claims_claim_status_check'),
        CheckConstraint("((claim_type)::text = ANY ((ARRAY['inpatient'::character varying, 'outpatient'::character varying, 'maternity'::character varying, 'dental'::character varying, 'other'::character varying, 'unknown'::character varying])::text[]))", name='claims_claim_type_check'),
        CheckConstraint("((currency)::text ~ '^[A-Z]{3}$'::text)", name='claims_currency_check'),
        CheckConstraint("((review_status)::text = ANY ((ARRAY['pending'::character varying, 'validated'::character varying, 'human_review_required'::character varying, 'rejected'::character varying])::text[]))", name='claims_review_status_check'),
        UniqueConstraint('tenant_id', 'claim_id'),
        UniqueConstraint('tenant_id', 'claim_reference'),
        CheckConstraint('is_synthetic'),
        {"schema": "claims_data"},
    )

    claim_id = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    claim_reference = mapped_column(String(150), nullable=True)
    external_claim_number = mapped_column(String(150), nullable=True)
    patient_reference = mapped_column(String(150), nullable=True)
    hospital_id = mapped_column(BigInteger, ForeignKey('claims_data.hospitals.hospital_id'), nullable=True)
    plan_id = mapped_column(BigInteger, ForeignKey('claims_data.insurance_plans.plan_id'), nullable=True)
    hospital_name_raw = mapped_column(Text, nullable=True)
    insurance_provider_raw = mapped_column(Text, nullable=True)
    insurance_plan_raw = mapped_column(Text, nullable=True)
    claim_type = mapped_column(String(50), nullable=False, server_default=text("'unknown'::character varying"))
    diagnosis = mapped_column(Text, nullable=True)
    diagnosis_codes = mapped_column(ARRAY(Text), nullable=False, server_default=text("'{}'::text[]"))
    procedure_description = mapped_column(Text, nullable=True)
    procedure_codes = mapped_column(ARRAY(Text), nullable=False, server_default=text("'{}'::text[]"))
    admission_date = mapped_column(Date, nullable=True)
    discharge_date = mapped_column(Date, nullable=True)
    service_date = mapped_column(Date, nullable=True)
    claim_amount = mapped_column(Numeric(15,2), nullable=True)
    approved_amount = mapped_column(Numeric(15,2), nullable=True)
    currency = mapped_column(String(3), nullable=True)
    claim_status = mapped_column(String(30), nullable=False, server_default=text("'unknown'::character varying"))
    review_status = mapped_column(String(30), nullable=False, server_default=text("'pending'::character varying"))
    is_synthetic = mapped_column(Boolean, nullable=False, server_default=text('false'))
    notes = mapped_column(Text, nullable=True)
    metadata_json = mapped_column('metadata', JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    created_at = mapped_column(DateTime(timezone=True), nullable=False, server_default=text('now()'))
    updated_at = mapped_column(DateTime(timezone=True), nullable=False, server_default=text('now()'))
    tenant_id = mapped_column(Uuid, nullable=False)
    public_id = mapped_column(Uuid, nullable=False, unique=True)
    actor_id = mapped_column(Uuid, nullable=False)


class ClaimDocument(ClaimsBase):
    __tablename__ = 'claim_documents'
    __table_args__ = (
        CheckConstraint("((document_type)::text = ANY ((ARRAY['invoice'::character varying, 'claim_form'::character varying, 'discharge_summary'::character varying, 'prescription'::character varying, 'other'::character varying, 'unknown'::character varying])::text[]))", name='claim_documents_document_type_check'),
        CheckConstraint("((extraction_method)::text = ANY ((ARRAY['native_pdf'::character varying, 'ocr'::character varying, 'hybrid'::character varying, 'manual'::character varying])::text[]))", name='claim_documents_extraction_method_check'),
        CheckConstraint("((file_hash)::text ~ '^[0-9a-f]{64}$'::text)", name='claim_documents_file_hash_check'),
        CheckConstraint('(file_size_bytes > 0)', name='claim_documents_file_size_bytes_check'),
        CheckConstraint('((ocr_confidence >= (0)::numeric) AND (ocr_confidence <= (1)::numeric))', name='claim_documents_ocr_confidence_check'),
        CheckConstraint('(page_count > 0)', name='claim_documents_page_count_check'),
        UniqueConstraint('tenant_id', 'document_id'),
        UniqueConstraint('tenant_id', 'claim_id', 'file_hash'),
        UniqueConstraint('tenant_id', 'claim_id', 'document_id'),
        ForeignKeyConstraint(('tenant_id', 'claim_id'), ('claims_data.claims.tenant_id', 'claims_data.claims.claim_id'), ondelete='SET NULL (claim_id)'),
        CheckConstraint('is_synthetic'),
        CheckConstraint("processing_status IN ('uploaded','awaiting_extraction','failed')"),
        {"schema": "claims_data"},
    )

    document_id = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    claim_id = mapped_column(BigInteger, nullable=True)
    original_filename = mapped_column(String(500), nullable=False)
    stored_filename = mapped_column(String(500), nullable=False)
    storage_path = mapped_column(Text, nullable=False)
    file_extension = mapped_column(String(20), nullable=False)
    mime_type = mapped_column(String(150), nullable=True)
    file_size_bytes = mapped_column(BigInteger, nullable=True)
    file_hash = mapped_column(String(64), nullable=False)
    document_type = mapped_column(String(50), nullable=False, server_default=text("'unknown'::character varying"))
    page_count = mapped_column(Integer, nullable=True)
    extraction_method = mapped_column(String(30), nullable=True)
    extracted_text = mapped_column(Text, nullable=True)
    text_language = mapped_column(String(20), nullable=True)
    ocr_confidence = mapped_column(Numeric(5,4), nullable=True)
    processing_status = mapped_column(String(30), nullable=False, server_default=text("'uploaded'::character varying"))
    error_message = mapped_column(Text, nullable=True)
    is_synthetic = mapped_column(Boolean, nullable=False, server_default=text('false'))
    metadata_json = mapped_column('metadata', JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    uploaded_at = mapped_column(DateTime(timezone=True), nullable=False, server_default=text('now()'))
    processed_at = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at = mapped_column(DateTime(timezone=True), nullable=False, server_default=text('now()'))
    tenant_id = mapped_column(Uuid, nullable=False)
    public_id = mapped_column(Uuid, nullable=False, unique=True)


class ClaimExtraction(ClaimsBase):
    __tablename__ = 'claim_extractions'
    __table_args__ = (
        CheckConstraint("((NOT is_selected) OR (((validation_status)::text = 'passed'::text) AND (validated_json IS NOT NULL)))", name='chk_selected_extraction'),
        CheckConstraint("(((validation_status)::text <> 'passed'::text) OR (validated_json IS NOT NULL))", name='chk_validated_output'),
        CheckConstraint("((extraction_mode)::text = ANY ((ARRAY['baseline'::character varying, 'fine_tuned'::character varying, 'manual'::character varying])::text[]))", name='claim_extractions_extraction_mode_check'),
        CheckConstraint('(inference_time_ms >= (0)::double precision)', name='claim_extractions_inference_time_ms_check'),
        CheckConstraint('(input_tokens >= 0)', name='claim_extractions_input_tokens_check'),
        CheckConstraint('(output_tokens >= 0)', name='claim_extractions_output_tokens_check'),
        CheckConstraint("((validation_status)::text = ANY ((ARRAY['pending'::character varying, 'passed'::character varying, 'failed'::character varying, 'human_review_required'::character varying])::text[]))", name='claim_extractions_validation_status_check'),
        UniqueConstraint('tenant_id', 'document_id', 'extraction_id'),
        ForeignKeyConstraint(('tenant_id', 'document_id'), ('claims_data.claim_documents.tenant_id', 'claims_data.claim_documents.document_id'), ondelete='CASCADE'),
        Index('uq_selected_document_extraction', 'document_id', unique=True, postgresql_where=text('is_selected = true')),
        {"schema": "claims_data"},
    )

    extraction_id = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    document_id = mapped_column(BigInteger, ForeignKey('claims_data.claim_documents.document_id', ondelete='CASCADE'), nullable=False)
    model_name = mapped_column(String(255), nullable=False)
    model_version = mapped_column(String(150), nullable=False)
    adapter_version = mapped_column(String(150), nullable=True)
    prompt_version = mapped_column(String(100), nullable=True)
    schema_version = mapped_column(String(100), nullable=False, server_default=text("'1.0'::character varying"))
    extraction_mode = mapped_column(String(30), nullable=False, server_default=text("'baseline'::character varying"))
    raw_model_output = mapped_column(Text, nullable=True)
    extracted_json = mapped_column(JSONB, nullable=True)
    validated_json = mapped_column(JSONB, nullable=True)
    field_confidence = mapped_column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    evidence_json = mapped_column(JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    validation_errors = mapped_column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))
    validation_status = mapped_column(String(30), nullable=False, server_default=text("'pending'::character varying"))
    is_selected = mapped_column(Boolean, nullable=False, server_default=text('false'))
    input_tokens = mapped_column(Integer, nullable=True)
    output_tokens = mapped_column(Integer, nullable=True)
    inference_time_ms = mapped_column(Double, nullable=True)
    created_at = mapped_column(DateTime(timezone=True), nullable=False, server_default=text('now()'))
    tenant_id = mapped_column(Uuid, nullable=False)


class ClaimProcessingLog(ClaimsBase):
    __tablename__ = 'claim_processing_logs'
    __table_args__ = (
        CheckConstraint('(duration_ms >= (0)::double precision)', name='claim_processing_logs_duration_ms_check'),
        CheckConstraint("((processing_stage)::text = ANY ((ARRAY['upload'::character varying, 'preprocessing'::character varying, 'pdf_extraction'::character varying, 'ocr'::character varying, 'text_cleaning'::character varying, 'classification'::character varying, 'llm_extraction'::character varying, 'validation'::character varying, 'database_storage'::character varying, 'human_review'::character varying])::text[]))", name='claim_processing_logs_processing_stage_check'),
        CheckConstraint("((status)::text = ANY ((ARRAY['started'::character varying, 'completed'::character varying, 'failed'::character varying, 'skipped'::character varying])::text[]))", name='claim_processing_logs_status_check'),
        ForeignKeyConstraint(('tenant_id', 'document_id'), ('claims_data.claim_documents.tenant_id', 'claims_data.claim_documents.document_id'), ondelete='CASCADE'),
        ForeignKeyConstraint(('tenant_id', 'document_id', 'extraction_id'), ('claims_data.claim_extractions.tenant_id', 'claims_data.claim_extractions.document_id', 'claims_data.claim_extractions.extraction_id'), ondelete='SET NULL (extraction_id)'),
        CheckConstraint("error_code IS NULL OR error_code IN ('storage_unavailable','integrity_failed')"),
        {"schema": "claims_data"},
    )

    log_id = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    document_id = mapped_column(BigInteger, ForeignKey('claims_data.claim_documents.document_id', ondelete='CASCADE'), nullable=False)
    extraction_id = mapped_column(BigInteger, ForeignKey('claims_data.claim_extractions.extraction_id', ondelete='SET NULL'), nullable=True)
    processing_stage = mapped_column(String(50), nullable=False)
    status = mapped_column(String(30), nullable=False)
    message = mapped_column(Text, nullable=True)
    error_code = mapped_column(String(100), nullable=True)
    duration_ms = mapped_column(Double, nullable=True)
    metadata_json = mapped_column('metadata', JSONB, nullable=False, server_default=text("'{}'::jsonb"))
    created_at = mapped_column(DateTime(timezone=True), nullable=False, server_default=text('now()'))
    tenant_id = mapped_column(Uuid, nullable=False)
    actor_id = mapped_column(Uuid, nullable=False)
    correlation_id = mapped_column(Uuid, nullable=False)


class HospitalReference(ClaimsBase):
    __tablename__ = 'hospitals'
    __table_args__ = {"schema": "claims_data"}
    hospital_id = mapped_column(BigInteger, primary_key=True)


class PlanReference(ClaimsBase):
    __tablename__ = 'insurance_plans'
    __table_args__ = {"schema": "claims_data"}
    plan_id = mapped_column(BigInteger, primary_key=True)
