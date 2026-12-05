
-- =====================================================
-- AI HOSPITAL PROJECT
-- Migration: 005
-- Description: Insurance Claim Intelligence Tables
-- =====================================================

BEGIN;


-- =====================================================
-- 1. CLAIMS
-- =====================================================

CREATE TABLE IF NOT EXISTS claims (

    claim_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    claim_reference VARCHAR(150) UNIQUE,

    external_claim_number VARCHAR(150),

    patient_reference VARCHAR(150),

    hospital_id BIGINT
        REFERENCES hospitals(hospital_id),

    plan_id BIGINT
        REFERENCES insurance_plans(plan_id),

    hospital_name_raw TEXT,

    insurance_provider_raw TEXT,

    insurance_plan_raw TEXT,

    claim_type VARCHAR(50) NOT NULL
        DEFAULT 'unknown'
        CHECK (
            claim_type IN (
                'inpatient',
                'outpatient',
                'maternity',
                'dental',
                'other',
                'unknown'
            )
        ),

    diagnosis TEXT,

    diagnosis_codes TEXT[] NOT NULL DEFAULT '{}',

    procedure_description TEXT,

    procedure_codes TEXT[] NOT NULL DEFAULT '{}',

    admission_date DATE,

    discharge_date DATE,

    service_date DATE,

    claim_amount NUMERIC(15, 2)
        CHECK (claim_amount >= 0),

    approved_amount NUMERIC(15, 2)
        CHECK (approved_amount >= 0),

    currency VARCHAR(3)
        CHECK (currency ~ '^[A-Z]{3}$'),

    claim_status VARCHAR(30) NOT NULL
        DEFAULT 'unknown'
        CHECK (
            claim_status IN (
                'submitted',
                'pending',
                'approved',
                'partially_approved',
                'rejected',
                'unknown'
            )
        ),

    review_status VARCHAR(30) NOT NULL
        DEFAULT 'pending'
        CHECK (
            review_status IN (
                'pending',
                'validated',
                'human_review_required',
                'rejected'
            )
        ),

    is_synthetic BOOLEAN NOT NULL DEFAULT FALSE,

    notes TEXT,

    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_claim_dates
        CHECK (
            admission_date IS NULL
            OR discharge_date IS NULL
            OR discharge_date >= admission_date
        ),

    CONSTRAINT chk_claim_currency
        CHECK (
            (claim_amount IS NULL
             AND approved_amount IS NULL)
            OR currency IS NOT NULL
        )

);


-- =====================================================
-- 2. CLAIM DOCUMENTS
-- =====================================================

CREATE TABLE IF NOT EXISTS claim_documents (

    document_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    claim_id BIGINT
        REFERENCES claims(claim_id)
        ON DELETE SET NULL,

    original_filename VARCHAR(500) NOT NULL,

    stored_filename VARCHAR(500) NOT NULL,

    storage_path TEXT NOT NULL,

    file_extension VARCHAR(20) NOT NULL,

    mime_type VARCHAR(150),

    file_size_bytes BIGINT
        CHECK (file_size_bytes > 0),

    file_hash VARCHAR(64) NOT NULL
        CHECK (file_hash ~ '^[0-9a-f]{64}$'),

    document_type VARCHAR(50) NOT NULL
        DEFAULT 'unknown'
        CHECK (
            document_type IN (
                'invoice',
                'claim_form',
                'discharge_summary',
                'prescription',
                'other',
                'unknown'
            )
        ),

    page_count INTEGER
        CHECK (page_count > 0),

    extraction_method VARCHAR(30)
        CHECK (
            extraction_method IN (
                'native_pdf',
                'ocr',
                'hybrid',
                'manual'
            )
        ),

    extracted_text TEXT,

    text_language VARCHAR(20),

    ocr_confidence NUMERIC(5, 4)
        CHECK (
            ocr_confidence BETWEEN 0 AND 1
        ),

    processing_status VARCHAR(30) NOT NULL
        DEFAULT 'uploaded'
        CHECK (
            processing_status IN (
                'uploaded',
                'processing',
                'text_extracted',
                'llm_processed',
                'validated',
                'completed',
                'failed',
                'human_review_required'
            )
        ),

    error_message TEXT,

    is_synthetic BOOLEAN NOT NULL DEFAULT FALSE,

    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    processed_at TIMESTAMPTZ,

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()

);


-- =====================================================
-- 3. CLAIM EXTRACTIONS
-- =====================================================

CREATE TABLE IF NOT EXISTS claim_extractions (

    extraction_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    document_id BIGINT NOT NULL
        REFERENCES claim_documents(document_id)
        ON DELETE CASCADE,

    model_name VARCHAR(255) NOT NULL,

    model_version VARCHAR(150) NOT NULL,

    adapter_version VARCHAR(150),

    prompt_version VARCHAR(100),

    schema_version VARCHAR(100) NOT NULL
        DEFAULT '1.0',

    extraction_mode VARCHAR(30) NOT NULL
        DEFAULT 'baseline'
        CHECK (
            extraction_mode IN (
                'baseline',
                'fine_tuned',
                'manual'
            )
        ),

    raw_model_output TEXT,

    extracted_json JSONB,

    validated_json JSONB,

    field_confidence JSONB NOT NULL
        DEFAULT '{}'::jsonb,

    evidence_json JSONB NOT NULL
        DEFAULT '{}'::jsonb,

    validation_errors JSONB NOT NULL
        DEFAULT '[]'::jsonb,

    validation_status VARCHAR(30) NOT NULL
        DEFAULT 'pending'
        CHECK (
            validation_status IN (
                'pending',
                'passed',
                'failed',
                'human_review_required'
            )
        ),

    is_selected BOOLEAN NOT NULL DEFAULT FALSE,

    input_tokens INTEGER
        CHECK (input_tokens >= 0),

    output_tokens INTEGER
        CHECK (output_tokens >= 0),

    inference_time_ms DOUBLE PRECISION
        CHECK (inference_time_ms >= 0),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_selected_extraction
        CHECK (
            NOT is_selected
            OR (
                validation_status = 'passed'
                AND validated_json IS NOT NULL
            )
        ),

    CONSTRAINT chk_validated_output
        CHECK (
            validation_status <> 'passed'
            OR validated_json IS NOT NULL
        )

);


-- Only one selected extraction per document

CREATE UNIQUE INDEX IF NOT EXISTS
    uq_selected_document_extraction
ON claim_extractions (document_id)
WHERE is_selected = TRUE;


-- =====================================================
-- 4. CLAIM PROCESSING LOGS
-- =====================================================

CREATE TABLE IF NOT EXISTS claim_processing_logs (

    log_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    document_id BIGINT NOT NULL
        REFERENCES claim_documents(document_id)
        ON DELETE CASCADE,

    extraction_id BIGINT
        REFERENCES claim_extractions(extraction_id)
        ON DELETE SET NULL,

    processing_stage VARCHAR(50) NOT NULL
        CHECK (
            processing_stage IN (
                'upload',
                'preprocessing',
                'pdf_extraction',
                'ocr',
                'text_cleaning',
                'classification',
                'llm_extraction',
                'validation',
                'database_storage',
                'human_review'
            )
        ),

    status VARCHAR(30) NOT NULL
        CHECK (
            status IN (
                'started',
                'completed',
                'failed',
                'skipped'
            )
        ),

    message TEXT,

    error_code VARCHAR(100),

    duration_ms DOUBLE PRECISION
        CHECK (duration_ms >= 0),

    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()

);

COMMIT;
