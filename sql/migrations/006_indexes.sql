-- AI HOSPITAL PROJECT
-- Migration 006: Database indexes and automatic timestamps

BEGIN;

-- 1. Geographic indexes

CREATE INDEX IF NOT EXISTS idx_locations_geo
ON locations USING GIST (geo_location);

CREATE INDEX IF NOT EXISTS idx_hospitals_geo
ON hospitals USING GIST (geo_location);


-- 2. Location search indexes

CREATE INDEX IF NOT EXISTS idx_locations_city
ON locations (city);

CREATE INDEX IF NOT EXISTS idx_locations_emirate
ON locations (emirate);

CREATE INDEX IF NOT EXISTS idx_locations_area_trgm
ON locations USING GIN (area gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_locations_city_trgm
ON locations USING GIN (city gin_trgm_ops);


-- 3. Hospital search indexes

CREATE INDEX IF NOT EXISTS idx_hospitals_location_id
ON hospitals (location_id);

CREATE INDEX IF NOT EXISTS idx_hospitals_name_trgm
ON hospitals USING GIN (hospital_name gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_hospitals_active_verified
ON hospitals (location_id, hospital_id)
WHERE is_active = TRUE
AND verification_status = 'verified';


-- 4. Medical speciality indexes

CREATE INDEX IF NOT EXISTS idx_specialities_name_trgm
ON specialities USING GIN (speciality_name gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_specialities_aliases
ON specialities USING GIN (aliases);

CREATE INDEX IF NOT EXISTS idx_hospital_specialities_speciality
ON hospital_specialities (speciality_id, hospital_id);

CREATE INDEX IF NOT EXISTS idx_verified_speciality_mapping
ON hospital_specialities (speciality_id, hospital_id)
WHERE verification_status = 'verified'
AND is_available = TRUE;


-- 5. Insurance provider and plan indexes

CREATE INDEX IF NOT EXISTS idx_insurance_providers_name_trgm
ON insurance_providers USING GIN (provider_name gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_insurance_providers_aliases
ON insurance_providers USING GIN (aliases);

CREATE INDEX IF NOT EXISTS idx_insurance_plans_name_trgm
ON insurance_plans USING GIN (plan_name gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_insurance_plans_network_trgm
ON insurance_plans USING GIN (network_name gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_insurance_plans_aliases
ON insurance_plans USING GIN (aliases);


-- 6. Hospital insurance eligibility indexes

CREATE INDEX IF NOT EXISTS idx_hospital_insurance_plan
ON hospital_insurance (plan_id, hospital_id);

CREATE INDEX IF NOT EXISTS idx_hospital_insurance_verified
ON hospital_insurance (plan_id, hospital_id)
WHERE verification_status = 'verified'
AND coverage_status = 'accepted';

CREATE INDEX IF NOT EXISTS idx_hospital_insurance_validity
ON hospital_insurance (effective_from, effective_until);

CREATE INDEX IF NOT EXISTS idx_hospital_insurance_verification_date
ON hospital_insurance (last_verified_at);


-- 7. Claim analytics indexes

CREATE INDEX IF NOT EXISTS idx_claims_hospital
ON claims (hospital_id);

CREATE INDEX IF NOT EXISTS idx_claims_plan
ON claims (plan_id);

CREATE INDEX IF NOT EXISTS idx_claims_type
ON claims (claim_type);

CREATE INDEX IF NOT EXISTS idx_claims_status
ON claims (claim_status);

CREATE INDEX IF NOT EXISTS idx_claims_review_status
ON claims (review_status);

CREATE INDEX IF NOT EXISTS idx_claims_admission_date
ON claims (admission_date);

CREATE INDEX IF NOT EXISTS idx_claims_service_date
ON claims (service_date);

CREATE INDEX IF NOT EXISTS idx_claims_amount
ON claims (claim_amount);

CREATE INDEX IF NOT EXISTS idx_claims_diagnosis_trgm
ON claims USING GIN (diagnosis gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_claims_diagnosis_codes
ON claims USING GIN (diagnosis_codes);

CREATE INDEX IF NOT EXISTS idx_claims_procedure_codes
ON claims USING GIN (procedure_codes);

CREATE INDEX IF NOT EXISTS idx_claims_real_validated
ON claims (claim_type, admission_date)
WHERE is_synthetic = FALSE
AND review_status = 'validated';

CREATE INDEX IF NOT EXISTS idx_claims_metadata
ON claims USING GIN (metadata);


-- 8. Claim document indexes

CREATE INDEX IF NOT EXISTS idx_claim_documents_claim
ON claim_documents (claim_id);

CREATE INDEX IF NOT EXISTS idx_claim_documents_hash
ON claim_documents (file_hash);

CREATE INDEX IF NOT EXISTS idx_claim_documents_type
ON claim_documents (document_type);

CREATE INDEX IF NOT EXISTS idx_claim_documents_status
ON claim_documents (processing_status);

CREATE INDEX IF NOT EXISTS idx_claim_documents_uploaded
ON claim_documents (uploaded_at);


-- 9. Claim extraction indexes

CREATE INDEX IF NOT EXISTS idx_claim_extractions_document
ON claim_extractions (document_id);

CREATE INDEX IF NOT EXISTS idx_claim_extractions_model
ON claim_extractions (
    model_name,
    model_version,
    extraction_mode
);

CREATE INDEX IF NOT EXISTS idx_claim_extractions_validation
ON claim_extractions (validation_status);

CREATE INDEX IF NOT EXISTS idx_claim_extractions_json
ON claim_extractions USING GIN (validated_json);


-- 10. Processing log indexes

CREATE INDEX IF NOT EXISTS idx_claim_logs_document
ON claim_processing_logs (document_id);

CREATE INDEX IF NOT EXISTS idx_claim_logs_extraction
ON claim_processing_logs (extraction_id);

CREATE INDEX IF NOT EXISTS idx_claim_logs_stage_status
ON claim_processing_logs (processing_stage, status);

CREATE INDEX IF NOT EXISTS idx_claim_logs_created
ON claim_processing_logs (created_at);


-- 11. Automatic updated_at function

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = clock_timestamp();
    RETURN NEW;
END;
$$;


-- 12. Automatic timestamp triggers

DO $$
DECLARE
    table_name TEXT;
BEGIN

    FOREACH table_name IN ARRAY ARRAY[
        'locations',
        'hospitals',
        'specialities',
        'insurance_providers',
        'insurance_plans',
        'hospital_specialities',
        'hospital_insurance',
        'hospital_embeddings',
        'claims',
        'claim_documents'
    ]

    LOOP

        EXECUTE format(
            'DROP TRIGGER IF EXISTS trg_set_updated_at ON %I',
            table_name
        );

        EXECUTE format(
            'CREATE TRIGGER trg_set_updated_at
             BEFORE UPDATE ON %I
             FOR EACH ROW
             EXECUTE FUNCTION set_updated_at()',
            table_name
        );

    END LOOP;

END;
$$;

COMMIT;