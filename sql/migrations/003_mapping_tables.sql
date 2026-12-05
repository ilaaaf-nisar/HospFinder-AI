
-- =====================================================
-- AI HOSPITAL PROJECT
-- Migration: 003
-- Description: Hospital speciality and insurance mappings
-- =====================================================

BEGIN;

-- =====================================================
-- 1. HOSPITAL SPECIALITIES
-- =====================================================

CREATE TABLE IF NOT EXISTS hospital_specialities (

    hospital_speciality_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    hospital_id BIGINT NOT NULL
        REFERENCES hospitals(hospital_id)
        ON DELETE CASCADE,

    speciality_id BIGINT NOT NULL
        REFERENCES specialities(speciality_id),

    department_name VARCHAR(255),

    description TEXT,

    is_available BOOLEAN,

    verification_status VARCHAR(30) NOT NULL
        DEFAULT 'unverified'
        CHECK (
            verification_status IN (
                'verified',
                'unverified',
                'pending',
                'outdated'
            )
        ),

    source_id BIGINT
        REFERENCES data_sources(source_id),

    last_verified_at TIMESTAMPTZ,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_hospital_speciality
        UNIQUE (hospital_id, speciality_id),

    CONSTRAINT chk_speciality_verification
        CHECK (
            verification_status <> 'verified'
            OR (
                source_id IS NOT NULL
                AND last_verified_at IS NOT NULL
            )
        )

);


-- =====================================================
-- 2. HOSPITAL INSURANCE NETWORK COVERAGE
-- =====================================================

CREATE TABLE IF NOT EXISTS hospital_insurance (

    hospital_insurance_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    hospital_id BIGINT NOT NULL
        REFERENCES hospitals(hospital_id)
        ON DELETE CASCADE,

    plan_id BIGINT NOT NULL
        REFERENCES insurance_plans(plan_id),

    coverage_status VARCHAR(30) NOT NULL
        DEFAULT 'unknown'
        CHECK (
            coverage_status IN (
                'accepted',
                'not_accepted',
                'conditional',
                'unknown'
            )
        ),

    direct_billing_available BOOLEAN,

    preauthorization_required BOOLEAN,

    inpatient_covered BOOLEAN,

    outpatient_covered BOOLEAN,

    emergency_covered BOOLEAN,

    coverage_notes TEXT,

    exclusions TEXT,

    effective_from DATE,

    effective_until DATE,

    verification_status VARCHAR(30) NOT NULL
        DEFAULT 'unverified'
        CHECK (
            verification_status IN (
                'verified',
                'unverified',
                'pending',
                'outdated'
            )
        ),

    source_id BIGINT
        REFERENCES data_sources(source_id),

    last_verified_at TIMESTAMPTZ,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_hospital_insurance_plan
        UNIQUE (hospital_id, plan_id),

    CONSTRAINT chk_coverage_dates
        CHECK (
            effective_until IS NULL
            OR effective_from IS NULL
            OR effective_until >= effective_from
        ),

    CONSTRAINT chk_insurance_verification
        CHECK (
            verification_status <> 'verified'
            OR (
                source_id IS NOT NULL
                AND last_verified_at IS NOT NULL
            )
        )

);

COMMIT;
