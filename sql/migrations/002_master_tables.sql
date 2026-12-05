
-- =====================================================
-- AI HOSPITAL PROJECT
-- Migration: 002
-- Description: Create core master tables
-- =====================================================

BEGIN;

-- =====================================================
-- 1. DATA SOURCES
-- =====================================================

CREATE TABLE IF NOT EXISTS data_sources (

    source_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    source_name VARCHAR(255) NOT NULL,

    source_url TEXT NOT NULL UNIQUE,

    source_type VARCHAR(50) NOT NULL
        CHECK (
            source_type IN (
                'government',
                'hospital',
                'insurance_provider',
                'official_directory',
                'manual_verification',
                'other'
            )
        ),

    last_verified_at TIMESTAMPTZ,

    notes TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()

);


-- =====================================================
-- 2. LOCATIONS
-- =====================================================

CREATE TABLE IF NOT EXISTS locations (

    location_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    country VARCHAR(100) NOT NULL DEFAULT 'UAE',

    emirate VARCHAR(100) NOT NULL,

    city VARCHAR(150) NOT NULL,

    area VARCHAR(150) NOT NULL,

    latitude DOUBLE PRECISION
        CHECK (latitude BETWEEN -90 AND 90),

    longitude DOUBLE PRECISION
        CHECK (longitude BETWEEN -180 AND 180),

    geo_location GEOGRAPHY(POINT, 4326)
        GENERATED ALWAYS AS (
            ST_SetSRID(
                ST_MakePoint(longitude, latitude),
                4326
            )::geography
        ) STORED,

    source_id BIGINT REFERENCES data_sources(source_id),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_location
        UNIQUE (country, emirate, city, area),

    CONSTRAINT chk_location_coordinates
        CHECK (
            (latitude IS NULL) = (longitude IS NULL)
        )

);


-- =====================================================
-- 3. HOSPITALS
-- =====================================================

CREATE TABLE IF NOT EXISTS hospitals (

    hospital_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    hospital_name VARCHAR(255) NOT NULL,

    hospital_name_ar VARCHAR(255),

    hospital_type VARCHAR(50) NOT NULL
        DEFAULT 'general',

    description TEXT,

    location_id BIGINT NOT NULL
        REFERENCES locations(location_id),

    address TEXT,

    latitude DOUBLE PRECISION
        CHECK (latitude BETWEEN -90 AND 90),

    longitude DOUBLE PRECISION
        CHECK (longitude BETWEEN -180 AND 180),

    geo_location GEOGRAPHY(POINT, 4326)
        GENERATED ALWAYS AS (
            ST_SetSRID(
                ST_MakePoint(longitude, latitude),
                4326
            )::geography
        ) STORED,

    phone_number VARCHAR(50),

    email VARCHAR(255),

    website TEXT,

    emergency_available BOOLEAN,

    is_active BOOLEAN NOT NULL DEFAULT TRUE,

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

    source_id BIGINT REFERENCES data_sources(source_id),

    last_verified_at TIMESTAMPTZ,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_hospital_location
        UNIQUE (hospital_name, location_id),

    CONSTRAINT chk_hospital_coordinates
        CHECK (
            (latitude IS NULL) = (longitude IS NULL)
        )

);


-- =====================================================
-- 4. MEDICAL SPECIALITIES
-- =====================================================

CREATE TABLE IF NOT EXISTS specialities (

    speciality_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    speciality_name VARCHAR(150) NOT NULL UNIQUE,

    speciality_name_ar VARCHAR(150),

    description TEXT,

    aliases TEXT[] NOT NULL DEFAULT '{}',

    is_active BOOLEAN NOT NULL DEFAULT TRUE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()

);


-- =====================================================
-- 5. INSURANCE PROVIDERS
-- =====================================================

CREATE TABLE IF NOT EXISTS insurance_providers (

    provider_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    provider_name VARCHAR(255) NOT NULL UNIQUE,

    provider_name_ar VARCHAR(255),

    aliases TEXT[] NOT NULL DEFAULT '{}',

    description TEXT,

    website TEXT,

    customer_service_number VARCHAR(50),

    source_id BIGINT REFERENCES data_sources(source_id),

    last_verified_at TIMESTAMPTZ,

    is_active BOOLEAN NOT NULL DEFAULT TRUE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()

);


-- =====================================================
-- 6. INSURANCE PLANS
-- =====================================================

CREATE TABLE IF NOT EXISTS insurance_plans (

    plan_id BIGINT GENERATED ALWAYS AS IDENTITY
        PRIMARY KEY,

    provider_id BIGINT NOT NULL
        REFERENCES insurance_providers(provider_id),

    plan_name VARCHAR(255) NOT NULL,

    network_name VARCHAR(255),

    description TEXT,

    aliases TEXT[] NOT NULL DEFAULT '{}',

    source_id BIGINT REFERENCES data_sources(source_id),

    last_verified_at TIMESTAMPTZ,

    is_active BOOLEAN NOT NULL DEFAULT TRUE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_provider_plan_network
        UNIQUE NULLS NOT DISTINCT (
            provider_id,
            plan_name,
            network_name
        )

);

COMMIT;
