
-- =====================================================
-- AI HOSPITAL PROJECT
-- Migration: 004
-- Description: Semantic embedding storage
-- =====================================================

BEGIN;

CREATE TABLE IF NOT EXISTS hospital_embeddings (

    embedding_id BIGINT
        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    hospital_id BIGINT NOT NULL
        REFERENCES hospitals(hospital_id)
        ON DELETE CASCADE,

    embedding_type VARCHAR(50) NOT NULL
        CHECK (
            embedding_type IN (
                'hospital_profile',
                'speciality',
                'insurance',
                'location',
                'services',
                'combined'
            )
        ),

    chunk_index INTEGER NOT NULL DEFAULT 0
        CHECK (chunk_index >= 0),

    content TEXT NOT NULL
        CHECK (LENGTH(TRIM(content)) > 0),

    content_hash VARCHAR(64) NOT NULL,

    embedding VECTOR(768) NOT NULL,

    embedding_model VARCHAR(255) NOT NULL
        DEFAULT 'intfloat/multilingual-e5-base',

    model_version VARCHAR(100) NOT NULL,

    language VARCHAR(20) NOT NULL DEFAULT 'en',

    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    source_id BIGINT
        REFERENCES data_sources(source_id),

    is_active BOOLEAN NOT NULL DEFAULT TRUE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_hospital_embedding
        UNIQUE (
            hospital_id,
            embedding_type,
            chunk_index,
            language,
            embedding_model,
            model_version
        )

);


-- HNSW index for cosine distance searches

CREATE INDEX IF NOT EXISTS idx_hospital_embeddings_hnsw
ON hospital_embeddings
USING hnsw (embedding vector_cosine_ops)
WITH (
    m = 16,
    ef_construction = 64
);


-- Index for retrieving embeddings by hospital

CREATE INDEX IF NOT EXISTS idx_embeddings_hospital_id
ON hospital_embeddings (hospital_id);


-- Index for embedding type

CREATE INDEX IF NOT EXISTS idx_embeddings_type
ON hospital_embeddings (embedding_type);


-- Index for JSON metadata filtering

CREATE INDEX IF NOT EXISTS idx_embeddings_metadata
ON hospital_embeddings
USING GIN (metadata);

COMMIT;
