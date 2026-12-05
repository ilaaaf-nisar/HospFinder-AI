
-- =====================================================
-- AI HOSPITAL PROJECT
-- Migration: 001
-- Description: Initialize required database extensions
-- =====================================================

BEGIN;

-- Geographic and spatial operations
CREATE EXTENSION IF NOT EXISTS postgis;

-- Vector storage and semantic similarity search
CREATE EXTENSION IF NOT EXISTS vector;

-- Text similarity and fuzzy matching
CREATE EXTENSION IF NOT EXISTS pg_trgm;

COMMIT;
