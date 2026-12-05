BEGIN;

-- Geographic references are separate from hospital location and fixture identities.
CREATE TABLE IF NOT EXISTS public.geographic_places (
    source_id text PRIMARY KEY,
    parent_id text REFERENCES public.geographic_places(source_id) DEFERRABLE INITIALLY DEFERRED,
    evidence jsonb NOT NULL,
    geo_location geography(Point, 4326) NOT NULL,
    boundary geometry(MultiPolygon, 4326),
    CONSTRAINT geographic_place_source_matches CHECK (evidence->>'source_id' = source_id),
    CONSTRAINT geographic_place_parent_not_self CHECK (parent_id IS NULL OR parent_id <> source_id),
    CONSTRAINT geographic_place_valid_boundary CHECK (boundary IS NULL OR ST_IsValid(boundary))
);

CREATE INDEX IF NOT EXISTS geographic_places_geo_gist ON public.geographic_places USING gist (geo_location);
CREATE INDEX IF NOT EXISTS geographic_places_boundary_gist ON public.geographic_places USING gist (boundary);
CREATE INDEX IF NOT EXISTS geographic_places_parent_idx ON public.geographic_places (parent_id);
CREATE INDEX IF NOT EXISTS geographic_places_aliases_gin ON public.geographic_places USING gin ((evidence->'aliases'));

COMMIT;

