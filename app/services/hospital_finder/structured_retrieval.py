"""Parameterized hard eligibility and PostGIS distance for synthetic search."""

import json

from sqlalchemy import text

from app.services.hospital_finder.hospital_documents import SYNTHETIC_SOURCE_URL
from app.services.hospital_finder.hospital_vectors import guard


ELIGIBILITY_SQL = text("""
    WITH request AS (
        SELECT CASE WHEN CAST(:latitude AS double precision) IS NOT NULL THEN
            CAST(ST_SetSRID(ST_MakePoint(
                CAST(:longitude AS double precision), CAST(:latitude AS double precision)
            ), 4326) AS geography) END AS origin,
            COALESCE(CAST(:as_of AS date), CURRENT_DATE) AS check_date,
            ST_SetSRID(ST_GeomFromGeoJSON(CAST(:boundary AS text)), 4326) AS boundary
    )
    SELECT h.hospital_id, h.hospital_name, h.hospital_name_ar, h.address,
           l.city, l.area, h.verification_status, d.source_name, d.source_url,
           specialty.speciality_name AS matching_speciality,
           CASE WHEN request.origin IS NOT NULL THEN ST_Distance(h.geo_location, request.origin) / 1000 END
               AS straight_line_distance_km,
           insurance.evidence AS coverage
    FROM public.hospitals h
    JOIN public.locations l USING (location_id)
    JOIN public.data_sources d ON h.source_id = d.source_id
    CROSS JOIN request
    LEFT JOIN LATERAL (
        SELECT s.speciality_name FROM public.hospital_specialities hs
        JOIN public.specialities s USING (speciality_id)
        WHERE hs.hospital_id = h.hospital_id AND hs.source_id = d.source_id
          AND s.speciality_id = CAST(:speciality_id AS bigint)
          AND hs.is_available IS TRUE AND s.is_active AND hs.verification_status <> 'verified'
          AND hs.last_verified_at IS NULL
    ) specialty ON TRUE
    LEFT JOIN LATERAL (
        SELECT jsonb_build_object(
            'provider', provider.provider_name, 'plan', plan.plan_name, 'network', plan.network_name,
            'status', c.coverage_status, 'preauthorization_required', c.preauthorization_required,
            'coverage_notes', c.coverage_notes, 'exclusions', c.exclusions,
            'effective_from', c.effective_from, 'effective_until', c.effective_until,
            'inpatient_covered', c.inpatient_covered, 'outpatient_covered', c.outpatient_covered,
            'emergency_covered', c.emergency_covered, 'verification_status', c.verification_status
        ) AS evidence
        FROM public.hospital_insurance c
        JOIN public.insurance_plans plan USING (plan_id)
        JOIN public.insurance_providers provider USING (provider_id)
        WHERE c.hospital_id = h.hospital_id
          AND plan.plan_id = CAST(:plan_id AS bigint)
          AND provider.provider_id = CAST(:provider_id AS bigint)
          AND plan.network_name IS NOT DISTINCT FROM CAST(:network AS text)
          AND c.source_id = d.source_id AND plan.source_id = d.source_id AND provider.source_id = d.source_id
          AND plan.is_active AND provider.is_active
          AND plan.last_verified_at IS NULL AND provider.last_verified_at IS NULL
          AND c.verification_status <> 'verified' AND c.last_verified_at IS NULL
          AND c.coverage_status IN ('accepted', 'conditional')
          AND (c.effective_from IS NULL OR c.effective_from <= request.check_date)
          AND (c.effective_until IS NULL OR c.effective_until >= request.check_date)
          AND (CAST(:service AS text) IS NULL OR CASE CAST(:service AS text)
                WHEN 'inpatient' THEN c.inpatient_covered
                WHEN 'outpatient' THEN c.outpatient_covered
                WHEN 'emergency' THEN c.emergency_covered END IS TRUE)
          AND (NOT :no_preauthorization OR c.preauthorization_required IS FALSE)
    ) insurance ON TRUE
    WHERE d.source_url = :source AND d.last_verified_at IS NULL
      AND (CAST(:hospital_id AS bigint) IS NULL OR h.hospital_id = CAST(:hospital_id AS bigint))
      AND h.is_active AND h.verification_status <> 'verified' AND h.last_verified_at IS NULL
      AND (CAST(:city AS text) IS NULL OR l.city = :city)
      AND (CAST(:area_id AS bigint) IS NULL OR l.location_id = CAST(:area_id AS bigint))
      AND (CAST(:speciality_id AS bigint) IS NULL OR specialty.speciality_name IS NOT NULL)
      AND (CAST(:plan_id AS bigint) IS NULL OR insurance.evidence IS NOT NULL)
      AND (NOT :require_distance OR h.geo_location IS NOT NULL)
      AND (request.boundary IS NULL OR (ST_GeometryType(request.boundary) IN ('ST_Polygon', 'ST_MultiPolygon')
           AND NOT ST_IsEmpty(request.boundary) AND ST_IsValid(request.boundary)
           AND ST_Covers(request.boundary, CAST(h.geo_location AS geometry))))
      AND (CAST(:radius_m AS double precision) IS NULL OR
           ST_DWithin(h.geo_location, request.origin, CAST(:radius_m AS double precision)))
    ORDER BY h.hospital_id
""")


def eligibility_params(*, boundary=None, hospital_id=None, latitude=None, longitude=None,
                       radius_m=None, as_of=None, city=None, area_id=None, speciality_id=None,
                       plan_id=None, provider_id=None, network=None, service=None,
                       no_preauthorization=False, require_distance=False):
    return {
        "boundary": json.dumps(boundary) if boundary is not None else None,
        "hospital_id": hospital_id, "latitude": latitude, "longitude": longitude,
        "radius_m": radius_m, "as_of": as_of, "source": SYNTHETIC_SOURCE_URL,
        "city": city, "area_id": area_id, "speciality_id": speciality_id,
        "plan_id": plan_id, "provider_id": provider_id, "network": network, "service": service,
        "no_preauthorization": no_preauthorization, "require_distance": require_distance,
    }


def eligible_hospitals(conn, database, chosen, state, options, *, hospital_id=None):
    guard(conn, database)
    if state.pending:
        raise ValueError("Resolve all mandatory constraints before searching.")
    plan = chosen.get("plan")
    if (any(kind in chosen for kind in ("provider", "network")) or state.coverage_service
            or state.no_preauthorization) and plan is None:
        raise ValueError("Resolve the exact insurance plan before searching.")
    if (state.radius_km is not None or state.ranking_mode == "nearest") and state.coordinates is None:
        raise ValueError("A resolved geographic origin is required for this search.")
    if state.boundary_reference and (
        not state.boundary_reference.boundary or state.boundary_reference.status != "independently_verified"
    ):
        raise ValueError("A hard geographic boundary requires independently reviewed geometry.")
    coords = state.coordinates
    params = eligibility_params(
        boundary=state.boundary_reference.boundary if state.boundary_reference else None,
        hospital_id=hospital_id,
        latitude=coords.latitude if coords else None, longitude=coords.longitude if coords else None,
        radius_m=state.radius_km * 1000 if state.radius_km is not None else None,
        as_of=options.as_of,
        city=chosen["city"].name if "city" in chosen else None,
        area_id=chosen["area"].key if "area" in chosen else None,
        speciality_id=chosen["speciality"].key if "speciality" in chosen else None,
        plan_id=plan.key if plan else None, provider_id=plan.provider if plan else None,
        network=plan.network if plan else None, service=state.coverage_service,
        no_preauthorization=state.no_preauthorization, require_distance=state.ranking_mode == "nearest",
    )
    return [dict(row) for row in conn.execute(ELIGIBILITY_SQL, params).mappings()]

