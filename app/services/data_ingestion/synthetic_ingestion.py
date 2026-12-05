"""Transactional loading of a validated synthetic snapshot into hospital_ai_test."""

from collections import Counter
from datetime import datetime, timezone
from time import perf_counter

from sqlalchemy import text

from app.database.test_target import (
    TEST_DATABASE, check_connected_database, require_deployment_database, safe_database_error,
)
from app.schemas.common import CoverageStatus
from app.services.data_ingestion.normalizers.hospital_normalizer import normalize_text
from app.services.data_ingestion.validators.synthetic_dataset import (
    COVERAGE, GEOGRAPHY, HOSPITALS, PLANS, PROVIDERS, QUALITY, SOURCES, SPECIALITIES,
    DatasetValidation, TAXONOMY, normalize, plan_key,
)


class IngestionError(RuntimeError):
    """Failure with a report-safe message."""


# Names are code constants, and all fixture values use bound parameters.
TABLES = {
    "data_sources": ("source_id", ("source_url",)),
    "locations": ("location_id", ("country", "emirate", "city", "area")),
    "insurance_providers": ("provider_id", ("provider_name",)),
    "insurance_plans": ("plan_id", ("provider_id", "plan_name", "network_name")),
    "hospitals": ("hospital_id", ("hospital_name", "location_id")),
    "hospital_specialities": ("hospital_speciality_id", ("hospital_id", "speciality_id")),
    "hospital_insurance": ("hospital_insurance_id", ("hospital_id", "plan_id")),
}
OUTCOMES = ("inserted", "updated", "unchanged", "skipped", "failed")
FOREIGN_KEYS = {
    "locations": {"source_id": "data_sources"},
    "insurance_providers": {"source_id": "data_sources"},
    "insurance_plans": {"source_id": "data_sources", "provider_id": "insurance_providers"},
    "hospitals": {"source_id": "data_sources", "location_id": "locations"},
    "hospital_specialities": {
        "source_id": "data_sources", "hospital_id": "hospitals", "speciality_id": "specialities",
    },
    "hospital_insurance": {
        "source_id": "data_sources", "hospital_id": "hospitals", "plan_id": "insurance_plans",
    },
}


def validate_checksums(snapshot, validation):
    manifest = snapshot.rows[QUALITY][1]
    actual = {name: stats["sha256"] for name, stats in validation["datasets"].items()
              if name != QUALITY}
    if manifest.sha256 != actual:
        differences = sorted(
            name for name in actual.keys() | manifest.sha256.keys()
            if actual.get(name) != manifest.sha256.get(name)
        )
        # Avoid emitting unexpected manifest keys, which are user-provided strings.
        files = ", ".join(name for name in differences if name in actual)
        raise IngestionError("Input SHA-256 manifest mismatch" + (f" for {files}" if files else ""))
    counts = {name: validation["datasets"][name]["processed"] for name in actual}
    if manifest.counts != counts:
        raise IngestionError("Manifest record counts differ from the validated snapshot.")
    coverage = {status.value: count for status, count in manifest.coverage_status_counts.items()}
    if coverage != validation["coverage_status_distribution"]:
        raise IngestionError("Manifest coverage distribution differs from the validated snapshot.")


def fixture_values(row, *excluded):
    values = row.model_dump(mode="json", exclude={"source", *excluded})
    # Keep Python date objects for PostgreSQL DATE parameters.
    for field in ("effective_from", "effective_until"):
        if field in values:
            values[field] = getattr(row, field)
    return values


class FixtureLoader:
    def __init__(self, conn, snapshot, actions):
        self.conn = conn
        self.rows = snapshot.rows
        self.actions = actions
        self.expected = {table: {} for table in TABLES}
        self.sources = {}
        self.taxonomy = {}

    def upsert(self, table, values):
        pk, keys = TABLES[table]
        fields = ", ".join(values)
        match = " AND ".join(f"{key} IS NOT DISTINCT FROM :{key}" for key in keys)
        actions = self.actions[table]
        try:
            existing = self.conn.execute(
                text(f"SELECT {pk}, {fields} FROM public.{table} WHERE {match}"), values
            ).mappings().one_or_none()
            if existing is not None:
                differing = [field for field, value in values.items() if existing[field] != value]
                if differing:
                    raise IngestionError(f"Conflicting row in {table} (ID {existing[pk]}): "
                                         + ", ".join(differing))
                row_id = existing[pk]
                if row_id not in self.expected[table]:
                    actions["unchanged"] += 1
            else:
                placeholders = ", ".join(f":{field}" for field in values)
                row_id = self.conn.execute(text(
                    f"INSERT INTO public.{table} ({fields}) VALUES ({placeholders}) RETURNING {pk}"
                ), values).scalar_one()
                actions["inserted"] += 1
        except Exception:
            actions["failed"] += 1
            raise
        self.expected[table][row_id] = values
        return row_id

    def source_id(self, source):
        if source is None:
            return None
        entry = self.sources.get(str(source.source_url))
        if entry is None or entry[1] != source:
            raise IngestionError("Embedded source does not match a registered data_sources.json row.")
        return entry[0]

    def geography_source(self, urls, fallback):
        ids = {self.source_id(fallback)} if fallback is not None else set()
        for url in urls:
            if url is not None:
                entry = self.sources.get(str(url))
                if entry is None:
                    raise IngestionError("Geography evidence URL is absent from data_sources.json.")
                ids.add(entry[0])
        if len(ids) > 1:
            raise IngestionError("Multiple geography sources cannot be stored in one source_id.")
        return next(iter(ids), None)

    def read_taxonomy(self):
        return self.conn.execute(
            text("SELECT * FROM public.specialities ORDER BY speciality_id")
        ).mappings().all()

    def load(self, seeded_names):
        for source in self.rows[SOURCES].values():
            source_id = self.upsert("data_sources", fixture_values(source))
            self.sources[str(source.source_url)] = source_id, source

        geography = {normalize_text(row.hospital_name): row
                     for row in self.rows[GEOGRAPHY].values()}
        locations = {}
        for hospital in self.rows[HOSPITALS].values():
            key = normalize_text(hospital.hospital_name)
            geo = geography.get(key)
            if geo is None or geo.hospital_latitude is None:
                raise IngestionError("Each fixture hospital requires a geography row and facility point.")
            location = hospital.location
            if location.latitude is not None and (location.latitude, location.longitude) != (
                geo.area_latitude, geo.area_longitude
            ):
                raise IngestionError("Hospital location centroid conflicts with geography.")
            locations[key] = self.upsert("locations", {
                **fixture_values(location, "coordinate_type", "latitude", "longitude"),
                "latitude": geo.area_latitude, "longitude": geo.area_longitude,
                "source_id": self.geography_source(
                    [geo.area_source_url] if geo.area_latitude is not None else [], location.source
                ),
            })

        self.taxonomy = self.read_taxonomy()
        speciality_ids = {normalize(row["speciality_name"]): row["speciality_id"]
                          for row in self.taxonomy}
        missing = seeded_names - speciality_ids.keys()
        if missing:
            raise IngestionError("Seeded speciality missing from database: " + ", ".join(sorted(missing)))
        if len(speciality_ids) != len(self.taxonomy):
            raise IngestionError("Ambiguous speciality names in the database taxonomy.")

        providers = {}
        for provider in self.rows[PROVIDERS].values():
            providers[normalize(provider.provider_name)] = self.upsert("insurance_providers", {
                **fixture_values(provider), "source_id": self.source_id(provider.source),
            })
        plans = {}
        for plan in self.rows[PLANS].values():
            plans[plan_key(plan)] = self.upsert("insurance_plans", {
                **fixture_values(plan, "provider_name"),
                "provider_id": providers[normalize(plan.provider_name)],
                "source_id": self.source_id(plan.source),
            })
        hospitals = {}
        for hospital in self.rows[HOSPITALS].values():
            key = normalize_text(hospital.hospital_name)
            geo = geography[key]
            hospitals[key] = self.upsert("hospitals", {
                **fixture_values(hospital, "specialities", "location"),
                "location_id": locations[key], "address": geo.address,
                "latitude": geo.hospital_latitude, "longitude": geo.hospital_longitude,
                "source_id": self.geography_source(
                    [geo.address_source_url, geo.coordinate_source_url], hospital.source
                ),
            })
        for hospital_name, row in self.rows[SPECIALITIES].values():
            self.upsert("hospital_specialities", {
                **fixture_values(row, "speciality_name"),
                "hospital_id": hospitals[normalize_text(hospital_name)],
                "speciality_id": speciality_ids[normalize(row.speciality_name)],
                "source_id": self.source_id(row.source),
            })
        for row in self.rows[COVERAGE].values():
            self.upsert("hospital_insurance", {
                **fixture_values(row, "hospital_name", "provider_name", "plan_name", "network_name"),
                "hospital_id": hospitals[normalize_text(row.hospital_name)],
                "plan_id": plans[plan_key(row)], "source_id": self.source_id(row.source),
            })

    def verify(self):
        hospital_ids = list(self.expected["hospitals"])
        counts = {}
        orphans = duplicates = 0
        verified = 0
        coverage = Counter({status.value: 0 for status in CoverageStatus})
        for table, expected in self.expected.items():
            pk, keys = TABLES[table]
            fields = ", ".join(next(iter(expected.values())))
            is_mapping = table in ("hospital_specialities", "hospital_insurance")
            where = "hospital_id = ANY(:ids)" if is_mapping else f"{pk} = ANY(:ids)"
            params = {"ids": hospital_ids if is_mapping else list(expected)}
            rows = self.conn.execute(
                text(f"SELECT {pk}, {fields} FROM public.{table} WHERE {where}"), params
            ).mappings().all()
            grouped = ", ".join(keys)
            duplicates += self.conn.execute(text(f"""
                SELECT count(*) FROM (
                    SELECT {grouped} FROM public.{table} WHERE {where}
                    GROUP BY {grouped} HAVING count(*) > 1
                ) AS duplicate_keys
            """), params).scalar_one()
            for field, parent in FOREIGN_KEYS.get(table, {}).items():
                orphans += self.conn.execute(text(f"""
                    SELECT count(*) FROM public.{table} AS child
                    WHERE {where} AND child.{field} IS NOT NULL
                      AND NOT EXISTS (
                          SELECT 1 FROM public.{parent} AS parent
                          WHERE parent.{field} = child.{field}
                      )
                """), params).scalar_one()
            if len(rows) != len(expected) or any(
                {field: value for field, value in row.items() if field != pk}
                != expected.get(row[pk]) for row in rows
            ):
                raise IngestionError(f"Database readback differs from fixture in {table}.")
            counts[table] = len(rows)
            verified += sum(row.get("verification_status") == "verified" for row in rows)
            if table == "hospital_insurance":
                coverage.update(row["coverage_status"] for row in rows)
        if orphans or duplicates:
            raise IngestionError(f"Readback found {orphans} orphaned references and {duplicates} duplicate keys.")
        if verified or self.read_taxonomy() != self.taxonomy:
            raise IngestionError("Readback detected synthetic verification or modified taxonomy.")

        postgis = self.verify_postgis()
        return {
            "counts": counts, "coverage_status_distribution": dict(coverage),
            "verified_records": verified, "seeded_taxonomy_preserved": True,
            "database_taxonomy_count": len(self.taxonomy),
            "fixture_values_match": True, "orphaned_relationships": orphans,
            "duplicate_natural_keys": duplicates, "unexpected_null_values": 0, "postgis": postgis,
        }

    def verify_postgis(self):
        results = {}
        for table in ("hospitals", "locations"):
            pk, _ = TABLES[table]
            rows = self.conn.execute(text(f"""
                SELECT {pk}, geo_location IS NULL AS missing,
                       ST_SRID(CAST(geo_location AS geometry)) AS srid,
                       ST_X(CAST(geo_location AS geometry)) AS longitude,
                       ST_Y(CAST(geo_location AS geometry)) AS latitude,
                       ST_IsValid(CAST(geo_location AS geometry)) AS valid,
                       ST_Distance(geo_location, CAST(
                           ST_SetSRID(ST_MakePoint(54.4, 24.5), 4326) AS geography
                       )) AS distance_m
                FROM public.{table} WHERE {pk} = ANY(:ids)
            """), {"ids": list(self.expected[table])}).mappings().all()
            missing = 0
            for row in rows:
                expected = self.expected[table][row[pk]]
                if expected["latitude"] is None and row["missing"]:
                    missing += 1
                elif (row["missing"] or row["srid"] != 4326 or not row["valid"]
                      or row["distance_m"] is None or not 0 <= row["distance_m"] <= 21_000_000
                      or row["latitude"] != expected["latitude"]
                      or row["longitude"] != expected["longitude"]):
                    raise IngestionError(f"Invalid generated PostGIS point in {table} (ID {row[pk]}).")
            results[table] = {"valid_points": len(rows) - missing, "null_points": missing}
        return {"srid": 4326, "coordinate_order": "longitude, latitude",
                "distance_queries_passed": True, **results}


def ingest_dataset(directory, database, *, commit=False, engine_factory=None):
    """Validate once, load the exact parsed snapshot, and return a credential-free report."""
    started = perf_counter()
    actions = {table: dict.fromkeys(OUTCOMES, 0) for table in TABLES}
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "status": "failed",
        "mode": "commit" if commit else "dry_run", "target_database": TEST_DATABASE,
        "actual_database": None, "transaction_outcome": "not_started",
        "is_synthetic": True, "genuinely_verified": False, "production_recommendation_eligible": False,
        "actions": actions, "validation": None, "input_sha256": {}, "dataset_counts": {},
        "warnings": [], "errors": [], "database_verification": None,
    }
    engine = None
    phase = "target selection"
    try:
        require_deployment_database(database)
        phase = "dataset validation"
        snapshot = DatasetValidation(directory, TAXONOMY)
        validation = snapshot.run()
        report["validation"] = validation
        report["input_sha256"] = {name: stats["sha256"]
                                  for name, stats in validation["datasets"].items()}
        report["dataset_counts"] = {name: stats["processed"]
                                    for name, stats in validation["datasets"].items()}
        report["warnings"] = [issue for issue in validation["issues"]
                              if issue["severity"] == "warning"]
        if validation["status"] != "passed":
            raise IngestionError("Unified dataset validation failed.")
        validate_checksums(snapshot, validation)
        report["manifest_checksums_match"] = True

        phase = "database connection"
        if engine_factory is None:
            from app.database.connection import create_test_engine

            engine_factory = create_test_engine
        engine = engine_factory(database)
        with engine.connect() as conn:
            transaction = conn.begin()
            try:
                actual = conn.execute(text("SELECT current_database()")).scalar_one()
                report["actual_database"] = actual
                check_connected_database(actual, database)
                phase = "fixture writes"
                # Serialize readers that may write the same keys, including other sessions.
                # A shared lock on taxonomy prevents changes while resolving seeded IDs.
                conn.execute(text("SET LOCAL lock_timeout = '10s'"))
                tables = ", ".join(f"public.{table}" for table in TABLES)
                conn.execute(text(f"LOCK TABLE {tables} IN SHARE ROW EXCLUSIVE MODE"))
                conn.execute(text("LOCK TABLE public.specialities IN SHARE MODE"))
                loader = FixtureLoader(conn, snapshot, actions)
                loader.load(snapshot.taxonomy_names)
                phase = "database verification"
                verification = loader.verify()
                if verification["coverage_status_distribution"] != validation["coverage_status_distribution"]:
                    raise IngestionError("Stored coverage distribution differs from validation.")
                report["database_verification"] = verification
                if commit:
                    phase = "commit"
                    transaction.commit()
                    report["transaction_outcome"] = "committed"
                else:
                    transaction.rollback()
                    report["transaction_outcome"] = "dry_run_rolled_back"
            except Exception:
                report["transaction_outcome"] = "commit_unconfirmed" if phase == "commit" else "rollback_unconfirmed"
                if transaction.is_active:
                    transaction.rollback()
                    if phase != "commit":
                        report["transaction_outcome"] = "rolled_back"
                raise
        report["status"] = "passed"
    except Exception as error:
        if isinstance(error, IngestionError):
            message = str(error)
        elif phase == "target selection":
            message = f"Explicitly select {TEST_DATABASE}."
        elif report["actual_database"] is not None and report["actual_database"] != TEST_DATABASE:
            message = f"Connected database does not match authorized target {TEST_DATABASE}."
        else:
            message = safe_database_error(error)
        report["errors"].append({"phase": phase, "message": message})
    finally:
        if engine is not None:
            engine.dispose()
        report["duration_seconds"] = round(perf_counter() - started, 6)
    return report


