"""Offline validation for the synthetic hospital dataset."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from app.schemas.common import CoverageStatus, IngestionBaseModel, Name255
from app.schemas.data_source import DataSourceSchema
from app.schemas.geography import HospitalGeographySchema
from app.schemas.hospital import HospitalSchema
from app.schemas.insurance import (
    HospitalInsuranceSchema,
    InsurancePlanSchema,
    InsuranceProviderSchema,
)
from app.schemas.speciality import HospitalSpecialitySchema
from app.services.data_ingestion.normalizers.hospital_normalizer import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parents[4]
TAXONOMY = PROJECT_ROOT / "sql/migrations/007_seed_data.sql"
HOSPITALS = "hospitals.json"
GEOGRAPHY = "hospital_geography.json"
SPECIALITIES = "hospital_specialities.json"
PROVIDERS = "insurance_providers.json"
PLANS = "insurance_plans.json"
COVERAGE = "hospital_insurance.json"
SOURCES = "data_sources.json"
QUALITY = "data_quality_report.json"


class QualityManifest(IngestionBaseModel):
    is_synthetic: bool
    recommendation_eligible: bool
    database_ingestion_approved: bool
    counts: dict[str, int]
    coverage_status_counts: dict[CoverageStatus, int]
    region_counts: dict[str, int]
    checks: list[str]
    limitations: list[str]
    sha256: dict[str, str]


MODELS = {
    HOSPITALS: HospitalSchema,
    GEOGRAPHY: HospitalGeographySchema,
    SPECIALITIES: HospitalSpecialitySchema,
    PROVIDERS: InsuranceProviderSchema,
    PLANS: InsurancePlanSchema,
    COVERAGE: HospitalInsuranceSchema,
    SOURCES: DataSourceSchema,
    QUALITY: QualityManifest,
}
HOSPITAL_NAME = TypeAdapter(Name255)


def normalize(value):
    return " ".join(value.casefold().split()) if value is not None else None


def plan_key(row):
    return tuple(normalize(value) for value in (
        row.provider_name, row.plan_name, row.network_name
    ))


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key {key!r}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def verification_claims(value, path=""):
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else key
            is_verified = (
                key == "verification_status"
                and isinstance(child, str)
                and normalize(child) == "verified"
            )
            has_timestamp = key == "last_verified_at" and child is not None
            if is_verified or has_timestamp:
                yield child_path
            yield from verification_claims(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value, 1):
            yield from verification_claims(child, f"{path}[{index}]")


class DatasetValidation:
    def __init__(self, directory, taxonomy_path):
        self.directory = directory
        self.taxonomy_path = taxonomy_path
        self.rows = {name: {} for name in MODELS}
        self.files = {name: {"processed": 0, "sha256": None} for name in MODELS}
        self.issues = []
        self.coverage = Counter({status.value: 0 for status in CoverageStatus})
        self.taxonomy_sha256 = None

    def issue(self, dataset, record, category, message, severity="error"):
        self.issues.append(dict(dataset=dataset, record=record, category=category,
                                message=message, severity=severity))

    def read_dataset(self, name, model):
        try:
            raw = (self.directory / name).read_bytes()
            self.files[name]["sha256"] = hashlib.sha256(raw).hexdigest()
            content = raw.decode("utf-8-sig")
            if not content.strip():
                raise ValueError("Empty file")
            payload = json.loads(content, object_pairs_hook=unique_object,
                                 parse_constant=reject_constant)
            if name == QUALITY:
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
                payload = [payload]
            if not isinstance(payload, list) or not payload:
                raise ValueError("Expected a non-empty JSON array")
        except (OSError, ValueError, RecursionError) as error:
            self.issue(name, None, "file", str(error))
            return

        self.files[name]["processed"] = len(payload)
        for number, record in enumerate(payload, 1):
            if not isinstance(record, dict):
                self.issue(name, number, "schema", "Expected a JSON object")
                continue
            for field in verification_claims(record):
                self.issue(name, number, "synthetic_verification",
                           f"Synthetic record claims verification at {field}")
            try:
                if name == SPECIALITIES:
                    data = record.copy()
                    hospital = HOSPITAL_NAME.validate_python(data.pop("hospital_name", None))
                    row = hospital, model.model_validate(data)
                else:
                    row = model.model_validate(record)
            except ValidationError as error:
                for detail in error.errors(include_input=False, include_context=False,
                                           include_url=False):
                    field = ".".join(map(str, detail["loc"])) or "record"
                    self.issue(name, number, "schema", f"{field}: {detail['msg']}")
                continue
            self.rows[name][number] = row

    def read_taxonomy(self):
        try:
            raw = self.taxonomy_path.read_bytes()
            self.taxonomy_sha256 = hashlib.sha256(raw).hexdigest()
            sql = raw.decode("utf-8-sig")
            # The seed migration stores one speciality tuple per opening line.
            insert = re.search(
                r"INSERT INTO specialities\s*\(.*?\)\s*VALUES\b(.*?)\bON CONFLICT",
                sql, re.IGNORECASE | re.DOTALL,
            )
            values = insert.group(1) if insert else ""
            names = re.findall(r"^\([ \t]*\r?\n\s*'((?:[^']|'')+)'\s*,",
                               values, re.MULTILINE)
            taxonomy = {normalize(name.replace("''", "'")) for name in names}
            if not taxonomy or len(taxonomy) != len(names) or len(names) != len(
                re.findall(r"^\(", values, re.MULTILINE)
            ):
                raise ValueError("Could not read unique speciality names from the seed INSERT")
            return taxonomy
        except (OSError, ValueError) as error:
            self.issue(self.taxonomy_path.name, None, "file", str(error))
            return None

    def index(self, dataset, identity):
        indexed = defaultdict(list)
        for number, row in self.rows[dataset].items():
            indexed[identity(row)].append(number)
        for key, numbers in indexed.items():
            if len(numbers) > 1:
                for number in numbers:
                    self.issue(dataset, number, "duplicate",
                               f"Identity {key!r} occurs in rows {numbers}")
        return indexed

    def resolve(self, dataset, number, target, index, key):
        candidates = index.get(key, [])
        if len(candidates) == 1:
            return self.rows[target][candidates[0]]
        reason = "Ambiguous" if candidates else "Missing"
        self.issue(dataset, number, "referential_integrity",
                   f"{reason} reference to {target} identity {key!r}")
        return None

    def check_geography(self, hospitals):
        for number, row in self.rows[GEOGRAPHY].items():
            if row.area_latitude is None:
                self.issue(GEOGRAPHY, number, "missing_area_centroid",
                           f"No area centroid for {row.hospital_name}", "warning")
            hospital = self.resolve(GEOGRAPHY, number, HOSPITALS, hospitals,
                                    normalize_text(row.hospital_name))
            if hospital is None:
                continue
            if (hospital.latitude, hospital.longitude) != (
                row.hospital_latitude, row.hospital_longitude
            ):
                self.issue(GEOGRAPHY, number, "consistency",
                           f"Hospital coordinates differ for {row.hospital_name}")
            for field in ("country", "emirate", "city", "area", "address"):
                source = hospital if field == "address" else hospital.location
                if normalize(getattr(source, field)) != normalize(getattr(row, field)):
                    self.issue(GEOGRAPHY, number, "consistency",
                               f"{field} differs for {row.hospital_name}")

    def check_specialities(self, hospitals, taxonomy):
        standalone = defaultdict(dict)
        for number, (hospital, row) in self.rows[SPECIALITIES].items():
            key = normalize_text(hospital)
            resolved = self.resolve(SPECIALITIES, number, HOSPITALS, hospitals, key)
            name = normalize(row.speciality_name)
            self.check_speciality_name(SPECIALITIES, number, row, taxonomy)
            if resolved is not None:
                standalone[key].setdefault(name, []).append((number, row))

        for number, hospital in self.rows[HOSPITALS].items():
            hospital_key = normalize_text(hospital.hospital_name)
            counts = Counter(normalize(row.speciality_name) for row in hospital.specialities)
            for name, count in counts.items():
                if count > 1:
                    self.issue(HOSPITALS, number, "duplicate",
                               f"Nested speciality {name!r} occurs {count} times")
            for row in hospital.specialities:
                self.check_speciality_name(HOSPITALS, number, row, taxonomy)
            if len(hospitals[hospital_key]) != 1:
                continue
            nested = {normalize(row.speciality_name): row for row in hospital.specialities}
            mappings = standalone[hospital_key]
            for name in sorted(nested.keys() - mappings.keys()):
                self.issue(HOSPITALS, number, "consistency",
                           f"Nested speciality {name!r} has no standalone mapping")
            for name, entries in mappings.items():
                for mapping_number, row in entries:
                    if name not in nested:
                        self.issue(SPECIALITIES, mapping_number, "consistency",
                                   f"Standalone speciality {name!r} is missing from hospital")
                    elif counts[name] == 1:
                        left = nested[name].model_dump(exclude={"speciality_name"})
                        right = row.model_dump(exclude={"speciality_name"})
                        fields = ", ".join(field for field in left if left[field] != right[field])
                        if fields:
                            self.issue(SPECIALITIES, mapping_number, "consistency",
                                       f"Nested speciality {name!r} differs in {fields}")

    def check_speciality_name(self, dataset, number, row, taxonomy):
        if taxonomy is not None and normalize(row.speciality_name) not in taxonomy:
            self.issue(dataset, number, "referential_integrity",
                       f"Speciality {row.speciality_name!r} is absent from the seeded taxonomy")

    def check_insurance(self, hospitals, providers, plans):
        for number, row in self.rows[PLANS].items():
            self.resolve(PLANS, number, PROVIDERS, providers, normalize(row.provider_name))
        for number, row in self.rows[COVERAGE].items():
            self.resolve(COVERAGE, number, HOSPITALS, hospitals, normalize_text(row.hospital_name))
            self.resolve(COVERAGE, number, PROVIDERS, providers, normalize(row.provider_name))
            self.resolve(COVERAGE, number, PLANS, plans, plan_key(row))
            status = row.coverage_status
            self.coverage[status.value] += 1
            covered = (row.inpatient_covered, row.outpatient_covered, row.emergency_covered)
            if status == CoverageStatus.NOT_ACCEPTED and (
                any(covered) or row.direct_billing_available is True
            ):
                self.issue(COVERAGE, number, "consistency",
                           "Not accepted conflicts with positive coverage or direct billing")
            if status == CoverageStatus.UNKNOWN and any(
                flag is not None for flag in (
                    *covered, row.direct_billing_available, row.preauthorization_required
                )
            ):
                self.issue(COVERAGE, number, "consistency",
                           "Unknown coverage must leave coverage flags unspecified")
            if status == CoverageStatus.ACCEPTED and all(flag is False for flag in covered):
                self.issue(COVERAGE, number, "consistency",
                           "Accepted coverage conflicts with all services being excluded")

    def run(self):
        for name, model in MODELS.items():
            self.read_dataset(name, model)
        taxonomy = self.read_taxonomy()
        self.taxonomy_names = frozenset(taxonomy or ())
        hospitals = self.index(HOSPITALS, lambda row: normalize_text(row.hospital_name))
        providers = self.index(PROVIDERS, lambda row: normalize(row.provider_name))
        plans = self.index(PLANS, plan_key)
        self.index(GEOGRAPHY, lambda row: normalize_text(row.hospital_name))
        self.index(SPECIALITIES, lambda row: (normalize_text(row[0]), normalize(row[1].speciality_name)))
        self.index(COVERAGE, lambda row: (normalize_text(row.hospital_name), *plan_key(row)))
        self.index(SOURCES, lambda row: str(row.source_url))

        self.check_geography(hospitals)
        self.check_specialities(hospitals, taxonomy)
        self.check_insurance(hospitals, providers, plans)
        manifest = self.rows[QUALITY].get(1)
        if manifest and (not manifest.is_synthetic or manifest.recommendation_eligible
                         or manifest.database_ingestion_approved):
            self.issue(QUALITY, 1, "synthetic_verification",
                       "Manifest must identify synthetic data and disable recommendation and ingestion")

        errors = [item for item in self.issues if item["severity"] == "error"]
        for name, stats in self.files.items():
            invalid = {item["record"] for item in errors
                       if item["dataset"] == name and item["record"] is not None}
            duplicates = {item["record"] for item in errors
                          if item["dataset"] == name and item["category"] == "duplicate"}
            stats.update(valid=stats["processed"] - len(invalid), invalid=len(invalid),
                         duplicate_records=len(duplicates), schema_valid=len(self.rows[name]))
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": "failed" if errors else "passed",
            "is_synthetic": True,
            "genuinely_verified": False,
            "production_recommendation_eligible": False,
            "datasets": self.files,
            "taxonomy": {"path": str(self.taxonomy_path), "sha256": self.taxonomy_sha256,
                         "speciality_count": len(taxonomy) if taxonomy is not None else None},
            "coverage_status_distribution": dict(self.coverage),
            "error_counts": dict(Counter(item["category"] for item in errors)),
            "warning_count": len(self.issues) - len(errors),
            "issues": self.issues,
        }


def validate_dataset(directory: Path, taxonomy_path: Path = TAXONOMY) -> dict:
    return DatasetValidation(directory, taxonomy_path).run()

