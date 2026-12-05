"""Deterministic hospital passages assembled exclusively from database fields."""

import hashlib
import re
import unicodedata
from dataclasses import dataclass

from sqlalchemy import text

from app.services.hospital_finder.embedding_model import EmbeddingError


BUILDER_VERSION = "hospital-profile-v1"
SYNTHETIC_SOURCE_URL = "https://example.invalid/synthetic-hospital-dataset"
LANGUAGE_KEY = "mul"
ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")


@dataclass(frozen=True)
class HospitalDocument:
    hospital_id: int | str
    source_id: int | str
    hospital_name: str
    identity: str
    sections: tuple[str, ...]


@dataclass(frozen=True)
class HospitalChunk:
    document: HospitalDocument
    index: int
    content: str
    content_hash: str
    tokens: int
    languages: tuple[str, ...]


def clean(value):
    return " ".join(unicodedata.normalize("NFC", value).split()) if value else ""


def labeled(name, value):
    return f"{name}: {clean(value)}" if clean(value) else ""


def build_document(hospital, specialities):
    name = clean(hospital["hospital_name"])
    identity = "\n".join(filter(None, (
        labeled("Hospital", name), labeled("Arabic name", hospital.get("hospital_name_ar")),
    )))
    sections = [
        labeled("Type", hospital.get("hospital_type")),
        labeled("City", hospital.get("city")),
        labeled("Area", hospital.get("area")),
        labeled("Description", hospital.get("description")),
    ]
    emergency = hospital.get("emergency_available")
    if emergency is not None:
        sections.append(f"Emergency availability: {'yes' if emergency else 'no'}")
    for speciality in sorted(specialities, key=lambda item: clean(item["speciality_name"]).casefold()):
        aliases = sorted({clean(alias) for alias in speciality.get("aliases", ()) if clean(alias)},
                         key=lambda alias: (alias.casefold(), alias))
        clinical = [
            labeled("Speciality", speciality["speciality_name"]),
            labeled("Arabic speciality", speciality.get("speciality_name_ar")),
            labeled("Aliases", ", ".join(aliases)),
            labeled("Department", speciality.get("department_name")),
            labeled("Department description", speciality.get("description")),
        ]
        sections.append(" | ".join(filter(None, clinical)))
    return HospitalDocument(hospital["hospital_id"], hospital["source_id"], name, identity,
                            tuple(filter(None, sections)))


def source_documents(conn):
    hospitals = conn.execute(text("""
        SELECT h.hospital_id, h.source_id, h.hospital_name, h.hospital_name_ar,
               h.hospital_type, h.description, h.emergency_available, l.city, l.area
        FROM public.hospitals h
        JOIN public.locations l USING (location_id)
        JOIN public.data_sources d ON d.source_id = h.source_id
        WHERE d.source_url = :source AND h.verification_status <> 'verified'
          AND h.last_verified_at IS NULL AND d.last_verified_at IS NULL AND h.is_active
        ORDER BY h.hospital_id
    """), {"source": SYNTHETIC_SOURCE_URL}).mappings().all()
    if not hospitals:
        raise EmbeddingError("No active, unverified hospitals from the synthetic source were found.")
    by_hospital = {row["hospital_id"]: [] for row in hospitals}
    specialities = conn.execute(text("""
        SELECT hs.hospital_id, s.speciality_name, s.speciality_name_ar, s.aliases,
               hs.department_name, hs.description
        FROM public.hospital_specialities hs
        JOIN public.specialities s USING (speciality_id)
        JOIN public.data_sources d ON d.source_id = hs.source_id
        WHERE hs.hospital_id = ANY(:ids) AND d.source_url = :source
          AND hs.verification_status <> 'verified' AND hs.last_verified_at IS NULL
          AND d.last_verified_at IS NULL AND s.is_active AND hs.is_available IS TRUE
        ORDER BY hs.hospital_id, s.speciality_name, s.speciality_id
    """), {"ids": list(by_hospital), "source": SYNTHETIC_SOURCE_URL}).mappings()
    for row in specialities:
        by_hospital[row["hospital_id"]].append(row)
    return [build_document(hospital, by_hospital[hospital["hospital_id"]]) for hospital in hospitals]


def section_fragments(section, fits):
    """Split only oversized sections, keeping their heading on continuation fragments."""
    if fits(section):
        yield section
        return
    heading, _, body = section.partition(": ")
    if not body:
        raise EmbeddingError("A document section exceeds the token budget.")
    # Keep the clinical subject on continuation lines, even if the remaining
    # tokens describe aliases or department details.
    lead = section.split(" | ", 1)[0] if heading == "Speciality" else f"{heading}:"
    if heading == "Speciality":
        body = section[len(lead):].removeprefix(" | ")
        if not body or not fits(lead):
            raise EmbeddingError("A speciality name exceeds the chunk token budget.")
    words = body.split()
    fragment = lead
    for word in words:
        candidate = f"{fragment} {word}"
        if fits(candidate):
            fragment = candidate
        else:
            if fragment == lead:
                raise EmbeddingError("A document word exceeds the chunk token budget.")
            yield fragment
            fragment = f"{lead} {word}"
            if not fits(fragment):
                raise EmbeddingError("A document word exceeds the chunk token budget.")
    yield fragment


def chunk_document(document, model):
    head = document.identity

    def fits(section):
        return model.token_count(f"{head}\n{section}") <= model.max_tokens

    if model.token_count(head) > model.max_tokens:
        raise EmbeddingError("Hospital identity exceeds the chunk token budget.")
    parts = []
    current = head
    for section in document.sections:
        for fragment in section_fragments(section, fits):
            candidate = f"{current}\n{fragment}"
            if model.token_count(candidate) > model.max_tokens:
                parts.append(current)
                current = f"{head}\n{fragment}"
            else:
                current = candidate
    parts.append(current)
    return [
        HospitalChunk(document, index, content, hashlib.sha256(content.encode("utf-8")).hexdigest(),
                      model.token_count(content), ("en", "ar") if ARABIC.search(content) else ("en",))
        for index, content in enumerate(parts)
    ]
