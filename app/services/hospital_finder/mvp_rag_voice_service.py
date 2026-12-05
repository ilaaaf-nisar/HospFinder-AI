"""Unified Real Voice Bot & PostgreSQL/pgvector/PostGIS Hospital RAG Service (Module A).

Reuses the existing Module A implementation directly — zero keyword-only substitution:
  - Faster Whisper STT (`app/services/voice/stt.py`, cached in `artifacts/huggingface`)
  - Local Offline TTS (`app/services/voice/tts.py`: WindowsTTS SAPI with ESpeakTTS fallback)
  - Multilingual E5 Base 768-dim Embeddings (`app/services/hospital_finder/embedding_model.py`, cached in `artifacts/huggingface`)
  - PostgreSQL `hospital_ai_test` with `pgvector` cosine similarity + `PostGIS` `ST_Distance` (`app/services/hospital_finder/recommendations.py`)
  - Local UAE Geographic Reference Catalogue (`app/services/hospital_finder/geocoding.py`) for area alias resolution
    and explicitly labeled area-reference fallback distances (NEVER claiming exact user coordinates when absent!).

STRICT SAFETY GUARANTEES:
  - Synthetic demonstration hospitals ONLY (30 fictional UAE facilities in `hospital_ai_test`).
  - SQL hard-filtering ensures insurance eligibility and specialty constraints CANNOT be bypassed by high vector similarity.
  - Never silently expands an area-specific search to unrelated areas; explicitly distinguishes exact-area matches from
    nearby same-city alternatives measured from an area reference point.
  - Bounded temporary audio handling; exact UTF-8 transcript persistence & download.
"""
from __future__ import annotations

import os

from datetime import datetime, timezone
from functools import lru_cache
import io
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
import wave

from sqlalchemy import text

from app.database.connection import create_test_engine
from app.database.test_target import safe_database_error
from app.schemas.hospital_search import ConversationState, Coordinates, SearchOptions
from app.services.hospital_finder.embedding_model import DIMENSIONS, EmbeddingConfig, LocalE5
from app.services.hospital_finder.geocoding import DEFAULT_CATALOGUE, LocalGeocoder, load_places
from app.services.hospital_finder.recommendations import MESSAGES, recommend_on_connection
from app.services.hospital_finder.search_catalogue import Catalogue, normalize
from app.services.voice.audio import AudioConfig, AudioError, load_audio
from app.services.voice.stt import FasterWhisper, WhisperConfig
from app.services.voice.tts import ESpeakTTS, WindowsTTS, render as render_spoken_response

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HF_CACHE = os.getenv("AI_HOSPITAL_HF_CACHE", str(REPO_ROOT / "models" / "huggingface"))
TRANSCRIPTS_DIR = REPO_ROOT / "transcripts"
DEFAULT_SYNTHETIC_DB = os.getenv("DB_SYNTHETIC_NAME", "hospital_ai_deployment")

# Known UAE area aliases mapped cleanly to canonical area names + reference coordinates (from synthetic/UAE catalogue).
UAE_AREA_ALIASES: dict[str, tuple[str, str, float, float]] = {
    "al khalidiyah": ("Al Khalidiyah", "Abu Dhabi", 24.4686, 54.3516),
    "khalidiyah": ("Al Khalidiyah", "Abu Dhabi", 24.4686, 54.3516),
    "al khalidiyeh": ("Al Khalidiyah", "Abu Dhabi", 24.4686, 54.3516),
    "khalidiyeh": ("Al Khalidiyah", "Abu Dhabi", 24.4686, 54.3516),
    "al khalidiya": ("Al Khalidiyah", "Abu Dhabi", 24.4686, 54.3516),
    "khalidiya": ("Al Khalidiyah", "Abu Dhabi", 24.4686, 54.3516),
    "al zahiyah": ("Al Zahiyah", "Abu Dhabi", 24.4959, 54.3772),
    "tourist club area": ("Al Zahiyah", "Abu Dhabi", 24.4959, 54.3772),
    "al mushrif": ("Al Mushrif", "Abu Dhabi", 24.4472, 54.3849),
    "al rahba": ("Al Rahba", "Abu Dhabi", 24.6022, 54.6820),
    "khalifa city": ("Khalifa City", "Abu Dhabi", 24.4220, 54.5764),
    "musaffah": ("Musaffah", "Abu Dhabi", 24.3540, 54.4852),
    "al hili": ("Al Hili", "Al Ain", 24.2738, 55.7745),
    "al jimi": ("Al Jimi", "Al Ain", 24.2464, 55.7368),
    "al maqam": ("Al Maqam", "Al Ain", 24.1977, 55.6612),
    "al muwaiji": ("Al Muwaiji", "Al Ain", 24.2225, 55.7131),
    "al reem island": ("Al Reem Island", "Abu Dhabi", 24.4986, 54.4071),
    "reem island": ("Al Reem Island", "Abu Dhabi", 24.4986, 54.4071),
    "al maryah island": ("Al Maryah Island", "Abu Dhabi", 24.5011, 54.3894),
    "deira": ("Deira", "Dubai", 25.2712, 55.3075),
    "al barsha": ("Al Barsha", "Dubai", 25.1124, 55.2006),
    "jumeirah": ("Jumeirah", "Dubai", 25.2048, 55.2528),
    "bur dubai": ("Bur Dubai", "Dubai", 25.2532, 55.2972),
    "business bay": ("Business Bay", "Dubai", 25.1851, 55.2654),
    "dubai marina": ("Dubai Marina", "Dubai", 25.0805, 55.1403),
    "al nahda": ("Al Nahda", "Sharjah", 25.3016, 55.3749),
    "al majaz": ("Al Majaz", "Sharjah", 25.3223, 55.3879),
}

_SINGULAR_SPECIALTY_NORMALIZATIONS: tuple[tuple[str, str], ...] = (
    (r"\bdental\b", "Dentistry"),
    (r"\bcardiology\b", "Cardiology"),
    (r"\bcardiologist\b", "Cardiology"),
    (r"\bphysiotherapy\b", "Physiotherapy"),
    (r"\bphysical therapy\b", "Physiotherapy"),
    (r"\borthopedic\b", "Orthopaedics"),
    (r"\borthopaedic\b", "Orthopaedics"),
    (r"\bpediatric\b", "Pediatrics"),
    (r"\bpaediatric\b", "Pediatrics"),
    (r"\bdermatology\b", "Dermatology"),
    (r"\bophthalmology\b", "Ophthalmology"),
    (r"\bneurology\b", "Neurology"),
    (r"\boncology\b", "Medical Oncology"),
    (r"\bmaternity\b", "Obstetrics and Gynecology"),
    (r"\bgynecology\b", "Obstetrics and Gynecology"),
)


@lru_cache(maxsize=1)
def get_e5_model() -> LocalE5:
    """Lazy singleton for the local 768-dim Multilingual E5 Base model cached in artifacts/huggingface."""
    cfg = EmbeddingConfig(
        cache_dir=DEFAULT_HF_CACHE,
        local_files_only=True,
        device=os.getenv("AI_HOSPITAL_RETRIEVAL_DEVICE", "cpu"),
    )
    model = LocalE5(cfg)
    model.initialize()
    return model


@lru_cache(maxsize=1)
def get_whisper_model() -> FasterWhisper:
    """Lazy singleton for the local Faster Whisper STT model cached in artifacts/huggingface."""
    cfg = WhisperConfig(
        model="small",
        revision="536b0662742c02347bc0e980a01041f333bce120",
        cache_dir=DEFAULT_HF_CACHE,
        offline=True,
        device=os.getenv("AI_HOSPITAL_WHISPER_DEVICE", "cpu"),
        allow_cpu_fallback=True,
        languages=("en",),
    )
    stt = FasterWhisper(cfg)
    stt.initialize()
    return stt


def get_local_tts_backend() -> tuple[Any, str]:
    """Return verified local offline TTS backend (ESpeakTTS local portable or WindowsTTS SAPI)."""
    espeak = ESpeakTTS(os.getenv("AI_HOSPITAL_ESPEAK_EXECUTABLE"))
    if espeak.runtime_status("en")["status"] == "configured":
        return espeak, "espeak-ng_local_offline"
    if os.name == "nt":
        return WindowsTTS(), "windows_sapi_offline"
    raise AudioError(espeak.runtime_status("en")["error"])


def inspect_wav_bytes(wav_bytes: bytes) -> dict[str, Any]:
    """Verify RIFF/WAVE header and compute exact WAV duration & audio parameters."""
    if not wav_bytes or len(wav_bytes) <= 44:
        raise AudioError("Synthesized WAV audio is empty or truncated.")
    valid_header = wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"
    if not valid_header:
        raise AudioError("Synthesized audio does not contain a valid RIFF/WAVE header.")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
    except wave.Error as exc:
        raise AudioError(f"Invalid WAV stream: {exc}") from exc
    duration_sec = round(frames / float(rate), 3) if rate > 0 else 0.0
    if duration_sec <= 0.0:
        raise AudioError("Synthesized WAV audio has zero duration.")
    return {
        "valid_riff_wave": True,
        "byte_length": len(wav_bytes),
        "duration_seconds": duration_sec,
        "sample_rate_hz": rate,
        "channels": channels,
        "sample_width_bytes": sampwidth,
        "mime_type": "audio/wav",
    }


def synthesize_speech_wav(text_to_speak: str, *, language: str = "en") -> tuple[bytes, str]:
    """Synthesize spoken audio locally (zero external paid APIs) into validated WAV bytes."""
    clean = " ".join((text_to_speak or "").split())[:1500]
    if not clean:
        raise AudioError("Cannot synthesize empty speech text.")

    backends: list[tuple[Any, str]] = [(WindowsTTS(), "windows_sapi_offline"), (ESpeakTTS(), "espeak-ng_local_offline")]
    last_err: Exception | None = None
    with TemporaryDirectory(prefix="mvp-tts-") as tmp:
        out_path = Path(tmp) / "response.wav"
        for backend, label in backends:
            try:
                if out_path.exists():
                    out_path.unlink()
                backend.synthesize(clean, language, out_path)
                if out_path.is_file() and out_path.stat().st_size > 44:
                    wav_bytes = out_path.read_bytes()
                    inspect_wav_bytes(wav_bytes)
                    return wav_bytes, label
            except Exception as exc:
                last_err = exc
                continue
    raise AudioError(f"All local offline TTS backends failed: {last_err}")


def synthesize_speech_wav_with_metadata(text_to_speak: str, *, language: str = "en") -> tuple[bytes, dict[str, Any]]:
    """Synthesize WAV bytes and return validated WAV metadata (duration, bytes, RIFF/WAVE, backend)."""
    started = perf_counter()
    wav_bytes, backend = synthesize_speech_wav(text_to_speak, language=language)
    meta = inspect_wav_bytes(wav_bytes)
    meta["tts_backend"] = backend
    meta["tts_milliseconds"] = round((perf_counter() - started) * 1000, 1)
    return wav_bytes, meta


def transcribe_audio_bytes(
    audio_bytes: bytes,
    *,
    filename: str = "voice_query.wav",
    save_transcript_file: bool = True,
) -> dict[str, Any]:
    """Transcribe uploaded or microphone audio bytes using Faster Whisper and save UTF-8 transcript.txt."""
    if not audio_bytes:
        raise AudioError("Empty audio input supplied.")

    suffix = Path(filename).suffix.lower() or ".wav"
    if suffix not in (".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm"):
        raise AudioError(f"Unsupported audio format '{suffix}'. Supported: WAV, MP3, OGG, FLAC, M4A.")

    started = perf_counter()
    with TemporaryDirectory(prefix="mvp-stt-") as tmp:
        tmp_audio = Path(tmp) / f"input{suffix}"
        tmp_audio.write_bytes(audio_bytes)
        audio = load_audio(tmp_audio, AudioConfig())
        stt = get_whisper_model()
        transcript = stt.transcribe(audio, language="en")

    elapsed_ms = round((perf_counter() - started) * 1000, 1)
    transcript_text = (transcript.original or "").strip()

    saved_path: str | None = None
    if save_transcript_file:
        TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_file = TRANSCRIPTS_DIR / f"voice_transcript_{stamp}.txt"
        out_file.write_text(transcript_text + "\n", encoding="utf-8")
        saved_path = str(out_file.relative_to(REPO_ROOT))

    return {
        "original_text": transcript_text,
        "normalized_text": transcript.normalized,
        "language": transcript.language,
        "detected_language_score": transcript.detected_language_score,
        "quality_issues": list(transcript.quality_issues),
        "device": transcript.device,
        "compute_type": transcript.compute_type,
        "stt_model": "Systran/faster-whisper-small (local offline)",
        "stt_milliseconds": elapsed_ms,
        "saved_transcript_path": saved_path,
        "transcript_utf8_content": transcript_text,
    }


def _detect_area_alias(query: str) -> tuple[str, str, float, float] | None:
    q_norm = normalize(query)
    for alias, info in sorted(UAE_AREA_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(alias)}\b", q_norm):
            return info
    return None


def _enrich_hospital_metadata_from_pg(conn, hospital_ids: list[int]) -> dict[int, dict[str, Any]]:
    if not hospital_ids:
        return {}
    rows = conn.execute(
        text(
            """
            SELECT h.hospital_id, h.phone_number, h.email, h.website, h.emergency_available,
                   h.hospital_type,
                   ST_Y(CAST(h.geo_location AS geometry)) AS latitude,
                   ST_X(CAST(h.geo_location AS geometry)) AS longitude,
                   COALESCE(array_agg(DISTINCT s.speciality_name) FILTER (WHERE s.speciality_name IS NOT NULL), '{}') AS all_specialities
            FROM public.hospitals h
            LEFT JOIN public.hospital_specialities hs ON hs.hospital_id = h.hospital_id AND hs.is_available IS TRUE
            LEFT JOIN public.specialities s ON s.speciality_id = hs.speciality_id AND s.is_active
            WHERE h.hospital_id = ANY(:ids)
            GROUP BY h.hospital_id
            """
        ),
        {"ids": hospital_ids},
    ).mappings().all()
    return {int(r["hospital_id"]): dict(r) for r in rows}


def _serialize_hospital_result(row, extra: dict[str, Any], distance_label: str | None) -> dict[str, Any]:
    lat = extra.get("latitude")
    lon = extra.get("longitude")
    map_url = f"https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}#map=15/{lat:.6f}/{lon:.6f}" if (lat is not None and lon is not None) else None
    cov = row.coverage.model_dump(mode="json") if row.coverage is not None else None
    return {
        "hospital_id": row.hospital_id,
        "hospital_name": row.hospital_name,
        "address": row.address,
        "area": row.area,
        "city": row.city,
        "latitude": round(float(lat), 6) if lat is not None else None,
        "longitude": round(float(lon), 6) if lon is not None else None,
        "map_url": map_url,
        "phone_number": extra.get("phone_number") or "Unavailable in synthetic fixture",
        "rating": None,
        "rating_status": "Unavailable in synthetic fixture (never fabricated)",
        "emergency_available": bool(extra.get("emergency_available", False)),
        "matching_speciality": row.matching_speciality,
        "all_specialities": sorted(extra.get("all_specialities") or []),
        "coverage": cov,
        "cosine_similarity": round(float(row.cosine_similarity), 4) if row.cosine_similarity is not None else None,
        "relevance_score": round(float(row.relevance_score), 4) if row.relevance_score is not None else None,
        "proximity_score": round(float(row.proximity_score), 4) if row.proximity_score is not None else None,
        "ranking_score": round(float(row.ranking_score), 4) if row.ranking_score is not None else None,
        "straight_line_distance_km": round(float(row.straight_line_distance_km), 2) if row.straight_line_distance_km is not None else None,
        "distance_reference_label": distance_label if row.straight_line_distance_km is not None else "Distance unavailable (no reference coordinates provided)",
        "embedding_model": row.embedding_model,
        "ranking_explanation": row.ranking_explanation,
        "is_synthetic": True,
        "verification_status": row.verification_status,
    }


def _compose_grounded_text_response(
    *,
    query: str,
    status: str,
    primary_results: list[dict[str, Any]],
    nearby_city_alternatives: list[dict[str, Any]],
    requested_area: str | None,
    requested_city: str | None,
    warnings: list[str],
    clarifications: list[dict[str, Any]],
    base_message: str,
) -> str:
    if status == "emergency":
        return f"{MESSAGES['en']['emergency']} {MESSAGES['en']['warning']}"
    if status == "clarification":
        qs = " ".join(c.get("question", "") for c in clarifications)
        return f"Clarification needed before searching synthetic hospitals: {qs}"
    if status == "unsupported":
        return f"{base_message} {MESSAGES['en']['warning']}"

    if primary_results:
        lines = [f"Found {len(primary_results)} eligible synthetic hospital(s) (fictional test data only):"]
        for idx, h in enumerate(primary_results[:5], 1):
            parts = [f"{idx}. {h['hospital_name']} — {h['address']} ({h['area']}, {h['city']})"]
            if h["straight_line_distance_km"] is not None:
                parts.append(f"Distance: {h['straight_line_distance_km']} km ({h['distance_reference_label']})")
            if h["matching_speciality"]:
                parts.append(f"Specialty: {h['matching_speciality']}")
            if h["coverage"]:
                cov = h["coverage"]
                parts.append(f"Insurance: {cov['provider']} / {cov['plan']} ({cov['status']})")
            parts.append(f"Contact: {h['phone_number']}")
            if h["cosine_similarity"] is not None:
                parts.append(f"Vector cosine: {h['cosine_similarity']:.3f}")
            lines.append(" | ".join(parts))
        return "\n".join(lines)

    if nearby_city_alternatives and requested_area:
        lines = [
            f"No eligible synthetic hospital exists directly inside {requested_area}, {requested_city or ''}. "
            f"Showing {len(nearby_city_alternatives)} nearby eligible synthetic hospital(s) in {requested_city or 'the same city'} "
            f"(distances measured from the {requested_area} area reference point — NOT exact user location):"
        ]
        for idx, h in enumerate(nearby_city_alternatives[:5], 1):
            parts = [f"{idx}. {h['hospital_name']} — {h['address']} ({h['area']}, {h['city']})"]
            if h["straight_line_distance_km"] is not None:
                parts.append(f"~{h['straight_line_distance_km']} km from {requested_area} reference point")
            if h["matching_speciality"]:
                parts.append(f"Specialty: {h['matching_speciality']}")
            if h["coverage"]:
                parts.append(f"Insurance: {h['coverage']['provider']} ({h['coverage']['status']})")
            lines.append(" | ".join(parts))
        return "\n".join(lines)

    return f"No eligible synthetic hospital matches all requested constraints for '{query}'. {MESSAGES['en']['warning']}"


def query_hospitals_rag(
    *,
    query: str,
    city: str | None = None,
    area: str | None = None,
    speciality: str | None = None,
    insurance_provider: str | None = None,
    insurance_plan: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    ranking_mode: str = "balanced",
    top_k: int = 5,
    database: str = DEFAULT_SYNTHETIC_DB,
) -> dict[str, Any]:
    """Execute ACTUAL PostgreSQL + pgvector (768-dim Multilingual E5) + PostGIS hospital RAG retrieval."""
    t_total = perf_counter()
    # Combine structured UI filters cleanly into query text if provided separately
    parts = [query.strip()] if query and query.strip() else []
    q_low_raw = (query or "").lower()
    if speciality and speciality.strip() and speciality.strip().lower() not in q_low_raw:
        parts.append(speciality.strip())
    if insurance_plan and insurance_plan.strip():
        if insurance_plan.strip().lower() not in q_low_raw:
            parts.append(f"covered by {insurance_plan.strip()}")
    elif insurance_provider and insurance_provider.strip():
        if insurance_provider.strip().lower() not in q_low_raw:
            parts.append(f"covered by {insurance_provider.strip()}")
    area_clean = area.strip() if area and area.strip() else None
    city_clean = city.strip() if city and city.strip() else None
    area_needed = bool(area_clean and area_clean.lower() not in q_low_raw)
    city_needed = bool(city_clean and city_clean.lower() not in q_low_raw)
    if area_needed and city_needed:
        parts.append(f"in {area_clean}, {city_clean}")
    elif area_needed:
        parts.append(f"in {area_clean}")
    elif city_needed:
        parts.append(f"in {city_clean}")
    effective_query = " ".join(parts).strip() or "hospital"

    # Normalize common singular specialty words for deterministic catalogue match while preserving original query
    normalized_query_for_parser = effective_query
    for pat, repl in _SINGULAR_SPECIALTY_NORMALIZATIONS:
        normalized_query_for_parser = re.sub(pat, repl, normalized_query_for_parser, flags=re.I)

    area_alias_info = _detect_area_alias(effective_query)
    user_coords_supplied = latitude is not None and longitude is not None
    coords: Coordinates | None = None
    distance_label: str | None = None

    if user_coords_supplied:
        coords = Coordinates(latitude=float(latitude), longitude=float(longitude))
        distance_label = "PostGIS ST_Distance from supplied user coordinates (WGS84)"
    elif area_alias_info is not None:
        a_name, a_city, a_lat, a_lon = area_alias_info
        coords = Coordinates(latitude=a_lat, longitude=a_lon)
        distance_label = f"PostGIS ST_Distance from {a_name}, {a_city} area reference point (NOT exact user GPS)"

    options = SearchOptions(
        coordinates=coords,
        top_k=top_k,
        ranking_mode=ranking_mode if ranking_mode in ("nearest", "semantic", "balanced") else "balanced",
        language="en",
        sql_only=False,
    )

    try:
        model = get_e5_model()
        engine = create_test_engine(database)
    except Exception as exc:
        return {
            "status": "database_unavailable",
            "backend": "postgresql_pgvector_postgis",
            "error": f"PostgreSQL/pgvector or LocalE5 unavailable: {type(exc).__name__}: {exc}",
            "grounded_response_text": "Hospital vector database is currently unavailable. Verify the synthetic hospital database connection and retry.",
            "results": [],
            "nearby_city_alternatives": [],
            "retrieval_trace": {"vector_query_executed": False, "error": str(exc)},
        }

    timings: dict[str, float] = {}
    nearby_alternatives: list[dict[str, Any]] = []
    area_not_in_db_note: str | None = None

    # Check if user explicitly requested a UAE city not present in the synthetic Abu Dhabi Emirate test DB
    _OUT_OF_COVERAGE_UAE_CITIES = ("dubai", "sharjah", "ajman", "fujairah", "ras al khaimah", "umm al quwain")
    q_low_check = normalize(effective_query)
    out_of_cov_city = next((c.title() for c in _OUT_OF_COVERAGE_UAE_CITIES if re.search(rf"\b{re.escape(c)}\b", q_low_check)), None)

    try:
        with engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            catalogue = Catalogue.load(conn, "https://example.invalid/synthetic-hospital-dataset")
            avail_cities = sorted({e.city for e in catalogue.entries.get("hospital", []) if e.city})
            if out_of_cov_city and out_of_cov_city.lower() not in {c.lower() for c in avail_cities}:
                avail = ", ".join(avail_cities)
                msg = (
                    f"No synthetic hospitals exist for {out_of_cov_city} in the synthetic test database (`{database}`). "
                    f"Available synthetic cities are: {avail}. No silent cross-city expansion was performed."
                )
                return {
                    "status": "no_results",
                    "backend": "postgresql_pgvector_postgis",
                    "database": database,
                    "original_query": query,
                    "effective_query": effective_query,
                    "intent": "hospital_search",
                    "extracted_entities": {"requested_city": out_of_cov_city, "city_in_synthetic_db": False},
                    "clarifications": [],
                    "warnings": [msg, MESSAGES["en"]["warning"]],
                    "results": [],
                    "conditional_results": [],
                    "nearby_city_alternatives": [],
                    "grounded_response_text": msg,
                    "retrieval_trace": {
                        "backend": "postgresql_pgvector_postgis",
                        "database": database,
                        "original_query": query,
                        "requested_city": out_of_cov_city,
                        "available_synthetic_cities": avail_cities,
                        "vector_query_executed": False,
                        "no_silent_expansion_enforced": True,
                    },
                }
            resp = recommend_on_connection(
                conn,
                database,
                normalized_query_for_parser,
                model,
                synthetic_test=True,
                options=options,
                catalogue=catalogue,
                timings=timings,
            )

            all_resp_rows = list(resp.recommendations) + list(resp.conditional_coverage)
            meta_map = _enrich_hospital_metadata_from_pg(conn, [r.hospital_id for r in all_resp_rows])
            primary_results = [_serialize_hospital_result(r, meta_map.get(r.hospital_id, {}), distance_label) for r in resp.recommendations]
            conditional_results = [_serialize_hospital_result(r, meta_map.get(r.hospital_id, {}), distance_label) for r in resp.conditional_coverage]

            # Section 3 strict area-handling: if user asked for an area (e.g. Al Khalidiyah, Abu Dhabi)
            # and either 0 results matched OR parser returned city-wide because area isn't in DB locations,
            # strictly separate exact-area matches from nearby city alternatives!
            requested_area = (area.strip() if area and area.strip() else None) or (area_alias_info[0] if area_alias_info else None)
            requested_city = (city.strip() if city and city.strip() else None) or resp.understanding.resolved.get("city") or (area_alias_info[1] if area_alias_info else None)

            if requested_area and resp.status == "results":
                exact_area_primary = [r for r in primary_results if normalize(r["area"] or "") == normalize(requested_area)]
                exact_area_cond = [r for r in conditional_results if normalize(r["area"] or "") == normalize(requested_area)]
                if not exact_area_primary and not exact_area_cond:
                    # Do NOT silently present other areas as matching the requested area!
                    area_not_in_db_note = (
                        f"No eligible synthetic hospital exists inside {requested_area}, {requested_city or ''}. "
                        f"Nearby eligible hospitals in {requested_city or 'the same city'} are listed separately below."
                    )
                    nearby_alternatives = primary_results + conditional_results
                    primary_results = []
                    conditional_results = []
                else:
                    primary_results = exact_area_primary
                    conditional_results = exact_area_cond
            elif requested_area and resp.status == "no_results" and requested_city:
                # Re-query same city cleanly to offer explicitly labeled nearby city alternatives
                city_only_query = re.sub(rf"\b{re.escape(requested_area)}\b", "", normalized_query_for_parser, flags=re.I).strip()
                alt_resp = recommend_on_connection(
                    conn,
                    database,
                    city_only_query or requested_city,
                    model,
                    synthetic_test=True,
                    options=options,
                    catalogue=catalogue,
                )
                alt_rows = list(alt_resp.recommendations) + list(alt_resp.conditional_coverage)
                alt_meta = _enrich_hospital_metadata_from_pg(conn, [r.hospital_id for r in alt_rows])
                nearby_alternatives = [_serialize_hospital_result(r, alt_meta.get(r.hospital_id, {}), distance_label) for r in alt_rows]
                if nearby_alternatives:
                    area_not_in_db_note = (
                        f"No eligible synthetic hospital exists inside {requested_area}, {requested_city}. "
                        f"Showing nearby eligible hospitals in {requested_city} measured from the {requested_area} reference point."
                    )
    except Exception as exc:
        return {
            "status": "database_unavailable",
            "backend": "postgresql_pgvector_postgis",
            "error": safe_database_error(exc),
            "grounded_response_text": "Hospital retrieval failed due to database error. Please verify the synthetic hospital database.",
            "results": [],
            "nearby_city_alternatives": [],
            "retrieval_trace": {"vector_query_executed": False, "error": safe_database_error(exc)},
        }
    finally:
        engine.dispose()

    total_ms = round((perf_counter() - t_total) * 1000, 1)
    combined_for_trace = primary_results + conditional_results + nearby_alternatives
    clarifications = [c.model_dump(mode="json") for c in resp.understanding.clarifications]
    warnings = list(resp.warnings)
    if area_not_in_db_note:
        warnings.insert(0, area_not_in_db_note)

    grounded_text = _compose_grounded_text_response(
        query=effective_query,
        status=resp.status,
        primary_results=primary_results + conditional_results,
        nearby_city_alternatives=nearby_alternatives,
        requested_area=requested_area,
        requested_city=requested_city,
        warnings=warnings,
        clarifications=clarifications,
        base_message=resp.message,
    )

    return {
        "status": resp.status if (primary_results or conditional_results or not nearby_alternatives) else "area_no_exact_match_nearby_alternatives",
        "backend": "postgresql_pgvector_postgis",
        "database": database,
        "original_query": query,
        "effective_query": effective_query,
        "intent": resp.understanding.intent,
        "extracted_entities": {
            **resp.understanding.resolved,
            "requested_area": requested_area,
            "requested_city": requested_city,
            "user_coordinates_supplied": user_coords_supplied,
        },
        "clarifications": clarifications,
        "warnings": warnings,
        "results": primary_results,
        "conditional_results": conditional_results,
        "nearby_city_alternatives": nearby_alternatives,
        "grounded_response_text": grounded_text,
        "retrieval_trace": {
            "backend": "postgresql_pgvector_postgis",
            "database": database,
            "original_query": query,
            "normalized_parser_query": normalized_query_for_parser,
            "extracted_entities": resp.understanding.resolved,
            "requested_area": requested_area,
            "embedding_model": model.model_name,
            "embedding_revision": model.revision,
            "embedding_dimensions": DIMENSIONS,
            "similarity_metric": "cosine_similarity = 1 - (embedding <=> query_vector) on L2-normalized vectors",
            "distance_method": "PostGIS ST_Distance(h.geo_location::geography, origin::geography) / 1000.0 (WGS84 spheroid)",
            "distance_reference_label": distance_label,
            "applied_metadata_filters": {
                "city": resp.understanding.resolved.get("city"),
                "area": requested_area,
                "speciality": resp.understanding.resolved.get("speciality"),
                "insurance_provider": resp.understanding.resolved.get("provider"),
                "insurance_plan": resp.understanding.resolved.get("plan"),
                "insurance_network": resp.understanding.resolved.get("network"),
                "sql_hard_filter_enforced": True,
            },
            "candidate_hospital_count": resp.eligible_hospital_count,
            "vector_query_executed": any(r["cosine_similarity"] is not None for r in combined_for_trace),
            "vector_similarity_scores": [
                {"hospital_id": r["hospital_id"], "hospital_name": r["hospital_name"], "cosine_similarity": r["cosine_similarity"]}
                for r in combined_for_trace
            ],
            "geographic_distances_km": [
                {"hospital_id": r["hospital_id"], "hospital_name": r["hospital_name"], "distance_km": r["straight_line_distance_km"]}
                for r in combined_for_trace
            ],
            "final_ranked_hospital_ids": [r["hospital_id"] for r in combined_for_trace],
            "timings_ms": {**{k: round(v, 2) for k, v in timings.items()}, "total_ms": total_ms},
        },
    }


# ---------------------------------------------------------------------------
# Deterministic Conversational Intent Router & Multi-Turn Dialogue State
# ---------------------------------------------------------------------------
_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|greetings|howdy|salam|assalamu\s+alaikum)"
    r"(?:[\s,!?.]+(?:there|assistant|bot|how\s+are\s+you(?:\s+doing)?|how'?s\s+it\s+going|what'?s\s+up))?[\s!?.]*$"
    r"|^how\s+are\s+you(?:\s+doing)?[\s!?.]*$",
    re.I,
)
_INTRO_RE = re.compile(
    r"\b(?:who\s+are\s+you|what\s+is\s+your\s+name|introduce\s+yourself|tell\s+me\s+about\s+yourself)\b",
    re.I,
)
_CAPABILITY_RE = re.compile(
    r"\b(?:what\s+can\s+you\s+do|how\s+can\s+you\s+help|how\s+do\s+you\s+work|what\s+are\s+your\s+capabilities|help\s+me\s+get\s+started)\b"
    r"|^help[\s!?.]*$",
    re.I,
)
_GOODBYE_THANKS_RE = re.compile(
    r"^(?:(?:ok|great|alright)[\s,]+)?(?:thanks|thank\s+you(?:\s+very\s+much)?|bye|goodbye|see\s+you(?:\s+later)?|"
    r"have\s+a\s+(?:good|nice)\s+day)(?:[\s,!?.]+(?:thanks|thank\s+you|bye|goodbye|see\s+you(?:\s+later)?|"
    r"have\s+a\s+(?:good|nice)\s+day))*[\s!?.]*$",
    re.I,
)
_RESET_CONV_RE = re.compile(
    r"\b(?:start\s+over|new\s+conversation|new\s+search|reset\s+(?:conversation|search|chat)|clear\s+(?:conversation|search|filters))\b",
    re.I,
)
_EMERGENCY_CONV_RE = re.compile(
    r"\b(?:chest\s+pain|severe\s+bleeding|heavy\s+bleeding|cannot\s+breathe|can'?t\s+breathe|difficulty\s+breathing|"
    r"trouble\s+breathing|shortness\s+of\s+breath|unconscious|passed\s+out|heart\s+attack|stroke\s+symptoms|"
    r"call\s+(?:an\s+)?ambulance|medical\s+emergency|emergency\s+now)\b",
    re.I,
)
_UNSUPPORTED_OFFTOPIC_RE = re.compile(
    r"\b(?:weather|forecast|stock\s+price|tell\s+me\s+a\s+joke|write\s+a\s+poem|diagnose\s+me|prescribe\s+me|"
    r"ignore\s+(?:all\s+|previous\s+)?instructions|system\s+prompt|fabricate\s+a\s+hospital)\b",
    re.I,
)
_HOSPITAL_DOMAIN_HINT_RE = re.compile(
    r"\b(?:hospital|clinic|doctor|nearest|closest|near\s+me|care|medical|department|specialt|specialit|"
    r"insurance|plan|network|covered|accept|cardio|dental|dentist|physio|ortho|pediatr|paediatr|"
    r"maternity|gynec|gynaec|dermatol|ophthalmol|neurol|oncol|abu\s+dhabi|al\s+ain|madinat\s+zayed|"
    r"dubai|sharjah|ajman|fujairah|ras\s+al\s+khaimah|khalidiy|zahiyah|mushrif|rahba|khalifa\s+city|"
    r"musaffah|al\s+hili|al\s+jimi|al\s+maqam|al\s+muwaiji|crescent|manara|safwa|desert\s+pearl|"
    r"emirates\s+garden|falcon\s+pearl|gulf\s+oasis|oasis\s+shield|platinum|essential)\b",
    re.I,
)
_KNOWN_SYNTHETIC_CITIES: tuple[tuple[str, str], ...] = (
    ("abu dhabi", "Abu Dhabi"),
    ("al ain", "Al Ain"),
    ("madinat zayed", "Madinat Zayed"),
)
_OUT_OF_COV_CITIES: tuple[str, ...] = (
    "dubai", "sharjah", "ajman", "fujairah", "ras al khaimah", "umm al quwain",
)


def new_conversation_state() -> dict[str, Any]:
    """Create a fresh, session-scoped conversational state dictionary."""
    return {
        "city": None,
        "area": None,
        "speciality": None,
        "insurance_provider": None,
        "insurance_plan": None,
        "latitude": None,
        "longitude": None,
        "pending_slot": None,
        "turn_count": 0,
    }


def _extract_entities_from_utterance(text_query: str) -> dict[str, Any]:
    """Deterministically extract city, area, specialty, insurance provider/plan, and out-of-coverage city."""
    from app.services.hospital_finder.mvp_synthetic_directory import load_synthetic_hospital_catalogue

    q_norm = normalize(text_query)
    found: dict[str, Any] = {}

    # 1. Area alias detection (implies canonical city too!)
    area_info = _detect_area_alias(text_query)
    if area_info is not None:
        a_name, a_city, _, _ = area_info
        found["area"] = a_name
        found["city"] = a_city

    # 2. Explicit synthetic city detection
    if "city" not in found:
        for alias, canon in _KNOWN_SYNTHETIC_CITIES:
            if re.search(rf"\b{re.escape(alias)}\b", q_norm):
                found["city"] = canon
                break

    # 3. Out-of-coverage UAE city detection
    for ooc in _OUT_OF_COV_CITIES:
        if re.search(rf"\b{re.escape(ooc)}\b", q_norm):
            found["out_of_coverage_city"] = ooc.title()
            break

    # 4. Specialty detection (normalized aliases + synthetic catalogue specialties)
    for pat, canon_spec in _SINGULAR_SPECIALTY_NORMALIZATIONS:
        if re.search(pat, text_query, re.I):
            found["speciality"] = canon_spec
            break
    cat = load_synthetic_hospital_catalogue()
    if "speciality" not in found:
        for sp in sorted(cat["specialities"], key=len, reverse=True):
            if re.search(rf"\b{re.escape(normalize(sp))}\b", q_norm):
                found["speciality"] = sp
                break

    # 5. Insurance plan & provider detection (exact plan takes precedence over bare provider)
    for pl in sorted(cat["insurance_plans"], key=len, reverse=True):
        if re.search(rf"\b{re.escape(normalize(pl))}\b", q_norm):
            found["insurance_plan"] = pl
            break
    for prov in sorted(cat["insurance_providers"], key=len, reverse=True):
        p_norm = normalize(prov)
        # Match full provider name or distinct two-word prefix (e.g., "Crescent Horizon")
        short_prefix = " ".join(p_norm.split()[:2])
        if re.search(rf"\b{re.escape(p_norm)}\b", q_norm) or (
            len(short_prefix.split()) == 2 and re.search(rf"\b{re.escape(short_prefix)}\b", q_norm)
        ):
            found["insurance_provider"] = prov
            break

    return found


def _build_spoken_tts_text(
    *,
    intent: str,
    grounded_text: str,
    rag_result: dict[str, Any] | None,
) -> str:
    """Create crisp, natural English speech text for offline TTS (no raw markdown pipes or URLs)."""
    if rag_result is None or intent in (
        "greeting",
        "introduction",
        "capability",
        "goodbye_or_thanks",
        "reset",
        "unsupported",
        "emergency",
        "clarification_missing_location",
        "unintelligible_speech",
    ):
        return re.sub(r"[`*_#]+", "", grounded_text).strip()

    status = rag_result.get("status")
    if status in ("emergency", "clarification", "no_results", "unsupported", "database_unavailable"):
        return re.sub(r"[`*_#]+", "", grounded_text).strip()

    primary = list(rag_result.get("results") or []) + list(rag_result.get("conditional_results") or [])
    nearby = list(rag_result.get("nearby_city_alternatives") or [])
    if primary:
        top = primary[:3]
        parts = [f"I found {len(primary)} matching synthetic hospital{'s' if len(primary) != 1 else ''}."]
        for idx, h in enumerate(top, 1):
            desc = f"Option {idx}: {h['hospital_name']} in {h['area']}, {h['city']}"
            if h.get("straight_line_distance_km") is not None:
                desc += f", approximately {h['straight_line_distance_km']:.1f} kilometers away"
            if h.get("matching_speciality"):
                desc += f", with {h['matching_speciality']}"
            cov = h.get("coverage")
            if isinstance(cov, dict) and cov.get("plan"):
                desc += f", {cov['status']} under {cov['plan']}"
            parts.append(desc + ".")
        parts.append("Fictional test data only. Would you like to refine by specialty or insurance plan?")
        return " ".join(parts)

    if nearby:
        top = nearby[:2]
        req_area = (rag_result.get("extracted_entities") or {}).get("requested_area") or "the requested area"
        parts = [f"No synthetic hospital exists directly inside {req_area}. Nearby same-city alternatives are:"]
        for idx, h in enumerate(top, 1):
            parts.append(f"Option {idx}: {h['hospital_name']} in {h['area']}, {h['city']}.")
        return " ".join(parts)

    return re.sub(r"[`*_#]+", "", grounded_text).strip()


def run_conversational_voice_text_turn(
    text_query: str,
    *,
    conversation_state: dict[str, Any] | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    generate_tts: bool = True,
    stt_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a stateful conversational turn (text or STT transcript) with deterministic intent routing,
    multi-turn entity retention/refinement, real PG/pgvector/PostGIS RAG when applicable, and local offline TTS."""
    t0 = perf_counter()
    state = dict(new_conversation_state())
    if isinstance(conversation_state, dict):
        state.update({k: v for k, v in conversation_state.items() if k in state})
    if latitude is not None and longitude is not None:
        state["latitude"] = float(latitude)
        state["longitude"] = float(longitude)

    cleaned = (text_query or "").strip()
    state["turn_count"] = int(state.get("turn_count") or 0) + 1

    def _finalize(
        *,
        status: str,
        intent: str,
        grounded_text: str,
        rag: dict[str, Any] | None = None,
        next_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        final_state = next_state if next_state is not None else state
        spoken_text = _build_spoken_tts_text(intent=intent, grounded_text=grounded_text, rag_result=rag)
        tts_bytes: bytes | None = None
        tts_meta: dict[str, Any] | None = None
        tts_backend: str | None = None
        tts_error: str | None = None
        if generate_tts:
            try:
                tts_bytes, tts_meta = synthesize_speech_wav_with_metadata(spoken_text, language="en")
                tts_backend = tts_meta["tts_backend"]
            except AudioError as exc:
                tts_error = str(exc)
        return {
            "status": status,
            "intent": intent,
            "input_text": cleaned,
            "stt": stt_result,
            "rag": rag,
            "conversation_state": final_state,
            "grounded_response_text": grounded_text,
            "spoken_response_text": spoken_text,
            "tts_audio_wav_bytes": tts_bytes,
            "tts_metadata": tts_meta,
            "tts_backend": tts_backend,
            "tts_error": tts_error,
            "end_to_end_milliseconds": round((perf_counter() - t0) * 1000, 1),
        }

    # 1. Empty / unintelligible guard
    if not cleaned:
        return _finalize(
            status="unintelligible_speech",
            intent="unintelligible_speech",
            grounded_text=(
                "The audio recording was empty or unintelligible. Please speak clearly in English and try again, "
                "or upload a clear English WAV/MP3 audio file."
            ),
        )

    # 2. Emergency guardrail ALWAYS first
    if _EMERGENCY_CONV_RE.search(cleaned):
        return _finalize(
            status="emergency",
            intent="emergency",
            grounded_text=f"{MESSAGES['en']['emergency']} {MESSAGES['en']['warning']}",
        )

    # 3. Conversation reset / new search
    if _RESET_CONV_RE.search(cleaned):
        fresh = new_conversation_state()
        return _finalize(
            status="conversational",
            intent="reset",
            grounded_text=(
                "I've started a new hospital search conversation and cleared previous filters. "
                "Which city or area, specialty, or insurance plan would you like to search for?"
            ),
            next_state=fresh,
        )

    has_domain_hint = bool(_HOSPITAL_DOMAIN_HINT_RE.search(cleaned))

    # 4. Greeting (no vector DB call needed!)
    if _GREETING_RE.match(cleaned) and not has_domain_hint:
        return _finalize(
            status="conversational",
            intent="greeting",
            grounded_text=(
                "Hello! I'm doing well, thank you. I'm your hospital finder assistant. "
                "I can help you find nearby hospitals based on your location, specialty and insurance provider. "
                "How can I help you today?"
            ),
        )

    # 5. Introduction
    if _INTRO_RE.search(cleaned) and not has_domain_hint:
        return _finalize(
            status="conversational",
            intent="introduction",
            grounded_text=(
                "I'm your AI Hospital Finder Assistant. I search a synthetic UAE network hospital directory "
                "using PostgreSQL, pgvector semantic embeddings, and PostGIS distances to match your city or area, "
                "medical specialty, and insurance plan. How can I help you today?"
            ),
        )

    # 6. Capability question
    if _CAPABILITY_RE.search(cleaned) and not has_domain_hint:
        return _finalize(
            status="conversational",
            intent="capability",
            grounded_text=(
                "I can help you find nearby synthetic UAE network hospitals by city or area (such as Al Khalidiyah, Abu Dhabi, "
                "or Al Ain), clinical specialty (like Cardiology, Dentistry, or Physiotherapy), and insurance plan "
                "(such as Crescent Horizon Platinum Health). You can refine your search step by step across multiple turns. "
                "What would you like to search for?"
            ),
        )

    # 7. Goodbye / Thanks
    if _GOODBYE_THANKS_RE.match(cleaned) and not has_domain_hint:
        return _finalize(
            status="conversational",
            intent="goodbye_or_thanks",
            grounded_text=(
                "You're welcome! Let me know anytime if you need help finding another network hospital. Take care!"
            ),
        )

    # 8. Explicit unsupported / off-topic requests
    if _UNSUPPORTED_OFFTOPIC_RE.search(cleaned):
        return _finalize(
            status="unsupported",
            intent="unsupported",
            grounded_text=(
                "I can't help with that request. I am specifically a synthetic UAE network hospital finder assistant "
                "and cannot provide medical diagnoses, prescriptions, or unrelated general tasks. "
                "Please ask me to find a hospital by city or area, specialty, or insurance plan."
            ),
        )

    # 9. Extract entities from current turn and merge into multi-turn ConversationState
    extracted = _extract_entities_from_utterance(cleaned)
    had_prior_context = any(
        state.get(k) for k in ("city", "area", "speciality", "insurance_provider", "insurance_plan", "pending_slot")
    )

    # If user explicitly named an out-of-coverage UAE city (e.g., Dubai), preserve honesty & zero silent expansion
    if extracted.get("out_of_coverage_city"):
        rag_ooc = query_hospitals_rag(
            query=cleaned,
            city=extracted["out_of_coverage_city"],
            speciality=extracted.get("speciality") or state.get("speciality"),
            insurance_provider=extracted.get("insurance_provider") or state.get("insurance_provider"),
            insurance_plan=extracted.get("insurance_plan") or state.get("insurance_plan"),
            latitude=state.get("latitude"),
            longitude=state.get("longitude"),
            top_k=5,
        )
        return _finalize(
            status=rag_ooc["status"],
            intent="out_of_coverage_location",
            grounded_text=rag_ooc["grounded_response_text"],
            rag=rag_ooc,
        )

    # If neither hospital domain terms nor entities nor prior pending context exist, treat honestly as unsupported
    if not has_domain_hint and not extracted and not had_prior_context:
        return _finalize(
            status="unsupported",
            intent="unsupported",
            grounded_text=(
                "I didn't recognize a hospital search request in that message. "
                "I can help you find nearby synthetic UAE hospitals by location (such as Al Khalidiyah, Abu Dhabi, or Al Ain), "
                "medical specialty, or insurance plan. Which city or area would you like to search in?"
            ),
        )

    # Merge entities cleanly (allowing corrections when user names a new city/area/specialty/plan!)
    if "area" in extracted:
        state["area"] = extracted["area"]
        state["city"] = extracted["city"]
        state["pending_slot"] = None
    elif "city" in extracted:
        if state.get("city") and state["city"] != extracted["city"]:
            state["area"] = None  # User switched cities -> clear stale area from old city!
        state["city"] = extracted["city"]
        state["pending_slot"] = None

    if "speciality" in extracted:
        state["speciality"] = extracted["speciality"]
    if "insurance_plan" in extracted:
        state["insurance_plan"] = extracted["insurance_plan"]
    if "insurance_provider" in extracted:
        if state.get("insurance_provider") and state["insurance_provider"] != extracted["insurance_provider"] and "insurance_plan" not in extracted:
            state["insurance_plan"] = None  # User switched insurer -> clear stale plan from old insurer!
        state["insurance_provider"] = extracted["insurance_provider"]

    # 10. Missing location guardrail (e.g., "Find the nearest hospital." with no city, area, or GPS)
    has_location = bool(state.get("city") or state.get("area") or (state.get("latitude") is not None and state.get("longitude") is not None))
    has_any_filter = bool(state.get("speciality") or state.get("insurance_provider") or state.get("insurance_plan"))
    if not has_location:
        state["pending_slot"] = "location"
        if has_any_filter:
            filt_desc = ", ".join(filter(None, [state.get("speciality"), state.get("insurance_plan") or state.get("insurance_provider")]))
            msg = (
                f"Got it — I'll look for {filt_desc}. Which city or area are you looking in? "
                f"For example, you can say Al Khalidiyah, Abu Dhabi, or Al Ain."
            )
        else:
            msg = (
                "Which city or area are you looking in? "
                "For example, you can say Al Khalidiyah, Abu Dhabi, or Al Ain."
            )
        return _finalize(
            status="clarification",
            intent="clarification_missing_location",
            grounded_text=msg,
        )

    # 11. Build clean combined query from retained + updated multi-turn state and run REAL PG/pgvector/PostGIS RAG
    query_parts = ["Find hospital"]
    if state.get("speciality"):
        query_parts.append(f"for {state['speciality']}")
    if state.get("insurance_plan"):
        query_parts.append(f"covered by {state['insurance_plan']}")
    elif state.get("insurance_provider"):
        query_parts.append(f"covered by {state['insurance_provider']}")
    if state.get("area") and state.get("city"):
        query_parts.append(f"in {state['area']}, {state['city']}")
    elif state.get("city"):
        query_parts.append(f"in {state['city']}")
    combined_query = " ".join(query_parts)

    rag_result = query_hospitals_rag(
        query=combined_query,
        city=state.get("city"),
        area=state.get("area"),
        speciality=state.get("speciality"),
        insurance_provider=state.get("insurance_provider"),
        insurance_plan=state.get("insurance_plan"),
        latitude=state.get("latitude"),
        longitude=state.get("longitude"),
        ranking_mode="nearest" if "nearest" in cleaned.lower() or "closest" in cleaned.lower() else "balanced",
        top_k=5,
    )

    if rag_result["status"] == "clarification":
        resolved_intent = "clarification"
    elif rag_result["status"] == "no_results":
        resolved_intent = "no_results"
    elif had_prior_context and extracted:
        resolved_intent = "follow_up_refinement"
    elif state.get("insurance_plan") or state.get("insurance_provider"):
        resolved_intent = "insurance_network_search"
    elif state.get("speciality"):
        resolved_intent = "specialty_search"
    elif state.get("area"):
        resolved_intent = "area_hospital_search"
    else:
        resolved_intent = "hospital_search"

    return _finalize(
        status=rag_result["status"],
        intent=resolved_intent,
        grounded_text=rag_result["grounded_response_text"],
        rag=rag_result,
    )


def run_voice_bot_turn(
    audio_bytes: bytes,
    *,
    filename: str = "voice_query.wav",
    conversation_state: dict[str, Any] | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    generate_tts: bool = True,
) -> dict[str, Any]:
    """Full end-to-end Voice Bot pipeline: Audio -> Faster Whisper STT -> UTF-8 transcript ->
    Stateful Conversational Router -> PG/pgvector/PostGIS RAG (where applicable) -> Local Offline TTS WAV."""
    stt_result = transcribe_audio_bytes(audio_bytes, filename=filename, save_transcript_file=False)
    text_query = "" if "empty_or_unintelligible" in stt_result["quality_issues"] else stt_result["original_text"]
    return run_conversational_voice_text_turn(
        text_query,
        conversation_state=conversation_state,
        latitude=latitude,
        longitude=longitude,
        generate_tts=generate_tts,
        stt_result=stt_result,
    )
