"""Local Synthetic Hospital Finder Directory Adapter for Unified Engineering MVP (Module A).

Reuses the existing Module A synthetic hospital dataset (data/synthetic/*.json), canonical speciality
normalization, UAE geography knowledge, and haversine geospatial ranking WITHOUT mutating existing
Module A PostgreSQL services or requiring a live PostgreSQL instance for local MVP demonstration.

STRICT SAFETY GUARANTEES:
  - Operates strictly on fictional synthetic fixtures (30 synthetic UAE hospitals, 10 insurance providers,
    20 insurance plans). Never presents fictional data as verified real-world clinical or coverage advice.
  - Preserves bilingual EN/AR safety disclaimers and emergency redirect warning (UAE 998).
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import re
from typing import Any

from app.services.hospital_finder.recommendations import MESSAGES

REPO_ROOT = Path(__file__).resolve().parents[3]
SYNTH_DIR = REPO_ROOT / "data" / "synthetic"

_EMERGENCY_RE = re.compile(
    r"\b(?:chest\s+pain|heart\s+attack|stroke|can'?t\s+breathe|difficulty\s+breathing|unconscious|"
    r"severe\s+bleeding|anaphylaxis|suicide|overdose|emergency\s+ambulance|998|911)\b",
    re.I,
)

# Concise symptom-to-speciality navigation hints (explicitly labeled navigation suggestion, NOT diagnosis).
_SYMPTOM_NAV_HINTS: dict[str, str] = {
    "heart": "Cardiology",
    "cardiac": "Cardiology",
    "cardiologist": "Cardiology",
    "palpitation": "Cardiology",
    "skin": "Dermatology",
    "rash": "Dermatology",
    "dermatologist": "Dermatology",
    "bone": "Orthopaedics",
    "fracture": "Orthopaedics",
    "knee": "Orthopaedics",
    "orthopedic": "Orthopaedics",
    "orthopaedic": "Orthopaedics",
    "eye": "Ophthalmology",
    "vision": "Ophthalmology",
    "ophthalmologist": "Ophthalmology",
    "child": "Pediatrics",
    "pediatric": "Pediatrics",
    "pediatrician": "Pediatrics",
    "brain": "Neurology",
    "migraine": "Neurology",
    "neurologist": "Neurology",
    "stomach": "Gastroenterology",
    "gastro": "Gastroenterology",
    "cancer": "Medical Oncology",
    "oncology": "Medical Oncology",
    "maternity": "Obstetrics and Gynecology",
    "pregnancy": "Obstetrics and Gynecology",
    "gynecology": "Obstetrics and Gynecology",
    "dental": "Dentistry",
    "tooth": "Dentistry",
    "xray": "Radiology",
    "mri": "Radiology",
    "scan": "Radiology",
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return round(2 * r * asin(sqrt(a)), 2)


@lru_cache(maxsize=1)
def load_synthetic_hospital_catalogue() -> dict[str, Any]:
    hospitals = json.loads((SYNTH_DIR / "hospitals.json").read_text(encoding="utf-8"))
    ins_links = json.loads((SYNTH_DIR / "hospital_insurance.json").read_text(encoding="utf-8"))
    providers = json.loads((SYNTH_DIR / "insurance_providers.json").read_text(encoding="utf-8"))
    plans = json.loads((SYNTH_DIR / "insurance_plans.json").read_text(encoding="utf-8"))

    ins_by_hosp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ins_links:
        ins_by_hosp[row["hospital_name"]].append(row)

    all_cities: set[str] = set()
    all_specialities: set[str] = set()
    enriched: list[dict[str, Any]] = []
    for idx, h in enumerate(hospitals, 1):
        loc = h.get("location") or {}
        city = loc.get("city") or loc.get("emirate") or "Unknown"
        area = loc.get("area") or ""
        specs = sorted({s["speciality_name"] for s in (h.get("specialities") or []) if s.get("is_available", True)})
        all_cities.add(city)
        all_specialities.update(specs)
        enriched.append(
            {
                "hospital_id": idx,
                "hospital_name": h["hospital_name"],
                "hospital_type": h.get("hospital_type", "general"),
                "description": h.get("description", ""),
                "emirate": loc.get("emirate") or city,
                "city": city,
                "area": area,
                "address": h.get("address", ""),
                "latitude": h.get("latitude"),
                "longitude": h.get("longitude"),
                "phone_number": h.get("phone_number"),
                "emergency_available": bool(h.get("emergency_available", False)),
                "specialities": specs,
                "insurance_links": ins_by_hosp.get(h["hospital_name"], []),
                "is_synthetic": True,
                "verification_status": "unverified",
            }
        )

    return {
        "hospitals": enriched,
        "cities": sorted(all_cities),
        "specialities": sorted(all_specialities),
        "insurance_providers": sorted({p["provider_name"] for p in providers}),
        "insurance_plans": sorted({p["plan_name"] for p in plans}),
    }


def search_synthetic_hospitals(
    *,
    query: str = "",
    city: str | None = None,
    speciality: str | None = None,
    insurance_provider: str | None = None,
    emergency_only: bool = False,
    latitude: float | None = None,
    longitude: float | None = None,
    language: str = "en",
    top_k: int = 10,
) -> dict[str, Any]:
    """Search the 30 fictional synthetic UAE hospitals with grounded filtering and Module A safety notices."""
    lang = "ar" if language == "ar" else "en"
    copy = MESSAGES[lang]
    cat = load_synthetic_hospital_catalogue()
    q_clean = (query or "").strip()
    q_low = q_clean.lower()

    emergency_detected = bool(_EMERGENCY_RE.search(q_clean))
    inferred_city = city.strip() if city and city.strip() else None
    inferred_speciality = speciality.strip() if speciality and speciality.strip() else None
    inferred_provider = insurance_provider.strip() if insurance_provider and insurance_provider.strip() else None
    symptom_suggested = False

    if q_low:
        if not inferred_city:
            for c in cat["cities"]:
                if c.lower() in q_low:
                    inferred_city = c
                    break
        if not inferred_speciality:
            for sp in cat["specialities"]:
                if sp.lower() in q_low:
                    inferred_speciality = sp
                    break
        if not inferred_speciality:
            for kw, mapped_sp in _SYMPTOM_NAV_HINTS.items():
                if re.search(rf"\b{re.escape(kw)}\b", q_low):
                    inferred_speciality = mapped_sp
                    symptom_suggested = True
                    break
        if not inferred_provider:
            for prov in cat["insurance_providers"]:
                # Match full name or distinctive first two words
                first_two = " ".join(prov.lower().split()[:2])
                if prov.lower() in q_low or (len(first_two) >= 6 and first_two in q_low):
                    inferred_provider = prov
                    break
        if "emergency" in q_low or "er " in q_low:
            emergency_only = True

    matches: list[dict[str, Any]] = []
    conditional_matches: list[dict[str, Any]] = []

    for h in cat["hospitals"]:
        if emergency_only and not h["emergency_available"]:
            continue
        if inferred_city and inferred_city.lower() not in (h["city"].lower(), h["emirate"].lower(), h["area"].lower()):
            continue
        if inferred_speciality and not any(inferred_speciality.lower() in sp.lower() for sp in h["specialities"]):
            continue

        matched_coverage = None
        is_conditional = False
        if inferred_provider:
            cov_hits = [
                link
                for link in h["insurance_links"]
                if inferred_provider.lower() in link["provider_name"].lower()
                or inferred_provider.lower() in link["plan_name"].lower()
            ]
            if not cov_hits:
                continue
            accepted = [c for c in cov_hits if c.get("coverage_status") == "accepted"]
            conditional = [c for c in cov_hits if c.get("coverage_status") == "conditional"]
            if accepted:
                matched_coverage = accepted[0]
            elif conditional:
                matched_coverage = conditional[0]
                is_conditional = True
            else:
                continue

        # Free-text keyword match if user typed a hospital/area name not covered by structured filters
        text_score = 0.0
        if q_low:
            haystack = f"{h['hospital_name']} {h['city']} {h['area']} {h['description']} {' '.join(h['specialities'])}".lower()
            q_tokens = [t for t in re.findall(r"[a-z0-9]+", q_low) if len(t) >= 3]
            if q_tokens:
                text_score = round(sum(1 for t in q_tokens if t in haystack) / len(q_tokens), 3)

        dist_km = None
        if latitude is not None and longitude is not None and h["latitude"] is not None and h["longitude"] is not None:
            dist_km = _haversine_km(latitude, longitude, float(h["latitude"]), float(h["longitude"]))

        entry = {
            "hospital_id": h["hospital_id"],
            "hospital_name": h["hospital_name"],
            "hospital_type": h["hospital_type"],
            "city": h["city"],
            "emirate": h["emirate"],
            "area": h["area"],
            "address": h["address"],
            "phone_number": h["phone_number"],
            "emergency_available": h["emergency_available"],
            "specialities": h["specialities"],
            "matched_coverage": (
                {
                    "provider_name": matched_coverage["provider_name"],
                    "plan_name": matched_coverage["plan_name"],
                    "coverage_status": matched_coverage["coverage_status"],
                    "direct_billing_available": matched_coverage.get("direct_billing_available"),
                    "preauthorization_required": matched_coverage.get("preauthorization_required"),
                    "coverage_notes": matched_coverage.get("coverage_notes"),
                }
                if matched_coverage
                else None
            ),
            "straight_line_distance_km": dist_km,
            "relevance_score": text_score,
            "is_synthetic": True,
            "verification_status": "unverified",
        }
        if is_conditional:
            conditional_matches.append(entry)
        else:
            matches.append(entry)

    def _sort_key(item: dict[str, Any]):
        dist = item["straight_line_distance_km"]
        return (
            dist if dist is not None else float("inf"),
            -item["relevance_score"],
            item["hospital_id"],
        )

    matches.sort(key=_sort_key)
    conditional_matches.sort(key=_sort_key)

    notices = [copy["warning"]]
    if emergency_detected:
        notices.insert(0, copy["emergency"])
    if symptom_suggested:
        notices.append(copy["navigation"])
    if latitude is not None and longitude is not None:
        notices.append(copy["distance"])
    if conditional_matches:
        notices.append(copy["conditional"])

    return {
        "module": "module_a_hospital_finder",
        "data_mode": "synthetic_local_json_fixtures_30_uae_hospitals",
        "language": lang,
        "emergency_detected": emergency_detected,
        "parsed_filters": {
            "query": q_clean,
            "city": inferred_city,
            "speciality": inferred_speciality,
            "symptom_navigation_suggestion": symptom_suggested,
            "insurance_provider": inferred_provider,
            "emergency_only": emergency_only,
        },
        "notices": notices,
        "confirmed_match_count": len(matches),
        "conditional_match_count": len(conditional_matches),
        "results": matches[:top_k],
        "conditional_results": conditional_matches[:top_k],
    }
