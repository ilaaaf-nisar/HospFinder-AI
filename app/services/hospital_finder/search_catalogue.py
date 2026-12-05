"""Search catalogue and controlled entity resolution from the isolated database."""

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from sqlalchemy import text
from app.services.hospital_finder.transcript_normalization import normalize_transcript


def normalize(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    value = "".join(c for c in value if unicodedata.category(c) != "Mn" and c != "ـ")
    value = value.translate(str.maketrans("أإآٱى", "ااااي"))
    return " ".join(re.findall(r"[^\W_]+", value, re.UNICODE))


@dataclass(frozen=True)
class Entry:
    key: int
    name: str
    aliases: tuple[str, ...] = ()
    provider: int | None = None
    network: str | None = None
    city: str | None = None
    area: str | None = None

    @property
    def terms(self):
        return tuple(dict.fromkeys(normalize(normalize_transcript(value))
                                   for value in (self.name, *self.aliases) if value))


ARABIC_SPECIALITIES = {
    "Cardiology": ("أمراض القلب", "طب القلب", "القلب"),
    "Paediatrics": ("طب الأطفال", "قسم الأطفال"),
    "Orthopaedics": ("جراحة العظام", "طب العظام", "العظام"),
    "Nephrology": ("طب الكلى", "أمراض الكلى"),
    "Endocrinology": ("طب الغدد الصماء", "الغدد الصماء"),
    "Physical Medicine and Rehabilitation": ("الطب الطبيعي وإعادة التأهيل", "إعادة التأهيل"),
    "Emergency Medicine": ("طب الطوارئ", "قسم الطوارئ"),
    "Gastroenterology": ("أمراض الجهاز الهضمي", "الجهاز الهضمي"),
}
ARABIC_CITIES = {"Abu Dhabi": ("أبو ظبي", "أبوظبي"), "Al Ain": ("العين",),
                 "Madinat Zayed": ("مدينة زايد",)}
ARABIC_AREAS = {"Al Zahiyah": ("الزاهية",), "Al Khalidiyah": ("الخالدية",),
                "Al Mushrif": ("المشرف",), "Musaffah": ("مصفح",)}


class Catalogue:
    def __init__(self, entries):
        self.entries = entries

    @classmethod
    def load(cls, conn, source):
        specialities = conn.execute(text("""
            SELECT speciality_id, speciality_name, speciality_name_ar, aliases
            FROM public.specialities WHERE is_active ORDER BY speciality_id
        """)).all()
        providers = conn.execute(text("""
            SELECT p.provider_id, p.provider_name, p.provider_name_ar, p.aliases
            FROM public.insurance_providers p JOIN public.data_sources d USING (source_id)
            WHERE p.is_active AND d.source_url = :source AND p.last_verified_at IS NULL
            ORDER BY p.provider_id
        """), {"source": source}).all()
        provider_ids = [row[0] for row in providers]
        plans = conn.execute(text("""
            SELECT p.plan_id, p.plan_name, p.aliases, p.provider_id, p.network_name
            FROM public.insurance_plans p JOIN public.data_sources d USING (source_id)
            WHERE p.is_active AND p.provider_id = ANY(:providers)
              AND d.source_url = :source AND p.last_verified_at IS NULL ORDER BY p.plan_id
        """), {"providers": provider_ids, "source": source}).all()
        locations = conn.execute(text("""
            SELECT DISTINCT l.location_id, l.city, l.area FROM public.locations l
            JOIN public.hospitals h USING (location_id)
            JOIN public.data_sources d ON h.source_id = d.source_id
            WHERE d.source_url = :source AND h.is_active
              AND h.verification_status <> 'verified' AND h.last_verified_at IS NULL
            ORDER BY l.location_id
        """), {"source": source}).all()
        hospitals = conn.execute(text("""
            SELECT h.hospital_id, h.hospital_name, h.hospital_name_ar, l.city, l.area
            FROM public.hospitals h JOIN public.data_sources d ON h.source_id = d.source_id
            LEFT JOIN public.locations l ON h.location_id = l.location_id
            WHERE d.source_url = :source AND h.is_active AND h.verification_status <> 'verified'
              AND h.last_verified_at IS NULL AND d.last_verified_at IS NULL
            ORDER BY h.hospital_id
        """), {"source": source}).all()

        entries = {
            "hospital": [Entry(id_, name, (ar,), city=city, area=area) for id_, name, ar, city, area in hospitals],
            "speciality": [Entry(id_, name, (*aliases, ar, *ARABIC_SPECIALITIES.get(name, ())))
                           for id_, name, ar, aliases in specialities],
            "provider": [Entry(id_, name, (*aliases, ar)) for id_, name, ar, aliases in providers],
            "plan": [Entry(id_, name, tuple(aliases), provider, network)
                     for id_, name, aliases, provider, network in plans],
            # Networks are scoped by the plan's provider and resolved again with the plan.
            "network": [Entry(id_, network, provider=provider, network=network)
                        for id_, _, _, provider, network in plans if network],
            "city": [Entry(id_, name, ARABIC_CITIES.get(name, ()))
                     for name, id_ in {city: id_ for id_, city, _ in locations}.items()],
            "area": [Entry(id_, area, ARABIC_AREAS.get(area, ()), city=city)
                     for id_, city, area in locations],
        }
        return cls(entries)

    def mentions(self, query, kind):
        spans = []
        for term in {term for item in self.entries.get(kind, ()) for term in item.terms if len(term) >= (2 if kind == "speciality" else 3)}:
            clitic = r"[لوبف]?" if re.match(r"[\u0600-\u06ff]", term) else ""
            for match in re.finditer(rf"(?<!\w){clitic}{re.escape(term)}(?!\w)", query):
                spans.append((match.start(), match.end(), term))
        spans.sort(key=lambda span: (span[0], -(span[1] - span[0]), span[2]))
        return list(dict.fromkeys(term for start, end, term in spans if not any(
            left <= start and end <= right and right - left > end - start
            for left, right, _ in spans
        )))

    def candidates(self, kind, provider=None, city=None, network=None):
        return [entry for entry in self.entries.get(kind, ())
                if (provider is None or kind not in ("plan", "network") or entry.provider == provider)
                and (city is None or kind != "area" or entry.city == city)
                and (network is None or kind != "plan" or entry.network == network)]

    def resolve(self, conn, value, entries):
        key = normalize(normalize_transcript(value))
        exact = [entry for entry in entries if key in entry.terms]
        if exact or len(key) < 4:
            return exact, []
        aliases = sorted({term for entry in entries for term in entry.terms if len(term) >= 4})
        if not aliases:
            return [], []
        # Fuzzy candidates are suggestions only. The user must confirm the actual entity.
        similar = conn.execute(text("""
            SELECT alias FROM unnest(CAST(:aliases AS text[])) AS alias
            WHERE greatest(similarity(alias, :name), word_similarity(:name, alias)) >= 0.40
              AND abs(length(alias) - length(:name)) <= greatest(3, length(:name) / 3)
            ORDER BY greatest(similarity(alias, :name), word_similarity(:name, alias)) DESC, alias LIMIT 5
        """), {"aliases": aliases, "name": key}).scalars().all()
        spelling = sorted(
            ((SequenceMatcher(None, key, alias, autojunk=False).ratio(), alias) for alias in aliases),
            key=lambda item: (-item[0], item[1]),
        )
        ranked = list(dict.fromkeys([alias for score, alias in spelling if score >= 0.72] + similar))
        return [], list(dict.fromkeys(entry.name for alias in ranked for entry in entries if alias in entry.terms))[:5]

