"""Local-first Abu Dhabi place resolution. No network provider is enabled by default."""

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from time import monotonic
import unicodedata
from urllib.parse import urlsplit

from app.utils.geospatial import inspect_coordinates


DEFAULT_CATALOGUE = Path(__file__).resolve().parents[3] / "data/geography/abu_dhabi_places.json"
TYPES = {"region", "city", "district", "neighbourhood", "island", "airport", "mall", "landmark", "commercial", "hospital"}
PRECISION = {"representative_point", "site_point", "address_point", "entrance", "building"}
NAME = re.compile(r"^[^\W_][^\W_ .'-]{0,79}(?:[ .'-]+[^\W_]+){0,11}$", re.UNICODE)
PLACE_PHRASE = re.compile(
    r"\b(?P<prefix>within\s+[+-]?\d+(?:\.\d+)?\s*(?:km|kilomet(?:re|er)s?|miles?|met(?:re|er)s?)\s+of|"
    r"near|inside|all\s+of|moved\s+to|in|around|from|بالقرب من|في)\s+"
    r"(?P<place>[^,;!?\n]+?)(?=\s+(?:under|with|using|for|within|instead|"
    r"without|and\s+i)\b|[.!?,;\n]|$)", re.I,
)


def place_key(value):
    normalized = unicodedata.normalize("NFKD", value).casefold()
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
    normalized = normalized.translate(str.maketrans("أإآٱىـ", "ااااي "))
    return " ".join(re.findall(r"[^\W_]+", normalized))


def check_boundary(boundary):
    if not isinstance(boundary, dict) or boundary.get("type") not in ("Polygon", "MultiPolygon"):
        raise ValueError("Boundary must be WGS84 Polygon or MultiPolygon GeoJSON.")
    polygons = boundary["coordinates"] if boundary["type"] == "MultiPolygon" else [boundary["coordinates"]]
    if not polygons or not all(polygons):
        raise ValueError("Boundary must have at least one polygon and ring.")
    for polygon in polygons:
        for ring in polygon:
            if len(ring) < 4 or ring[0] != ring[-1]:
                raise ValueError("Boundary rings must be closed.")
            for longitude, latitude in ring:
                if not inspect_coordinates(latitude, longitude)["valid"]:
                    raise ValueError("Boundary coordinates must use longitude, latitude within Abu Dhabi screening bounds.")


@dataclass(frozen=True)
class Place:
    source_id: str
    name: str
    name_ar: str | None
    aliases: tuple[str, ...]
    latitude: float
    longitude: float
    kind: str
    precision: str
    source_url: str
    retrieved_on: str
    license: str
    status: str = "source_reported"
    country: str = "UAE"
    emirate: str = "Abu Dhabi"
    city: str | None = None
    area: str | None = None
    parent_id: str | None = None
    boundary: dict | None = None
    verified_on: str | None = None

    def __post_init__(self):
        if not all(isinstance(value, str) and value.strip() for value in
                   (self.source_id, self.name, self.source_url, self.license)):
            raise ValueError("Place name and attributable source evidence are required.")
        source = urlsplit(self.source_url)
        if source.scheme != "https" or not source.hostname or source.username or source.password:
            raise ValueError("A public HTTPS source URL is required.")
        if self.country != "UAE" or self.emirate != "Abu Dhabi" or self.kind not in TYPES or self.precision not in PRECISION:
            raise ValueError("Invalid geographic scope, type, or precision.")
        if not inspect_coordinates(self.latitude, self.longitude)["valid"]:
            raise ValueError(f"Invalid or possibly reversed coordinates for {self.name}.")
        if self.status not in ("source_reported", "independently_verified") or (
            self.status == "independently_verified" and not self.verified_on
        ):
            raise ValueError("Independent verification requires a review date.")
        if date.fromisoformat(self.retrieved_on) > date.today() or (
            self.verified_on and date.fromisoformat(self.verified_on) > date.today()
        ):
            raise ValueError("Source or review date is in the future.")
        if self.boundary is not None:
            check_boundary(self.boundary)

    @property
    def terms(self):
        return {place_key(value) for value in (self.name, self.name_ar, *self.aliases) if value}


@dataclass(frozen=True)
class Resolution:
    status: str
    place: Place | None = None
    candidates: tuple[Place, ...] = ()


def load_places(path=DEFAULT_CATALOGUE):
    payload = json.loads(Path(path).read_bytes())
    if payload.get("dataset") != "abu-dhabi-geographic-catalogue" or payload.get("synthetic") is not False:
        raise ValueError("Expected the sourced Abu Dhabi geographic catalogue.")
    return validate_places(payload["places"])


def validate_places(rows):
    places = tuple(Place(**{**row, "aliases": tuple(row["aliases"])}) for row in rows)
    ids = {place.source_id: place for place in places}
    if len(ids) != len(places):
        raise ValueError("Duplicate geographic source IDs.")
    for place in places:
        seen = {place.source_id}
        parent = place.parent_id
        while parent:
            if parent not in ids or parent in seen:
                raise ValueError(f"Invalid hierarchy for {place.name}.")
            seen.add(parent)
            parent = ids[parent].parent_id
    return places


def load_database_places(conn):
    from sqlalchemy import text

    rows = conn.execute(text("SELECT evidence FROM public.geographic_places ORDER BY source_id")).scalars()
    return validate_places(rows)


class LocalGeocoder:
    """External adapters receive only caller-selected standalone place names.

    The runtime must explicitly inject a licensed adapter and enable it per call.
    Conversational resolution uses the local gazetteer exclusively.
    """

    def __init__(self, places, *, provider=None, provider_enabled=False, ttl_seconds=300, max_cache=256):
        if (provider_enabled and provider is None) or ttl_seconds <= 0 or max_cache < 1:
            raise ValueError("Supply a licensed provider explicitly and positive cache bounds.")
        self.index = defaultdict(list)
        for place in places:
            for term in place.terms:
                self.index[term].append(place)
        self.provider = provider if provider_enabled else None
        self.ttl_seconds, self.max_cache = ttl_seconds, max_cache
        self.cache = OrderedDict()
        self.hits = 0
        self.lookups = 0

    def resolve(self, name, *, allow_provider=False, fuzzy=True):
        if not isinstance(name, str) or len(name) > 120 or not name.strip():
            return Resolution("not_found")
        clean = place_key(name)
        if not clean:
            return Resolution("not_found")
        key = (clean, allow_provider, fuzzy)
        self.lookups += 1
        now = monotonic()
        cached = self.cache.get(key)
        if cached and now - cached[0] < self.ttl_seconds:
            self.hits += 1
            self.cache.move_to_end(key)
            return cached[1]
        result = self._lookup(clean, name, allow_provider, fuzzy)
        if result.status != "provider_unavailable":
            self.cache[key] = (now, result)
            self.cache.move_to_end(key)
            if len(self.cache) > self.max_cache:
                self.cache.popitem(last=False)
        return result

    def _lookup(self, clean, name, allow_provider, fuzzy):
        exact = tuple(self.index.get(clean, ()))
        if exact:
            return Resolution("resolved", exact[0]) if len(exact) == 1 else Resolution("ambiguous", candidates=exact[:5])
        if fuzzy and len(clean) >= 5:
            candidates = {}
            for term, places in self.index.items():
                if abs(len(term) - len(clean)) > 4:
                    continue
                score = SequenceMatcher(None, clean, term, autojunk=False).ratio()
                if score >= .78:
                    for place in places:
                        candidates[place.source_id] = (max(score, candidates.get(place.source_id, (0,))[0]), place)
            if candidates:
                ordered = sorted(candidates.values(), key=lambda item: (-item[0], item[1].source_id))
                best = ordered[0][0]
                return Resolution("confirmation_required", candidates=tuple(place for score, place in ordered[:5]
                                                                             if score >= best - .06))
        if allow_provider and self.provider and NAME.fullmatch(name) and not re.search(
            r"\b(?:insurance|insured|plan|policy|pain|symptoms?|diagnosis|patient|member|i|my|who|with)\b", clean
        ):
            try:
                candidates = tuple(self.provider.lookup(name.strip()))
                if not all(isinstance(place, Place) for place in candidates):
                    raise ValueError("Provider returned an unvalidated place.")
            except (OSError, ValueError, TypeError):
                return Resolution("provider_unavailable")
            if candidates:
                return Resolution("confirmation_required", candidates=candidates[:5])
        return Resolution("not_found")

    def reference_in(self, query):
        """Return a local reference span and candidates without external disclosure."""
        normal = query.strip().rstrip(".?!")
        match = PLACE_PHRASE.search(normal)
        if match:
            name = re.sub(r"^the\s+", "", match["place"].strip(), flags=re.I)
            if place_key(name) in ("me", "my area", "my city", "my location"):
                return None, Resolution("not_found")
            if re.match(r"^(?:[+-]?\d|coordinates\b|gps\b|latitude\b)", name, re.I):
                return None, Resolution("not_found")
            return match, self.resolve(name)
        if place_key(normal) in self.index:
            return None, self.resolve(normal, fuzzy=False)
        return None, Resolution("not_found")

