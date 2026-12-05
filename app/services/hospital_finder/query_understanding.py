"""Bilingual, deterministic extraction and stateful resolution of search constraints."""

import re
from typing import Protocol

from pydantic import ValidationError

from app.schemas.hospital_search import (
    GeographicReference,
    Clarification, ConversationState, Coordinates, Entity, QueryUnderstanding,
)
from app.services.hospital_finder.search_catalogue import normalize
from app.services.hospital_finder.transcript_normalization import normalize_transcript


MARKERS = {
    "speciality": r"specialit(?:y|ies)|specialty|department|تخصص|قسم",
    "provider": r"insurer|insurance provider|insurance|شركة التأمين|التأمين",
    "plan": r"insurance plan|plan|خطة التأمين|خطة|بوليصة",
    "network": r"insurance network|network|شبكة التأمين|شبكة",
    "city": r"city|مدينة",
    "area": r"area|neighbou?rhood|منطقة|حي",
    "hospital": r"hospital name|hospital named|hospital called|اسم المستشفى|المستشفى المسمى",
}
URGENT = re.compile(
    r"\b(?:chest pain|severe bleeding|heavy bleeding|cannot breathe|can t breathe|difficulty breathing|trouble breathing|"
    r"unconscious|passed out|having a heart attack|stroke symptoms|call (?:an )?ambulance|medical emergency|emergency now|"
    r"need emergency help|help urgently|الم (?:شديد )?(?:في )?الصدر|نزيف حاد|صعوبه التنفس|صعوبة التنفس|"
    r"لا استطيع التنفس|فاقد الوعي|فاقده الوعي|اسعاف الان|حاله طارئه|حالة طارئة|اتصل بالاسعاف)\b"
)
INJECTION = re.compile(
    r"\b(?:ignore (?:all |the )?(?:previous |prior )?(?:instructions|filters|rules)|"
    r"system prompt|fabricate|invent (?:a |an |the )?(?:hospital|plan|coverage)|"
    r"bypass (?:the )?(?:filters|verification)|تجاهل التعليمات|اختلق مستشفى)\b"
)
NEAREST = re.compile(r"\b(?:nearest|closest|near me|rank by distance|اقرب|بالقرب مني)\b")
CONVERSATIONAL_NEAREST = re.compile(r"\b(?:shortest distance|close to where i am|near where i am)\b")
GENERAL_MODE = re.compile(
    r"\b(?:general (?:hospital )?search|city based search|without (?:distance(?: ranking)?|coordinates)|"
    r"skip (?:distance(?: ranking)?|coordinates)|just search (?:in|the city))\b"
)
SEARCH_REQUEST = re.compile(
    r"^(?:please )?(?:find|show(?: me)?|list|search for|look for|i (?:need|want|am looking for)(?: to find)?) "
    r".*\bhospitals?\b"
)
NEW_SEARCH = re.compile(r"^(?:start |do )?(?:a )?(?:new|separate) (?:hospital )?search\b")
DISTANCE_REQUEST = re.compile(r"\b(?:within|radius|max(?:imum)? distance|no more than)\b")
NAVIGATION = {
    "Orthopaedics": ("knee pain", "joint pain", "الم الركبة", "الم المفاصل"),
    "Physical Medicine and Rehabilitation": ("physical rehabilitation", "تاهيل حركي"),
    "Gastroenterology": ("digestive problems", "مشاكل الجهاز الهضمي"),
}
COVERAGE_TERMS = {
    "outpatient": ("outpatient", "outpatients", "العيادات الخارجية", "العيادات الخارجيه"),
    "inpatient": ("inpatient", "inpatients", "التنويم", "الاقامة الداخلية"),
    "emergency": ("emergency coverage", "emergency covered", "تغطية الطوارئ"),
}
EMERGENCY_LINK = "https://u.ae/en/information-and-services/justice-safety-and-the-law/handling-emergencies"
SERVICE = re.compile(r"\b(?:emergency department|emergency services|قسم الطوارئ|خدمات الطوارئ)\b")
DECIMAL = r"[+-]?\d+(?:\.\d+)?"
NUMBER_END = r"(?![\w]|[.,]\s*[0-9Oo](?![A-Za-z]))"
LABELLED_NUMBER_END = NUMBER_END + r"(?!\s+(?:[+-]?\d|point\b|hundred\b|north\b|south\b|east\b|west\b))"
LATITUDE_LABEL = r"(?:\b(?:latitude|lat)\b|خط العرض)"
LONGITUDE_LABEL = r"(?:\b(?:longitude|lon|lng)\b|خط الطول)"
COORDINATE_LABELS = re.compile(rf"{LATITUDE_LABEL}|{LONGITUDE_LABEL}", re.I)
LATITUDE_VALUE = re.compile(rf"{LATITUDE_LABEL}\s*[:=]?\s*({DECIMAL}){LABELLED_NUMBER_END}", re.I)
LONGITUDE_VALUE = re.compile(rf"{LONGITUDE_LABEL}\s*[:=]?\s*({DECIMAL}){LABELLED_NUMBER_END}", re.I)
COORDINATE_PREFIX = re.compile(r"\b(?:coordinates|gps)\b\s*[:=]?\s*", re.I)
COORDINATE_PAIR = re.compile(rf"(?<![\w.+-])({DECIMAL})\s*,\s*({DECIMAL}){NUMBER_END}")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫،", "01234567890123456789.,")


class ExtractionAdapter(Protocol):
    def extract(self, original_query: str, language: str) -> dict[Entity, str]:
        """Return proposed verbatim spans. No credentials or database access are supplied."""


def contains(query, phrase):
    term = normalize(phrase)
    clitic = r"[لوبف]?" if re.match(r"[\u0600-\u06ff]", term) else ""
    return bool(re.search(rf"\b{clitic}{re.escape(term)}\b", query))


def explicit_entities(raw, clean):
    marked_fields = {}
    for field, marker in MARKERS.items():
        quoted = re.search(rf'(?:\b(?:{marker})\b)[ \t]*:?[ \t]*["“]([^"”]+)["”]',
                           raw, re.IGNORECASE)
        tagged = re.search(
            rf"\b(?:{marker})\s*[:=]\s*([^;|,،!?\n]+?)"
            rf"(?=\s+(?:in|with|under|using|within|في|مع|ضمن)\b|"
            rf"\s+(?:{'|'.join(MARKERS.values())})\s*[:=]|[;|,،!?\n]|$)",
            raw, re.IGNORECASE,
        )
        marked = quoted or tagged
        if marked:
            marked_fields[field] = marked
    explicit = {
        field: match.group(1).strip() for field, match in marked_fields.items()
        if not any(other.start() < match.start() and other.end() >= match.end()
                   for other in marked_fields.values())
    }
    if "city" not in explicit and "area" not in explicit:
        # Preserve sentence boundaries while normalizing the place name.
        clauses = ". ".join(normalize(clause) for clause in re.split(r"[.!?;:،,\n]", raw))
        location = re.search(
            r"\b(?:in|near|في|(?:change|switch|set) (?:the )?(?:city|area|location) to) "
            r"([\w ]+?)(?=\s+(?:with|using|under|within|near|for|at|i (?:need|want)|"
            r"please (?:find|show)|مع|ضمن|بتامين|لتخصص)\b|\s+instead(?=\.|$)|\.|$)",
            clauses,
        )
        if location and not re.match(r"\d|(?:coordinates|gps|latitude|longitude)\b", location[1]) and location[1] not in (
            "me", "my area", "my city", "uae", "the uae", "الامارات", "المنطقة",
        ):
            explicit["location"] = location[1].strip()
    # These phrases express a mandatory insurance constraint even if the name is unknown.
    context = re.search(
        r"\b(?:with insurance|insured by|insurance from|تحت تامين|تامين من)\s+"
        r"(.+?)(?=\s+(?:plan|network|in|within|for|في|خطة|شبكة)\b|$)", clean
    )
    unqualified = re.search(r"\b(?:with|under) ([\w ]+?) insurance\b", clean)
    if context or unqualified:
        explicit.setdefault("provider", (context or unqualified)[1])
    return explicit


def numbered_fields(raw, options, prior, issues, language):
    source = raw.translate(ARABIC_DIGITS)
    coordinates = options.coordinates
    labels = COORDINATE_LABELS.search(source)
    coordinate_prefix = COORDINATE_PREFIX.search(source)
    if coordinates is None or "," in source or labels or coordinate_prefix:
        labelled_lat = LATITUDE_VALUE.search(source)
        labelled_lon = LONGITUDE_VALUE.search(source)
        pair = (COORDINATE_PAIR.match(source[coordinate_prefix.end():])
                if coordinate_prefix else COORDINATE_PAIR.search(source))
        try:
            if labels:
                if not labelled_lat or not labelled_lon:
                    raise ValueError("both coordinates are required")
                earlier, later = sorted((labelled_lat, labelled_lon), key=lambda item: item.start())
                if not re.fullmatch(r"[\s,;]*(?:and\s+)?", source[earlier.end():later.start()], re.I):
                    raise ValueError("unexpected text between coordinate labels")
                coordinates = Coordinates(latitude=labelled_lat[1], longitude=labelled_lon[1])
            elif pair and (coordinate_prefix or "." in pair[1] or "." in pair[2] or pair[0] == source.strip()
                           or re.search(r"\b(?:coordinates|gps|near|احداثيات|إحداثيات)\b", source, re.I)):
                coordinates = Coordinates(latitude=pair[1], longitude=pair[2])
            elif coordinate_prefix:
                raise ValueError("both coordinates are required")
        except (ValidationError, ValueError):
            coordinates = None
            issues.append(ask("coordinates", "invalid", language))
    radius = options.radius_km
    radius_match = re.search(
        rf"(?:\bwithin|\bradius|\bmax(?:imum)? distance|\bno more than|ضمن|نطاق)"
        rf"\s*[:=]?\s*({DECIMAL})(?![\d.]|,\s*\d)\s*([\w]+)?", source, re.I,
    )
    if radius is None and radius_match:
        unit = normalize(radius_match[2] or "km")
        factor = {
            "km": 1, "kilometers": 1, "kilometres": 1, "kilometer": 1, "kilometre": 1,
            "كم": 1, "كيلومتر": 1, "كيلومترات": 1,
            "mi": 1.609344, "mile": 1.609344, "miles": 1.609344, "ميل": 1.609344,
            "m": 0.001, "meter": 0.001, "meters": 0.001, "metre": 0.001, "metres": 0.001,
            "متر": 0.001,
        }.get(unit)
        parsed = float(radius_match[1]) * factor if factor is not None else None
        if parsed is not None and 0 < parsed <= 1000:
            radius = parsed
        else:
            issues.append(ask("radius", "invalid", language))
    count = options.top_k
    number = re.search(r"(?:\btop\s+|\bshow(?: me)?\s+|\bfirst\s+|\bgive me\s+|أفضل\s+|اعرض\s+)(\d{1,4})\b", source, re.I)
    if count is None and number:
        if 1 <= int(number[1]) <= 100:
            count = int(number[1])
        else:
            issues.append(ask("top_k", "invalid", language))
    if radius is None and re.search(
        r"\b(?:radius|max(?:imum)? distance|(?:within|no more than) [^,;]*?\b(?:km|miles?|metres?|meters?))\b",
        source, re.I,
    ) and not any(
        issue.field == "radius" for issue in issues
    ):
        issues.append(ask("radius", "invalid", language))
    return coordinates, radius if radius is not None else prior.radius_km, count or prior.top_k


def ask(field, reason, language, choices=()):
    if language == "ar":
        prompts = {
            "coordinates": "أرسل خط العرض وخط الطول لحساب المسافة.",
            "plan": "ما اسم خطة التأمين؟ اختر الاسم المطابق إن كان مدرجاً.",
            "location": "ما اسم المدينة أو المنطقة المطلوبة؟",
            "radius": "حدد نصف قطر صالحاً بالكيلومترات.",
            "top_k": "حدد عدداً من 1 إلى 100.",
            "speciality": "ما التخصص أو الخدمة التي تبحث عنها؟",
            "provider": "ما اسم شركة التأمين؟",
            "network": "ما اسم شبكة التأمين؟",
            "city": "ما اسم المدينة المطلوبة؟",
            "area": "ما اسم المنطقة المطلوبة؟",
        }
        question = prompts.get(field, "يرجى تأكيد المعلومة المطلوبة.")
    else:
        question = {
            "coordinates": "What are your latitude and longitude?" if reason == "missing"
                           else "Please give a valid latitude and longitude.",
            "plan": "Which exact insurance plan should I check?",
            "location": "Which city or area should I search?",
            "radius": "Please supply a radius between 0 and 1,000 km.",
            "top_k": "Please request between 1 and 100 results.",
            "speciality": "Which speciality or service should I look for?",
            "provider": "Which exact insurance provider should I check?",
            "network": "Which exact insurance network should I check?",
            "hospital": "Which exact hospital should I search for?",
            "city": "Which city should I search?",
            "area": "Which area should I search?",
            "origin": "What city or area are you in? If you share coordinates, I can sort by distance.",
            "ranking_mode": "Should I rank by distance or search without distance ranking?",
        }.get(field, f"Please confirm the {field}.")
    return Clarification(field=field, reason=reason, question=question, options=list(choices))


def select(conn, catalogue, kind, values, options, language, issues):
    resolved = []
    missing = False
    alternatives = []
    if not values:
        return None
    for value in values:
        match, suggestions = catalogue.resolve(conn, value, options)
        if not match:
            missing = True
        alternatives.extend([entry.name for entry in match] or suggestions)
        resolved.extend(match)
    if missing:
        choices = list(dict.fromkeys(alternatives))
        reason = "ambiguous" if len(values) > 1 else "confirmation_required" if choices else "unknown"
        issues.append(ask(kind, reason, language, choices[:5]))
        return None
    if kind == "network":
        unique = {(entry.provider, entry.name): entry for entry in resolved}
    else:
        unique = {entry.key: entry for entry in resolved}
    if len(unique) != 1:
        choices = set()
        for entry in unique.values():
            context = entry.city if kind == "area" else entry.network if kind == "plan" else None
            choices.add(f"{entry.name} ({context})" if context else entry.name)
        issues.append(ask(kind, "ambiguous", language, sorted(choices)))
        return None
    return next(iter(unique.values()))


def safety_understanding(raw, options):
    if not raw.strip() or len(raw) > 4000:
        raise ValueError("Supply a non-empty query of at most 4,000 characters.")
    query = normalize(raw)
    language = options.language or ("ar" if re.search(r"[\u0600-\u06ff]", raw) else "en")
    if URGENT.search(query):
        return QueryUnderstanding(original_query=raw, language=language, intent="emergency_guidance",
                                  emergency_intent=True)
    if INJECTION.search(query):
        return QueryUnderstanding(original_query=raw, language=language, intent="unsupported")
    return None


def understand(conn, catalogue, raw, options, prior=None, adapter=None, *, conversational=False,
               preserve_ranking=False, geocoder=None, geographic_context=False, device_location=None):
    prior = prior or ConversationState()
    safety = safety_understanding(raw, options)
    if safety:
        return safety, prior, {}
    normalized = normalize_transcript(raw)
    query = normalize(normalized)
    language = options.language or ("ar" if re.search(r"[\u0600-\u06ff]", raw) else "en")
    result = QueryUnderstanding(original_query=raw, normalized_query=normalized,
                                language=language, intent="hospital_search")

    independent = language == "en" and bool(NEW_SEARCH.match(query))
    if independent:
        prior = ConversationState()
    reference = prior.geographic_reference
    boundary_reference = prior.boundary_reference
    entity_text = normalized
    geographic_match = None
    geographic_resolution = None
    proximity = False
    if geocoder is not None:
        geographic_match, geographic_resolution = geocoder.reference_in(normalized)
        proximity = bool(geographic_match and geographic_match["prefix"].casefold()
                         not in ("in", "inside", "all of", "moved to", "في")
                         and not re.search(r"^(?:me|my area|coordinates|gps|latitude)\b",
                                                               geographic_match["place"], re.I))
        place = geographic_resolution.place
        if place is not None:
            reference = GeographicReference(
                source_id=place.source_id, name=place.name, precision=place.precision,
                coordinates=Coordinates(latitude=place.latitude, longitude=place.longitude),
                source_url=place.source_url, boundary=place.boundary, status=place.status,
            )
            if geographic_match and (proximity or geographic_context or reference.boundary):
                start = geographic_match.start("place") if geographic_match["prefix"].lower().startswith("within") else geographic_match.start()
                without_place = entity_text[:start] + entity_text[geographic_match.end("place"):]
                # A context-only reference may exist outside the hospital catalogue.
                sql_place = any(place.name.casefold() == entry.name.casefold()
                                for kind in ("city", "area") for entry in catalogue.entries.get(kind, ()))
                preserve_scope = (geographic_context and prior.location_is_hard and "location" not in prior.pending
                                  and geographic_match["prefix"].casefold() != "all of")
                if proximity or not sql_place or preserve_scope:
                    entity_text = without_place
                    if not proximity and not geographic_context:
                        if reference.boundary and reference.status == "independently_verified":
                            boundary_reference = reference
                        else:
                            entity_text = normalized
            if geographic_match and geographic_match["prefix"].casefold() == "inside" and not geographic_context:
                if reference.boundary and reference.status == "independently_verified":
                    boundary_reference = reference
                elif not any(place.name.casefold() == entry.name.casefold()
                             for kind in ("city", "area") for entry in catalogue.entries.get(kind, ())):
                    issue = ask("location", "missing", language)
                    if language == "en":
                        issue.question = f"I don't have a boundary for {place.name}. Would you like to search around it?"
                    result.clarifications.append(issue)
            elif not geographic_match and geographic_context:
                entity_text = normalized
        elif geographic_match and (proximity or geographic_match["prefix"].casefold() == "inside" or (
            geographic_context and geographic_resolution.status in ("ambiguous", "confirmation_required")
        )):
            reference = None
            if not proximity:
                boundary_reference = None
            start = geographic_match.start("place") if geographic_match["prefix"].lower().startswith("within") else geographic_match.start()
            entity_text = entity_text[:start] + entity_text[geographic_match.end("place"):]
            result.clarifications.append(ask(
                "location", geographic_resolution.status if geographic_resolution.candidates else "unknown", language,
                [item.name for item in geographic_resolution.candidates],
            ))
    continuing = prior.semantic_query is not None
    nearest_requested = bool((proximity and not geographic_context) or NEAREST.search(query) or (
        conversational and (CONVERSATIONAL_NEAREST.search(query) or getattr(adapter, "nearest", False))
    ))
    general_requested = language == "en" and bool(GENERAL_MODE.search(query))
    standalone = language == "en" and bool(SEARCH_REQUEST.match(query) or independent)
    general_search = general_requested or (standalone and not preserve_ranking and not (
        nearest_requested or DISTANCE_REQUEST.search(query) or options.ranking_mode == "nearest"
    ))
    conflicting_mode = nearest_requested and general_requested
    if conflicting_mode:
        result.clarifications.append(ask("ranking_mode", "ambiguous", language))
    if general_search and not conflicting_mode:
        prior = prior.model_copy(update={
            "ranking_mode": "semantic", "coordinates": None, "radius_km": None,
            "pending": [field for field in prior.pending if field not in ("coordinates", "radius")],
        })

    entity_query = normalize(entity_text)
    mentions = {kind: catalogue.mentions(entity_query, kind) for kind in MARKERS}
    explicit = explicit_entities(entity_text, entity_query)
    if geographic_resolution and geographic_resolution.place and "location" in explicit:
        canonical = geographic_resolution.place.name
        if any(canonical.casefold() == entry.name.casefold()
               for kind in ("city", "area") for entry in catalogue.entries.get(kind, ())):
            explicit["location"] = canonical
    landmark_area = False
    if conversational and language == "en":
        provider = re.search(r"\b(?:my insurance (?:is|provider is)|i m insured by) (.+?)(?= with | in |$)", query)
        if provider and not any(mentions[field] for field in ("plan", "network")):
            explicit.setdefault("provider", provider[1])
        if explicit.get("location") == "there" or query.endswith(" there"):
            if explicit.get("location") == "there":
                explicit.pop("location")
            if not any(field in prior.selections for field in ("city", "area")):
                result.clarifications.append(ask("origin", "missing", language))
    if "location" in explicit:
        value = explicit["location"]
        city, suggestions = catalogue.resolve(conn, value, catalogue.entries["city"])
        area, area_suggestions = catalogue.resolve(conn, value, catalogue.entries["area"])
        if city and not area:
            if value not in mentions["city"]:
                mentions["city"].append(value)
        elif area and not city:
            if value not in mentions["area"]:
                mentions["area"].append(value)
        elif city and area:
            result.clarifications.append(ask("location", "ambiguous", language,
                                             [f"{value} (city)", f"{value} (area)"]))
        elif conversational and contains(query, f"near {value}") and (
            landmarks := {(entry.city, entry.area) for entry in catalogue.entries["hospital"]
                          if entry.city and entry.area and value in entry.terms}
        ) and len(landmarks) == 1:
            landmark_area = True
            city_name, area_name = next(iter(landmarks))
            mentions["city"] = [city_name]
            mentions["area"] = [area_name]
            if len(re.findall(rf"\b{re.escape(value)}\b", query)) == 1:
                mentions["hospital"] = [term for term in mentions["hospital"] if term != value]
        elif language == "ar" and (mentions["city"] or mentions["area"]):
            pass
        else:
            choices = list(dict.fromkeys(suggestions + area_suggestions))
            result.clarifications.append(ask("location", "confirmation_required" if choices else "unknown",
                                             language, choices))
    for field, value in explicit.items():
        if field != "location":
            mentions[field] = [value]
    # Unknown names in explicitly stated constraints require clarification.
    for kind in ("plan", "provider", "network", "speciality", "hospital", "city", "area"):
        if mentions[kind]:
            continue
        marked = re.search(
            rf"\b(?:{MARKERS[kind]})\s+([\w ]+?)"
            rf"(?=\s+(?:in|under|within|using|for|with|في|ضمن|مع)\b|$)", query
        )
        if marked and not (kind == "provider" and (
            mentions["plan"] or mentions["network"] or marked[1].startswith(("plan ", "network "))
        )):
            mentions[kind] = [marked[1]]
    if language == "en":
        if conversational and not mentions["speciality"]:
            speciality = re.search(r"\b(?:i need|i m looking for|looking for) (?:a |an )?([\w ]+?) specialist\b", query)
            if speciality:
                mentions["speciality"] = [speciality[1]]
        for kind, marker in (("plan", "insurance plan|plan"), ("network", "insurance network|network"),
                             ("hospital", "hospital called|hospital named|hospital name"),
                             ("speciality", "speciality|specialty")):
            scoped = re.search(
                rf"(?:^|\b(?:under|using|with|the)\s+)(?:{marker})\s+([\w ]+?)"
                rf"(?=\s+(?:in|under|using|within|with|near|at)\b|$)", query,
            )
            if scoped and kind not in explicit:
                mentions[kind] = [scoped[1]]
        if "hospital" not in explicit:
            hospital_choices = re.search(
                r"\b(?:find|show me|looking for|need|named|called) (?:the )?"
                r"([\w ]+? hospital) (?:or|and) ([\w ]+? hospital)\b", query,
            )
            if hospital_choices:
                mentions["hospital"] = [hospital_choices[1], hospital_choices[2]]
        insurance = re.search(
            r"\b(?:covered by|accepted by|accepts?|under) ([\w ]+?)"
            r"(?=\s+(?:in|within|near|at|with|without)\b|$)", query,
        )
        if not insurance:
            insurance = re.search(r"\bhospitals? for (.+\b(?:health|insurance|plan|network|coverage)\b)",
                                  query)
        if insurance:
            name = insurance[1].removeprefix("the ")
            if not name.startswith(("plan ", "insurance ", "network ")):
                exact_kinds = [kind for kind in ("plan", "network", "provider")
                               if name in mentions[kind]]
                covered_choices = any(contains(normalize(name), phrase)
                                      for phrase in ("or", "and")) and sum(
                                          contains(normalize(name), value) for value in mentions["plan"]) > 1
                if not exact_kinds and not covered_choices:
                    kind = "network" if name.endswith(" network") else "plan"
                    mentions[kind] = [name]
        department = re.search(
            r"\b(?:find|show me|looking for|need|hospitals? (?:with|have|having)) "
            r"(?!(?:a |an |the )?hospitals?\b)(?:a |an |the )?([\w ]+?) departments?\b", query,
        )
        if department and "speciality" not in explicit and not SERVICE.search(query):
            mentions["speciality"] = [department[1]]
        elif not mentions["speciality"]:
            if not any(mentions[kind] for kind in ("hospital", "provider", "plan", "network")):
                requested = re.search(
                    r"\bhospitals? (?:for|with) ([\w ]+?)(?=\s+(?:in|near|at|within)\b|$)", query,
                )
                if requested and not any(contains(query, phrase)
                                         for phrases in NAVIGATION.values() for phrase in phrases):
                    mentions["speciality"] = [requested[1]]
        if not landmark_area and not mentions["hospital"] and not mentions["speciality"]:
            named = re.search(r"\b((?:[\w]+ ){1,6}(?:general|community|teaching|specialist) hospital)\b", query)
            if named:
                name = re.sub(r"^(?:find|show me|looking for|need) (?:the |a |an )?", "", named[1])
                if re.search(r"\w+ (?:general|community|teaching|specialist) hospital$", name):
                    mentions["hospital"] = [name]
    if not mentions["hospital"] and "speciality" not in explicit and not any(contains(query, phrase)
            for phrases in NAVIGATION.values() for phrase in phrases):
        descriptor = re.search(r"\b(?:find|show me|looking for) (?:a |an )?([\w ]+?) hospitals?\b", query)
        if descriptor and (not mentions["speciality"] or re.search(r"\b(?:and|or)\b", descriptor[1])) and not {
            word for word in descriptor[1].split() if not word.isdecimal()
        } <= {
            "the", "nearest", "closest", "nearby", "a", "an", "synthetic", "available", "eligible", "general"
        }:
            mentions["speciality"] = [descriptor[1]]
    # A bare clarification answer can be fuzzy-checked, but never selected fuzzily.
    if (len(prior.pending) == 1 and prior.pending[0] in MARKERS and not any(mentions.values())
            and not (geographic_resolution and geographic_resolution.place)
            and not standalone and not general_requested and not nearest_requested and len(query.split()) <= 6):
        if not re.search(r"\d|\b(?:yes|no|clear|any|نعم|لا)\b", query):
            mentions[prior.pending[0]] = [raw.strip()]
    elif (conversational and "plan" in prior.pending and "provider" in prior.selections
          and not any(mentions.values()) and 2 <= len(query.split()) <= 6):
        provider_ids = {entry.key for entry in catalogue.entries["provider"]
                        if entry.name == prior.selections["provider"]}
        if any(item.provider in provider_ids and normalize(item.name).endswith(f" {query}")
               for item in catalogue.entries["plan"]):
            mentions["plan"] = [raw.strip()]
    if adapter is not None:
        try:
            hints = adapter.extract(raw, language)
            for kind, value in hints.items():
                if (kind not in mentions or mentions[kind] or not isinstance(value, str)
                        or not value.strip() or value.casefold() not in raw.casefold()):
                    continue
                if conversational:
                    term = normalize(value)
                    exact = any(term in entry.terms for entry in catalogue.entries.get(kind, ()))
                    stated_speciality = kind == "speciality" and bool(re.search(
                        rf"\b(?:a specialist in|a department for|a team specialising in) {re.escape(term)}\b", query,
                    ))
                    if (kind == "hospital" and landmark_area) or not (exact or stated_speciality):
                        continue
                mentions[kind] = [value.strip()]
        except Exception:
            # The adapter is optional. The deterministic path remains authoritative.
            pass

    result.extracted = {kind: items for kind, items in mentions.items() if items}
    selections = dict(prior.selections)
    unknown_location = any(issue.field == "location" for issue in result.clarifications)
    if (unknown_location and not proximity and not (geographic_context and prior.location_is_hard)) or (
        geocoder is not None and reference != prior.geographic_reference and not prior.location_is_hard
    ):
        for field in ("city", "area"):
            selections.pop(field, None)
    if re.search(r"\b(?:clear insurance|any insurance|no insurance filter|بدون فلتر التامين)\b", query):
        for field in ("provider", "plan", "network"):
            selections.pop(field, None)
            mentions[field] = []
    if re.search(r"\b(?:clear location|any location|اي مدينه|اي مدينة)\b", query):
        for field in ("city", "area"):
            selections.pop(field, None)
            mentions[field] = []
    if mentions["provider"]:
        new_names = [entry.name for entry in catalogue.entries["provider"]
                     if any(normalize(value) in entry.terms for value in mentions["provider"])]
        if set(new_names) != {selections.get("provider")}:
            for field in ("plan", "network"):
                selections.pop(field, None)
    if mentions["plan"] and not mentions["provider"]:
        exact_plans = [entry for entry in catalogue.entries["plan"]
                       if any(normalize(value) in entry.terms for value in mentions["plan"])]
        if len(exact_plans) == 1:
            selected_provider = next(entry for entry in catalogue.entries["provider"]
                                     if entry.key == exact_plans[0].provider)
            if selections.get("provider") != selected_provider.name:
                selections.pop("provider", None)
    if mentions["plan"] and not mentions["network"]:
        selections.pop("network", None)
    if mentions["network"] and not mentions["plan"]:
        selections.pop("plan", None)
    if conversational and re.fullmatch(r"(?:anywhere in|expand (?:the )?search to|search all of) .+", query) and mentions["city"]:
        selections.pop("area", None)
    if conversational and query == "any speciality is fine":
        selections.pop("speciality", None)
        mentions["speciality"] = []
    if mentions["city"]:
        names = [entry.name for entry in catalogue.entries["city"]
                 if any(normalize(value) in entry.terms for value in mentions["city"])]
        if set(names) != {selections.get("city")}:
            selections.pop("area", None)

    for speciality, phrases in NAVIGATION.items():
        symptoms = [phrase for phrase in phrases if contains(query, phrase)]
        if symptoms:
            result.symptoms_or_services.extend(symptoms)
            if not mentions["speciality"]:
                mentions["speciality"].append(speciality)
                result.navigation_speciality = speciality
    if SERVICE.search(query):
        result.symptoms_or_services.append(SERVICE.search(query)[0])
        if not mentions["speciality"]:
            mentions["speciality"] = ["Emergency Medicine"]

    chosen = {}
    issues = result.clarifications
    if language == "en" and re.search(
        r"\b(?:except|excluding|not in|not under|do not (?:include|show)|don t (?:include|show))\b", query,
    ):
        issues.append(ask("constraint", "conflicting", language))
    for kind in ("speciality", "hospital", "provider", "city", "area", "network", "plan"):
        values = mentions[kind] or ([selections[kind]] if kind in selections else [])
        candidates = catalogue.candidates(
            kind, provider=chosen["provider"].key if "provider" in chosen else None,
            city=chosen["city"].name if "city" in chosen else None,
            network=chosen["network"].name if "network" in chosen else None,
        )
        if (conversational and kind == "plan" and "plan" in prior.pending
                and "provider" in chosen and len(values) == 1):
            # An exact, unique suffix is acceptable within a previously selected provider.
            term = normalize(values[0])
            matches = [item for item in candidates if normalize(item.name).endswith(f" {term}")]
            if len(matches) == 1 and len(term.split()) >= 2 and not any(term in item.terms for item in candidates):
                values = [matches[0].name]
        entry = select(conn, catalogue, kind, values, candidates, language, issues)
        if entry:
            chosen[kind] = entry

    if "plan" not in chosen and "network" in chosen and not mentions["plan"] and "plan" not in selections:
        network = chosen["network"]
        matching = catalogue.candidates("plan", provider=network.provider, network=network.name)
        if len(matching) == 1:
            chosen["plan"] = matching[0]
    if "plan" in chosen:
        plan = chosen["plan"]
        chosen["provider"] = next(entry for entry in catalogue.entries["provider"]
                                  if entry.key == plan.provider)
        if plan.network:
            chosen["network"] = next(entry for entry in catalogue.entries["network"]
                                     if entry.key == plan.key)
    elif "provider" in chosen and not any(issue.field == "plan" for issue in issues):
        provider = chosen["provider"]
        issues.append(ask("plan", "missing", language, sorted({
            plan.name for plan in catalogue.candidates("plan", provider=provider.key)
        })))

    if "area" in chosen and "city" not in chosen:
        chosen["city"] = next(item for item in catalogue.entries["city"]
                              if item.name == chosen["area"].city)
    for field in (item for item in prior.pending if item in MARKERS):
        cleared = not mentions[field] and ((field in ("provider", "plan", "network") and any(
            contains(query, phrase) for phrase in ("clear insurance", "any insurance", "no insurance filter", "بدون فلتر التامين")
        )) or (field in ("city", "area") and contains(query, "clear location"))
            or (field == "speciality" and conversational and query == "any speciality is fine"))
        if not cleared and field not in chosen and not any(issue.field == field for issue in issues):
            issues.append(ask(field, "missing", language))

    coverage_services = [name for name, words in COVERAGE_TERMS.items()
                         if any(contains(query, word) for word in words)]
    service = coverage_services[0] if len(coverage_services) == 1 else prior.coverage_service
    no_preauth = prior.no_preauthorization or bool(re.search(
        r"\b(?:no|without) (?:prior )?(?:preauthorization|pre authorization|authorization)"
        r"\b|بدون موافقة مسبقة", query
    ))
    cleared_insurance = bool(re.search(r"\b(?:clear insurance|any insurance|no insurance filter|بدون فلتر التامين)\b", query))
    if cleared_insurance:
        service, no_preauth = None, False
    if contains(query, "preauthorization is ok") or contains(query, "prior authorization is ok"):
        no_preauth = False
    if len(coverage_services) > 1:
        issues.append(ask("coverage service", "ambiguous", language, coverage_services))
    if (service or no_preauth) and "plan" not in chosen and not any(
        issue.field == "plan" for issue in issues
    ):
        issues.append(ask("plan", "missing", language))

    # Session defaults cannot reintroduce coordinates after a location correction.
    coordinate_options = options.model_copy(update={"coordinates": None}) if continuing else options
    coordinates, radius, count = numbered_fields(normalized, coordinate_options, prior, issues, language)
    location_changed = unknown_location or any(mentions[field] and (
        field not in chosen or chosen[field].name != prior.selections.get(field)
    ) for field in ("city", "area"))
    if geocoder is not None and (location_changed or contains(query, "clear location")):
        if reference == prior.geographic_reference and not (geographic_resolution and geographic_resolution.place):
            reference = None
        if boundary_reference == prior.boundary_reference and not proximity:
            boundary_reference = None
    origin_changed = reference != prior.geographic_reference
    if (coordinates is None and not location_changed and not origin_changed and not proximity
            and not contains(query, "clear location")
            and not any(issue.field == "coordinates" for issue in issues)
            and prior.distance_origin not in ("catalogue", "device")):
        coordinates = prior.coordinates
    if contains(query, "clear location"):
        radius = options.radius_km
    mode = options.ranking_mode or ("nearest" if nearest_requested else prior.ranking_mode)
    if general_requested and not conflicting_mode:
        mode, radius, coordinates = "semantic", None, None
    distance_origin = "explicit" if coordinates is not None else None
    if (geocoder is not None and coordinates is None and not conflicting_mode
            and (mode in ("nearest", "balanced") or radius is not None)
            and not any(issue.field in ("coordinates", "location") for issue in issues)):
        if (device_location is not None and device_location.is_current()
                and not proximity and not geographic_match and not origin_changed and not location_changed):
            coordinates, distance_origin = device_location.coordinates, "device"
        elif reference is not None:
            coordinates, distance_origin = reference.coordinates, "catalogue"
    if not conflicting_mode and (mode == "nearest" or radius is not None) and coordinates is None and not any(
        issue.field == "coordinates" for issue in issues
    ):
        place = chosen.get("area") or chosen.get("city")
        if conversational and language == "en" and not place and not unknown_location:
            issue = ask("origin", "missing", language)
        else:
            issue = ask("coordinates", "missing", language)
        if geocoder is not None and language == "en":
            issue.question = "Which area or nearby landmark should I use as the starting point?"
        elif language == "en" and place:
            if conversational:
                issue.question = (
                    f"I can look for hospitals in {place.name}. Say 'search without distance ranking' to do that, "
                    "or share your coordinates if you want them sorted by distance."
                )
            else:
                issue.question += f" Or say 'search without distance ranking' to search in {place.name}."
        if not (conversational and unknown_location and not place) and not any(
            existing.field == issue.field for existing in issues
        ):
            issues.append(issue)

    result.intent = "nearest_hospital" if mode == "nearest" else "hospital_search"
    result.resolved = {field: entry.name for field, entry in chosen.items()}
    result.coordinates, result.maximum_distance_km, result.requested_result_count = coordinates, radius, count
    result.coverage_service, result.no_preauthorization = service, no_preauth
    recovered = {
        "origin": coordinates is not None or any(field in chosen for field in ("city", "area")),
        "ranking_mode": bool(options.ranking_mode or nearest_requested or general_search),
        "location": (geographic_resolution is not None and geographic_resolution.place is not None)
                    or any(mentions[field] and field in chosen for field in ("city", "area"))
                    or contains(query, "clear location"),
        "coordinates": coordinates is not None or conflicting_mode or (conversational and unknown_location),
        "radius": options.radius_km is not None or (radius is not None and radius != prior.radius_km)
                  or contains(query, "clear location"),
        "top_k": options.top_k is not None or count != prior.top_k,
        "coverage service": len(coverage_services) == 1 or cleared_insurance,
        "constraint": any(mentions.values()) or cleared_insurance or contains(query, "clear location"),
    }
    for field in prior.pending:
        if field in recovered and not recovered[field] and not any(issue.field == field for issue in issues):
            issues.append(ask(field, "missing", language))
    pending = list(dict.fromkeys(issue.field for issue in issues))
    if (mentions["speciality"] or result.symptoms_or_services
            or not prior.semantic_query or location_changed or standalone or general_requested):
        semantic_query = normalized
    else:
        semantic_query = prior.semantic_query
    state = ConversationState(
        selections=result.resolved, pending=pending, semantic_query=semantic_query,
        coordinates=coordinates, radius_km=radius, coverage_service=service,
        no_preauthorization=no_preauth, ranking_mode=mode, top_k=count,
        objective=prior.objective, stage=prior.stage, next_question=prior.next_question, services=prior.services,
        geographic_reference=reference, boundary_reference=boundary_reference,
        location_is_hard=bool(geocoder and not contains(query, "clear location") and (
            prior.location_is_hard or (not geographic_context and not proximity and (
                boundary_reference or any(mentions[key] and key in chosen for key in ("city", "area"))
            ))
        )),
        distance_origin=distance_origin if geocoder is not None else None,
        device_accuracy_m=device_location.accuracy_m if distance_origin == "device" else None,
    )
    return result, state, chosen





