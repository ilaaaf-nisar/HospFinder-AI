"""Grounded recommendation orchestration, ranking and response formatting."""

from time import perf_counter
from typing import Literal, Protocol

from sqlalchemy import text

from app.database.test_target import require_test_database
from app.schemas.hospital_search import (
    ConversationState, CoverageEvidence, HospitalResult, RecommendationResponse, SearchOptions,
)
from app.services.hospital_finder.embedding_model import EmbeddingError
from app.services.hospital_finder.hospital_documents import SYNTHETIC_SOURCE_URL
from app.services.hospital_finder.hospital_vectors import guard, search_vector
from app.services.hospital_finder.query_understanding import EMERGENCY_LINK, safety_understanding, understand
from app.services.hospital_finder.search_catalogue import Catalogue
from app.services.hospital_finder.structured_retrieval import eligible_hospitals


class ResponseAdapter(Protocol):
    def choose_style(self, response: RecommendationResponse) -> Literal["standard", "compact"]:
        """Select a vetted template. Free-form generated claims are never rendered."""


MESSAGES = {
    "en": {
        "warning": "Fictional, unverified test data. Do not use these results for care or insurance decisions.",
        "distance": "Distances are straight-line geographic distances.",
        "navigation": "The symptom-based speciality is a navigation suggestion, not a diagnosis.",
        "no_geo": "No user coordinates were supplied. Balanced ranking uses semantic relevance alone.",
        "no_semantic": "SQL-only mode. No embedding model was used.",
        "missing_vectors": "Some eligible hospitals lack compatible vectors. They remain eligible and have no semantic score.",
        "results": "Synthetic hospitals matching the requested filters.",
        "clarification": "Please confirm the requested details before searching.",
        "no_results": "No synthetic hospital matches all requested filters. Which constraint would you like to change?",
        "emergency": "If this may be a medical emergency, call your local emergency number now. In the UAE, call 998 for an ambulance.",
        "unsupported": "Please ask for a hospital search using actual speciality, insurance, or location details.",
        "conditional": "Conditional coverage requires confirmation. Conditional matches are counted separately.",
        "undated": "One or both coverage dates are unspecified in the fixture.",
        "unspecified": "The fixture does not specify the exact conditions.",
    },
    "ar": {
        "warning": "هذه بيانات اختبار خيالية وغير موثقة. لا تستخدم النتائج لاتخاذ قرارات العلاج أو التأمين.",
        "distance": "المسافة محسوبة بخط مستقيم.",
        "navigation": "التخصص المقترح يساعد في البحث ولا يشخّص الحالة.",
        "no_geo": "لم تُرسل إحداثياتك، لذلك يعتمد الترتيب المتوازن على الصلة الدلالية فقط.",
        "no_semantic": "وضع البحث بقاعدة البيانات فقط. لم يُستخدم نموذج التضمين.",
        "missing_vectors": "بعض المستشفيات المطابقة لا تتوفر لها تضمينات متوافقة، لذلك لا توجد لها درجة صلة دلالية.",
        "results": "مستشفيات تجريبية مطابقة للمرشحات المطلوبة.",
        "clarification": "يرجى تأكيد المعلومات المطلوبة قبل البحث.",
        "no_results": "لا يوجد مستشفى تجريبي يطابق جميع الشروط. أي شرط ترغب في تغييره؟",
        "emergency": "إذا كانت الحالة طارئة، اتصل برقم الطوارئ المحلي فوراً. في الإمارات اتصل بالرقم 998 لطلب الإسعاف.",
        "unsupported": "يرجى طلب البحث عن مستشفى باستخدام تخصص أو خطة تأمين أو موقع موجود.",
        "conditional": "تتطلب التغطية المشروطة التأكيد وتُحتسب نتائجها منفصلة.",
        "undated": "أحد تاريخي سريان التغطية أو كلاهما غير محدد في البيانات التجريبية.",
        "unspecified": "الشروط الدقيقة غير محددة في البيانات التجريبية.",
    },
}


def ranked_rows(candidates, semantic_hits, state, options, language):
    hits = {item["hospital_id"]: item for item in semantic_hits}
    ranked = []
    copy = MESSAGES[language]
    for candidate in candidates:
        row = dict(candidate)
        hit = hits.get(row["hospital_id"])
        cosine = hit["cosine_similarity"] if hit else None
        relevance = (max(-1.0, min(1.0, cosine)) + 1) / 2 if cosine is not None else None
        distance = row["straight_line_distance_km"]
        proximity = 1 / (1 + distance / options.proximity_scale_km) if distance is not None else None
        distance_key = distance if distance is not None else float("inf")
        relevance_key = relevance if relevance is not None else -1
        score = None
        if state.ranking_mode == "nearest":
            explanation = ("يرتّب حسب المسافة بخط مستقيم." if language == "ar" else
                           "Ordered by straight-line distance, then semantic relevance and hospital ID.")
            key = distance_key, -relevance_key
        elif state.ranking_mode == "balanced" and state.coordinates is not None:
            if options.sql_only:
                score = proximity
            elif proximity is not None and relevance is not None:
                score = options.relevance_weight * relevance + (1 - options.relevance_weight) * proximity
            elif relevance is not None:
                score = options.relevance_weight * relevance
            else:
                score = (1 - options.relevance_weight) * proximity if proximity is not None else None
            explanation = ("يجمع الترتيب الصلة الدلالية والقرب عند توفرهما." if language == "ar" else
                           "Weighted sum of semantic relevance and straight-line proximity. Missing components contribute zero.")
            key = -(score if score is not None else -1), distance_key
        else:
            score = relevance
            explanation = ("يرتّب حسب الصلة الدلالية ثم المسافة." if language == "ar" else
                           "Ordered by best eligible chunk cosine similarity, then distance and hospital ID.")
            if options.sql_only:
                explanation = ("يرتّب حسب المسافة عند توفرها ثم رقم المستشفى." if language == "ar" else
                               "SQL-only ordering by available distance, then hospital ID.")
            key = -relevance_key, distance_key
        coverage = row.pop("coverage")
        if coverage:
            conditions = []
            if coverage["status"] == "conditional" and not coverage["coverage_notes"]:
                conditions.append(copy["unspecified"])
            if coverage["coverage_notes"]:
                conditions.append(coverage["coverage_notes"])
            if coverage["exclusions"]:
                conditions.append(coverage["exclusions"])
            if coverage["effective_from"] is None or coverage["effective_until"] is None:
                conditions.append(copy["undated"])
            coverage = CoverageEvidence(**coverage, conditions=conditions)
        result = HospitalResult(
            **row, coverage=coverage, cosine_similarity=cosine, relevance_score=relevance,
            proximity_score=proximity, ranking_score=score, ranking_explanation=explanation,
            best_chunk_index=hit["chunk_index"] if hit else None,
            embedding_model=hit["embedding_model"] if hit else None,
            model_revision=hit["model_version"] if hit else None,
        )
        # Return confirmed fixture matches before the separately reported conditional group.
        ranked.append(((bool(coverage and coverage.status == "conditional"), *key, result.hospital_id), result))
    return [result for _, result in sorted(ranked, key=lambda item: item[0])]


def format_response(response, adapter=None):
    if adapter is None or response.status != "results":
        return response
    try:
        if adapter.choose_style(response.model_copy(deep=True)) == "compact":
            response.message = ("اكتمل البحث التجريبي." if response.understanding.language == "ar"
                                else "Synthetic search complete.")
    except Exception:
        pass
    return response


def safety_response(extracted, state):
    copy = MESSAGES[extracted.language]
    if extracted.emergency_intent:
        return RecommendationResponse(status="emergency", understanding=extracted, state=state,
                                      message=copy["emergency"], warnings=[copy["warning"], EMERGENCY_LINK])
    return RecommendationResponse(status="unsupported", understanding=extracted, state=state,
                                  message=copy["unsupported"], warnings=[copy["warning"]])


def semantic_text(extracted, state):
    # Insurance is an eligibility constraint and is omitted from E5 input.
    if any(field in extracted.resolved for field in ("provider", "plan", "network")):
        return " ".join(filter(None, (
            *extracted.symptoms_or_services, extracted.resolved.get("speciality"),
        ))) or ("مستشفى" if extracted.language == "ar" else "hospital")
    return state.semantic_query or extracted.original_query


def recommend_on_connection(conn, database, query, model=None, *, synthetic_test=False,
                            options=None, state=None, extraction_adapter=None,
                            response_adapter=None, hospital_id=None, catalogue=None, conversational=False,
                            timings=None):
    if synthetic_test is not True:
        raise ValueError("Explicit synthetic test mode is required.")
    guard(conn, database)
    options = options or SearchOptions()
    safety = safety_understanding(query, options)
    if safety:
        return safety_response(safety, state or ConversationState())
    catalogue = catalogue or Catalogue.load(conn, SYNTHETIC_SOURCE_URL)
    started = perf_counter()
    extracted, next_state, chosen = understand(
        conn, catalogue, query, options, state, extraction_adapter, conversational=conversational,
    )
    if timings is not None:
        timings["deterministic_parser_ms"] = timings.get("deterministic_parser_ms", 0) + (perf_counter() - started) * 1000
    return _recommend_from_understanding(conn, database, extracted, next_state, chosen, model, options,
                                         hospital_id=hospital_id, response_adapter=response_adapter, timings=timings)


def _recommend_from_understanding(conn, database, extracted, next_state, chosen, model, options, *,
                                   hospital_id=None, response_adapter=None, timings=None, semantic_query=None):
    copy = MESSAGES[extracted.language]
    warnings = [copy["warning"]]
    if extracted.clarifications:
        return RecommendationResponse(status="clarification", understanding=extracted, state=next_state,
                                      message=copy["clarification"], warnings=warnings)

    if "hospital" in chosen:
        if hospital_id is not None and hospital_id != chosen["hospital"].key:
            raise ValueError("Conflicting mandatory hospital constraints.")
        hospital_id = chosen["hospital"].key
    started = perf_counter()
    eligible = eligible_hospitals(conn, database, chosen, next_state, options, hospital_id=hospital_id)
    if timings is not None:
        timings["sql_retrieval_ms"] = (perf_counter() - started) * 1000
    if not eligible:
        started = perf_counter()
        response = RecommendationResponse(status="no_results", understanding=extracted, state=next_state,
                                          message=copy["no_results"], warnings=warnings)
        if timings is not None:
            timings["response_generation_ms"] = (perf_counter() - started) * 1000
        return response
    if extracted.coordinates is not None:
        warnings.append(copy["distance"])
    if extracted.navigation_speciality:
        warnings.append(copy["navigation"])
    if options.sql_only:
        warnings.append(copy["no_semantic"])
    elif next_state.ranking_mode == "balanced" and extracted.coordinates is None:
        warnings.append(copy["no_geo"])

    hits = []
    if not options.sql_only:
        if model is None:
            raise EmbeddingError("Semantic ranking requires a local embedding model.")
        ids = [row["hospital_id"] for row in eligible]
        vector = model.embed_query(semantic_query if semantic_query is not None else semantic_text(extracted, next_state))
        started = perf_counter()
        hits, _ = search_vector(conn, database, model, vector,
                                top_k=len(ids), eligible_hospital_ids=ids, synthetic_test=True)
        if timings is not None:
            timings["vector_retrieval_ms"] = (perf_counter() - started) * 1000
        if len(hits) < len(ids):
            warnings.append(copy["missing_vectors"])
    started = perf_counter()
    conditional_count = sum(bool(row["coverage"] and row["coverage"]["status"] == "conditional")
                            for row in eligible)
    ranked = ranked_rows(eligible, hits, next_state, options, extracted.language)[:next_state.top_k]
    conditional = [row for row in ranked if row.coverage and row.coverage.status == "conditional"]
    confirmed = [row for row in ranked if not (row.coverage and row.coverage.status == "conditional")]
    if conditional_count:
        warnings.append(copy["conditional"])
    response = RecommendationResponse(
        status="results", understanding=extracted, state=next_state,
        recommendations=confirmed, conditional_coverage=conditional,
        eligible_hospital_count=len(eligible), conditional_match_count=conditional_count,
        message=copy["results"], warnings=warnings,
    )
    response = format_response(response, response_adapter)
    if timings is not None:
        timings["response_generation_ms"] = (perf_counter() - started) * 1000
    return response


def recommend(database, query, model=None, *, synthetic_test=False, options=None, state=None,
              extraction_adapter=None, response_adapter=None):
    if synthetic_test is not True:
        raise ValueError("Explicit synthetic test mode is required.")
    require_test_database(database)
    safety = safety_understanding(query, options or SearchOptions())
    if safety:
        return safety_response(safety, state or ConversationState())
    from app.database.connection import create_test_engine

    engine = create_test_engine(database)
    try:
        with engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            return recommend_on_connection(
                conn, database, query, model, synthetic_test=True, options=options, state=state,
                extraction_adapter=extraction_adapter, response_adapter=response_adapter,
            )
    finally:
        engine.dispose()




