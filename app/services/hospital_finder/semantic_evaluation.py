"""English/Arabic evaluation against the test database speciality mappings."""

from statistics import mean
from time import perf_counter

from sqlalchemy import text

from app.services.hospital_finder.embedding_model import EmbeddingError
from app.services.hospital_finder.hospital_documents import SYNTHETIC_SOURCE_URL
from app.services.hospital_finder.hospital_vectors import guard, search_vector


QUERIES = {
    "Cardiology": ("Which hospitals have a cardiology department?", "ما المستشفيات التي يوجد فيها قسم أمراض القلب؟"),
    "Paediatrics": ("I am looking for a hospital with paediatrics.", "أبحث عن مستشفى فيه قسم طب الأطفال."),
    "Orthopaedics": ("Find hospitals with an orthopaedics department.", "أين أجد مستشفى فيه قسم جراحة العظام؟"),
    "Nephrology": ("Which hospitals offer nephrology services?", "ما المستشفيات التي تقدم خدمات طب الكلى؟"),
    "Endocrinology": ("Find a hospital with an endocrinology department.", "أين أجد مستشفى فيه قسم الغدد الصماء؟"),
    "Physical Medicine and Rehabilitation": (
        "Which hospitals have a physical medicine and rehabilitation department?",
        "ما المستشفيات التي يوجد فيها قسم الطب الطبيعي وإعادة التأهيل؟",
    ),
    "Emergency Medicine": ("Find hospitals with an emergency medicine department.", "أين أجد مستشفيات بها قسم طب الطوارئ؟"),
    "Gastroenterology": ("Which hospitals offer gastroenterology services?", "ما المستشفيات التي تقدم خدمات أمراض الجهاز الهضمي؟"),
}
HNSW_INDEX = "idx_hospital_embeddings_hnsw"


def labels(conn):
    rows = conn.execute(text("""
        SELECT s.speciality_name, h.hospital_id
        FROM public.hospital_specialities hs
        JOIN public.hospitals h USING (hospital_id)
        JOIN public.specialities s USING (speciality_id)
        JOIN public.data_sources d ON h.source_id = d.source_id AND hs.source_id = d.source_id
        WHERE s.speciality_name = ANY(:names)
          AND d.source_url = :source AND d.last_verified_at IS NULL
          AND h.is_active AND h.verification_status <> 'verified' AND h.last_verified_at IS NULL
          AND hs.verification_status <> 'verified' AND hs.last_verified_at IS NULL
          AND hs.is_available IS TRUE AND s.is_active
    """), {"names": list(QUERIES), "source": SYNTHETIC_SOURCE_URL})
    result = {name: set() for name in QUERIES}
    for name, hospital_id in rows:
        result[name].add(hospital_id)
    return result


def scores(ranking, relevant, k):
    hits = [rank for rank, hospital in enumerate(ranking, 1) if hospital in relevant]
    return {
        "precision_at_k": len(hits) / k,
        "recall_at_k": len(hits) / len(relevant) if relevant else None,
        "reciprocal_rank_at_k": 1 / hits[0] if hits else 0.0,
    }


def plan_nodes(node):
    yield node
    for child in node.get("Plans", []):
        yield from plan_nodes(child)


def evaluate(conn, database, model, k=5):
    guard(conn, database)
    relevant = labels(conn)
    model.initialize()
    per_query = []
    for speciality, pair in QUERIES.items():
        for language, query in zip(("en", "ar"), pair, strict=True):
            start = perf_counter()
            vector = model.embed_query(query)
            embedded = perf_counter() - start
            entry = {
                "speciality": speciality, "language": language, "query": query,
                "relevant_hospital_ids": sorted(relevant[speciality]),
                "query_embedding_ms": embedded * 1000,
            }
            for mode in ("exact", "planner"):
                start = perf_counter()
                rows, _ = search_vector(conn, database, model, vector, top_k=k,
                                        synthetic_test=True, mode=mode)
                elapsed = perf_counter() - start
                if mode == "exact" and not rows:
                    raise EmbeddingError("No compatible active embeddings are stored for evaluation.")
                ranking = [row["hospital_id"] for row in rows]
                entry[mode] = {
                    **scores(ranking, relevant[speciality], k), "hospital_ids": ranking,
                    "latency_ms": (elapsed + embedded) * 1000,
                    "database_latency_ms": elapsed * 1000,
                }
            _, plan = search_vector(conn, database, model, vector, top_k=k,
                                    synthetic_test=True, mode="planner", explain=True)
            nodes = list(plan_nodes(plan[0]["Plan"]))
            entry["planner"]["hnsw_used"] = any(
                node.get("Index Name") == HNSW_INDEX and node.get("Actual Loops", 0) > 0
                for node in nodes
            )
            entry["planner"]["execution_plan_nodes"] = [
                {"node_type": node["Node Type"], "relation": node.get("Relation Name"),
                 "index": node.get("Index Name"), "actual_loops": node.get("Actual Loops")}
                for node in nodes
            ]
            entry["same_ranking"] = entry["exact"]["hospital_ids"] == entry["planner"]["hospital_ids"]
            per_query.append(entry)

    summary = {}
    for language in ("en", "ar", "all"):
        group = [entry for entry in per_query if language in ("all", entry["language"])]
        summary[language] = {}
        for mode in ("exact", "planner"):
            rows = [entry[mode] for entry in group]
            recalls = [row["recall_at_k"] for row in rows if row["recall_at_k"] is not None]
            summary[language][mode] = {
                "queries": len(rows),
                "queries_without_relevant_hospitals": len(rows) - len(recalls),
                "precision_at_k": mean(row["precision_at_k"] for row in rows),
                "recall_at_k": mean(recalls) if recalls else None,
                "mrr_at_k": mean(row["reciprocal_rank_at_k"] for row in rows),
                "mean_query_latency_ms": mean(row["latency_ms"] for row in rows),
            }
    return {
        "k": k, "query_count": len(per_query), "metrics": summary, "queries": per_query,
        "hnsw_confirmed_queries": sum(entry["planner"]["hnsw_used"] for entry in per_query),
        "matching_exact_and_planner_rankings": sum(entry["same_ranking"] for entry in per_query),
    }

