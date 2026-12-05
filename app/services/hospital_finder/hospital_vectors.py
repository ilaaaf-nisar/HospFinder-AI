"""Test-only vector persistence and cosine retrieval using the existing pgvector table."""

import hashlib
import json
import math
from datetime import datetime, timezone
from statistics import mean
from time import perf_counter

import numpy as np
from sqlalchemy import text

from app.database.test_target import (
    TEST_DATABASE, check_connected_database, require_test_database, safe_database_error,
)
from app.services.hospital_finder.embedding_model import (
    DIMENSIONS, ENCODER_VERSION, EmbeddingError, InvalidVectorError, validate_vectors,
)
from app.services.hospital_finder.hospital_documents import (
    BUILDER_VERSION, LANGUAGE_KEY, SYNTHETIC_SOURCE_URL, chunk_document, source_documents,
)


EMBEDDING_TYPE = "hospital_profile"
PIPELINE = "synthetic-hospital-e5"
VEC_TABLE = "public.hospital_embeddings"


def guard(conn, database, report=None):
    require_test_database(database)
    actual = conn.execute(text("SELECT current_database()")).scalar_one()
    if report is not None:
        report["actual_database"] = actual
    try:
        check_connected_database(actual, database)
    except RuntimeError as error:
        raise EmbeddingError(str(error)) from error
    return actual


def model_params(model):
    return {
        "model": model.model_name, "revision": model.revision, "language": LANGUAGE_KEY,
        "kind": EMBEDDING_TYPE, "source": SYNTHETIC_SOURCE_URL, "pipeline": PIPELINE,
        "encoder": ENCODER_VERSION,
    }


def report_template(model, commit):
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(), "status": "failed",
        "actual_database": None, "target_database": TEST_DATABASE,
        "mode": "commit" if commit else "dry_run", "transaction_outcome": "not_started",
        "model": model.model_name, "resolved_model_revision": None,
        "requested_model_revision": model.revision, "dimensions": DIMENSIONS,
        "builder_version": BUILDER_VERSION, "device": None, "runtime": None,
        "is_synthetic": True, "genuinely_verified": False, "production_recommendation_eligible": False,
        "hospitals_processed": 0, "documents_generated": 0, "chunks_generated": 0,
        "embeddings_generated": 0, "active_vector_rows": None,
        "input_content_hashes": [], "chunks": [], "token_lengths": None, "vector_norms": None,
        "invalid_vectors": 0, "semantic_evaluation": None, "warnings": [], "errors": [],
        "actions": dict.fromkeys(("inserted", "updated", "unchanged", "skipped", "failed", "retired"), 0),
    }


def statistics(values):
    return {"min": min(values), "mean": float(mean(values)), "max": max(values)} if values else None


def _existing(conn, params):
    rows = conn.execute(text(f"""
        SELECT e.embedding_id, e.hospital_id, e.chunk_index, e.content_hash, e.content,
               e.source_id, e.metadata, e.is_active, CAST(e.embedding AS text) AS vector_text
        FROM {VEC_TABLE} e
        JOIN public.hospitals h ON e.hospital_id = h.hospital_id
        JOIN public.data_sources d ON h.source_id = d.source_id
        WHERE d.source_url = :source AND e.embedding_type = :kind AND e.language = :language
          AND e.embedding_model = :model AND e.model_version = :revision
    """), params).mappings()
    return {(row["hospital_id"], row["chunk_index"]): row for row in rows}


def _metadata(chunk, model):
    return {
        "pipeline": PIPELINE, "encoder": ENCODER_VERSION, "builder_version": BUILDER_VERSION,
        "max_tokens": model.max_tokens, "dimensions": DIMENSIONS, "tokens": chunk.tokens,
        "languages": list(chunk.languages), "chunk_index": chunk.index,
        "is_synthetic": True, "genuinely_verified": False, "production_recommendation_eligible": False,
        "source_url": SYNTHETIC_SOURCE_URL,
    }


def _owned(row):
    meta = row["metadata"]
    return (isinstance(meta, dict) and meta.get("pipeline") == PIPELINE
            and meta.get("is_synthetic") is True and meta.get("genuinely_verified") is False
            and meta.get("production_recommendation_eligible") is False)


def _persist(conn, params, chunk, metadata, vector, old):
    bindings = {
        **params, "hospital_id": chunk.document.hospital_id, "chunk": chunk.index,
        "source_id": chunk.document.source_id, "content": chunk.content,
        "hash": chunk.content_hash, "metadata": json.dumps(metadata),
        "vector": "[" + ",".join(map(str, vector.tolist())) + "]",
    }
    if old is None:
        conn.execute(text(f"""
            INSERT INTO {VEC_TABLE} (
                hospital_id, embedding_type, chunk_index, language, embedding_model,
                model_version, source_id, content, content_hash, metadata, embedding
            ) VALUES (
                :hospital_id, :kind, :chunk, :language, :model, :revision, :source_id,
                :content, :hash, CAST(:metadata AS jsonb), CAST(:vector AS vector)
            )
        """), bindings)
    else:
        conn.execute(text(f"""
            UPDATE {VEC_TABLE} SET source_id = :source_id, content = :content,
                content_hash = :hash, metadata = CAST(:metadata AS jsonb),
                embedding = CAST(:vector AS vector), is_active = true
            WHERE embedding_id = :embedding_id
        """), {**bindings, "embedding_id": old["embedding_id"]})


def sync_vectors(conn, database, model, report, *, write=False, require_current=False):
    """Plan or write a single model revision inside the caller's transaction."""
    guard(conn, database, report)
    if write:
        conn.execute(text("SET LOCAL lock_timeout = '10s'"))
        conn.execute(text("""
            LOCK TABLE public.data_sources, public.locations, public.hospitals,
                       public.specialities, public.hospital_specialities IN SHARE MODE
        """))
        conn.execute(text(f"LOCK TABLE {VEC_TABLE} IN SHARE ROW EXCLUSIVE MODE"))
    report["database_vector_rows_before"] = conn.execute(
        text(f"SELECT count(*) FROM {VEC_TABLE}")
    ).scalar_one()
    report["hnsw_index_definition"] = conn.execute(text("""
        SELECT indexdef FROM pg_catalog.pg_indexes
        WHERE schemaname = 'public' AND tablename = 'hospital_embeddings'
          AND indexname = 'idx_hospital_embeddings_hnsw'
    """)).scalar_one_or_none()
    # SELECT statements in a dry run share one snapshot in run_generation.
    documents = source_documents(conn)
    report["hospitals_processed"] = report["documents_generated"] = len(documents)
    report["input_content_hashes"] = [
        {"hospital_id": doc.hospital_id, "sha256": hashlib.sha256(
            "\n".join((doc.identity, *doc.sections)).encode("utf-8")
        ).hexdigest()}
        for doc in documents
    ]
    model.initialize()
    report.update(resolved_model_revision=model.revision, device=model.device, runtime=model.runtime,
                  token_limit=model.max_tokens)
    if model.config.device == "auto" and model.device == "cpu":
        report["warnings"].append("CUDA unavailable to PyTorch. Using CPU.")
    chunks = [chunk for doc in documents for chunk in chunk_document(doc, model)]
    report["chunks_generated"] = len(chunks)
    report["token_lengths"] = statistics([chunk.tokens for chunk in chunks])
    report["chunks"] = [
        {"hospital_id": chunk.document.hospital_id, "index": chunk.index,
         "sha256": chunk.content_hash, "tokens": chunk.tokens, "languages": chunk.languages}
        for chunk in chunks
    ]
    params = model_params(model)
    existing = _existing(conn, params)
    actions = report["actions"]
    pending = []
    norms = []
    for chunk in chunks:
        key = chunk.document.hospital_id, chunk.index
        old = existing.pop(key, None)
        metadata = _metadata(chunk, model)
        if old is not None:
            if not _owned(old) or old["source_id"] != chunk.document.source_id:
                raise EmbeddingError(f"Conflicting embedding row {old['embedding_id']}.")
            if (old["is_active"] and old["content_hash"] == chunk.content_hash
                    and old["content"] == chunk.content and old["metadata"] == metadata):
                vector = validate_vectors([json.loads(old["vector_text"])], 1)[0]
                norms.append(float(np.linalg.norm(vector.astype(np.float64))))
                actions["unchanged"] += 1
                continue
        pending.append((chunk, metadata, old))

    stale = [old for old in existing.values() if _owned(old) and old["is_active"]]
    actions["retired"] = len(stale)
    actions["skipped"] = len(existing) - len(stale)
    if require_current and (pending or stale):
        raise EmbeddingError("Stored embeddings are missing or stale. Run generation before evaluation.")
    for start in range(0, len(pending), model.config.batch_size):
        batch = pending[start:start + model.config.batch_size]
        vectors = validate_vectors(model.embed_documents([row[0].content for row in batch]), len(batch))
        report["embeddings_generated"] += len(batch)
        for (chunk, metadata, old), vector in zip(batch, vectors, strict=True):
            norms.append(float(np.linalg.norm(vector.astype(np.float64))))
            if write:
                _persist(conn, params, chunk, metadata, vector, old)
            actions["inserted" if old is None else "updated"] += 1
    if stale and write:
        conn.execute(text(f"UPDATE {VEC_TABLE} SET is_active = false WHERE embedding_id = ANY(:ids)"),
                     {"ids": [old["embedding_id"] for old in stale]})
    if write:
        stored = _existing(conn, params)
        matched = {key: row for key, row in stored.items() if _owned(row) and row["is_active"]}
        expected = {(chunk.document.hospital_id, chunk.index): chunk for chunk in chunks}
        if matched.keys() != expected.keys():
            raise EmbeddingError("Database readback did not match the expected active embedding keys.")
        for key, chunk in expected.items():
            row = matched[key]
            if (row["content"] != chunk.content or row["content_hash"] != chunk.content_hash
                    or row["source_id"] != chunk.document.source_id or row["metadata"] != _metadata(chunk, model)):
                raise EmbeddingError("Database readback did not match the expected embedding provenance.")
            validate_vectors([json.loads(row["vector_text"])], 1)
    report["active_vector_rows"] = len(chunks) if write or require_current else None
    report["planned_active_vector_rows"] = len(chunks)
    report["vector_norms"] = statistics(norms)


def run_generation(database, model, *, commit=False, engine_factory=None):
    report = report_template(model, commit)
    start = perf_counter()
    engine = None
    phase = "target"
    try:
        require_test_database(database)
        if engine_factory is None:
            from app.database.connection import create_test_engine

            engine_factory = create_test_engine
        phase = "database connection"
        engine = engine_factory(database)
        isolation = "READ COMMITTED" if commit else "REPEATABLE READ"
        with engine.connect().execution_options(isolation_level=isolation) as conn:
            txn = conn.begin()
            try:
                phase = "generation"
                if not commit:
                    conn.execute(text("SET TRANSACTION READ ONLY"))
                sync_vectors(conn, database, model, report, write=commit)
                if commit:
                    phase = "commit"
                    txn.commit()
                    report["transaction_outcome"] = "committed"
                else:
                    txn.rollback()
                    report["transaction_outcome"] = "dry_run_no_writes"
            except Exception:
                report["transaction_outcome"] = "commit_unconfirmed" if phase == "commit" else "rollback_unconfirmed"
                if txn.is_active:
                    txn.rollback()
                    if phase != "commit":
                        report["transaction_outcome"] = "rolled_back"
                raise
        report["status"] = "passed"
    except Exception as error:
        report["actions"]["failed"] += 1
        report["invalid_vectors"] = int(isinstance(error, InvalidVectorError))
        message = (str(error) if isinstance(error, EmbeddingError) else
                   f"Explicitly select {TEST_DATABASE}." if phase == "target" else
                   safe_database_error(error))
        report["errors"].append({"phase": phase, "message": message})
    finally:
        if engine is not None:
            engine.dispose()
        report["elapsed_seconds"] = round(perf_counter() - start, 6)
    return report


ELIGIBILITY = """
    FROM public.hospital_embeddings e
    JOIN public.hospitals h ON e.hospital_id = h.hospital_id AND e.source_id = h.source_id
    JOIN public.data_sources d ON h.source_id = d.source_id
    WHERE d.source_url = :source AND e.embedding_type = :kind AND e.language = :language
      AND h.is_active AND h.verification_status <> 'verified' AND h.last_verified_at IS NULL
      AND d.last_verified_at IS NULL AND e.is_active
      AND e.embedding_model = :model AND e.model_version = :revision
      AND e.metadata @> CAST(:safe_metadata AS jsonb)
"""


def search_vector(conn, database, model, vector, *, top_k=5, synthetic_test=False,
                  mode="exact", explain=False, eligible_hospital_ids=None):
    if synthetic_test is not True:
        raise EmbeddingError("Semantic search requires explicit synthetic test mode.")
    max_k = max(100, len(eligible_hospital_ids)) if eligible_hospital_ids is not None else 100
    if not 1 <= top_k <= max_k or mode not in ("exact", "planner"):
        raise ValueError("Search requires top_k between 1 and 100 and exact or planner mode.")
    guard(conn, database)
    vector = validate_vectors([vector], 1)[0]
    params = {**model_params(model), "k": top_k,
              "vector": json.dumps(vector.tolist()),
              "safe_metadata": json.dumps({
                  "pipeline": PIPELINE, "encoder": ENCODER_VERSION, "dimensions": DIMENSIONS,
                  "is_synthetic": True, "genuinely_verified": False,
                  "production_recommendation_eligible": False,
              })}
    eligibility = ELIGIBILITY
    if eligible_hospital_ids is not None:
        eligibility += " AND e.hospital_id = ANY(CAST(:eligible_hospital_ids AS bigint[]))"
        params["eligible_hospital_ids"] = list(eligible_hospital_ids)
    candidates = ""
    if mode == "planner":
        count = conn.execute(text("SELECT count(*) " + eligibility), params).scalar_one()
        params["candidates"] = max(count, 1)
        # Allow the planner to choose the index. The evaluation records and
        # compares actual plans/results instead of assuming ANN recall.
        candidates = "ORDER BY e.embedding <=> CAST(:vector AS vector) LIMIT :candidates"
    statement = f"""
        WITH candidates AS MATERIALIZED (
            SELECT h.hospital_id, h.hospital_name, e.embedding_id, e.chunk_index,
                   e.content, e.content_hash, e.embedding_model, e.model_version, e.metadata,
                   e.embedding <=> CAST(:vector AS vector) AS cosine_distance
            {eligibility}
            {candidates}
        ), best AS (
            SELECT DISTINCT ON (hospital_id) * FROM candidates
            ORDER BY hospital_id, cosine_distance, chunk_index, embedding_id
        )
        SELECT * FROM best ORDER BY cosine_distance, hospital_id LIMIT :k
    """
    rows = []
    for row in conn.execute(text(statement), params).mappings():
        distance = float(row["cosine_distance"])
        if not math.isfinite(distance):
            raise EmbeddingError("Search returned a non-finite cosine distance.")
        rows.append({**row, "cosine_similarity": 1 - distance})
    plan = None
    if explain:
        plan = conn.execute(text("EXPLAIN (ANALYZE, FORMAT JSON) " + statement), params).scalar_one()
    return rows, plan


def search_hospitals(database, model, query, *, top_k=5, synthetic_test=False):
    if synthetic_test is not True:
        raise EmbeddingError("Semantic search requires explicit synthetic test mode.")
    require_test_database(database)
    from app.database.connection import create_test_engine

    engine = create_test_engine(database)
    try:
        with engine.connect() as conn:
            guard(conn, database)
            vector = model.embed_query(query)
            rows, _ = search_vector(conn, database, model, vector, top_k=top_k, synthetic_test=True)
            return rows
    finally:
        engine.dispose()



