"""Generate or evaluate local E5 vectors for the isolated synthetic hospital dataset."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sqlalchemy import text

from app.database.test_target import require_deployment_database, safe_database_error
from app.services.hospital_finder.embedding_model import EmbeddingConfig, EmbeddingError, InvalidVectorError, LocalE5
from app.services.hospital_finder.hospital_vectors import (
    report_template, run_generation, statistics, sync_vectors,
)
from app.services.hospital_finder.semantic_evaluation import evaluate


def diagnostics(args, model):
    started = perf_counter()
    report = report_template(model, False)
    report["mode"] = "smoke_test" if args.smoke_test else "evaluation"
    engine = None
    try:
        require_deployment_database(args.test_database)
        if args.smoke_test:
            model.initialize()
            passages = ("Synthetic hospital cardiology department.", "مستشفى تجريبي فيه قسم طب الأطفال.")
            queries = ("Where is cardiology?", "أين أجد قسم طب الأطفال؟")
            vectors = np.concatenate((model.embed_documents(passages), model.embed_queries(queries)))
            report["embeddings_generated"] = len(vectors)
            report["vector_norms"] = statistics(np.linalg.norm(vectors.astype(np.float64), axis=1).tolist())
            report["token_lengths"] = statistics([model.token_count(item) for item in passages]
                                                + [model.token_count(item, "query") for item in queries])
        else:
            from app.database.connection import create_test_engine

            engine = create_test_engine(args.test_database)
            with engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
                conn.execute(text("SET TRANSACTION READ ONLY"))
                report["transaction_outcome"] = "read_only"
                sync_vectors(conn, args.test_database, model, report, require_current=True)
                report["semantic_evaluation"] = evaluate(conn, args.test_database, model, args.top_k)
        report["status"] = "passed"
    except Exception as error:
        report["actions"]["failed"] += 1
        report["invalid_vectors"] = int(isinstance(error, InvalidVectorError))
        report["errors"].append({
            "phase": report["mode"],
            "message": str(error) if isinstance(error, (EmbeddingError, ValueError)) else safe_database_error(error),
        })
    finally:
        report.update(device=model.device, runtime=model.runtime, token_limit=model.max_tokens,
                      elapsed_seconds=round(perf_counter() - started, 6))
        if model.runtime is not None:
            report["resolved_model_revision"] = model.revision
        if engine is not None:
            engine.dispose()
    return report


def main():
    defaults = EmbeddingConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-database", required=True)
    parser.add_argument("--report-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/reports")
    parser.add_argument("--model", default=defaults.model_name)
    parser.add_argument("--revision", default=defaults.revision)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=defaults.device)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--max-tokens", type=int, default=defaults.max_tokens)
    parser.add_argument("--cache-dir")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--dry-run", action="store_true")
    operation.add_argument("--commit", action="store_true")
    operation.add_argument("--smoke-test", action="store_true")
    operation.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    try:
        require_deployment_database(args.test_database)
        model = LocalE5(EmbeddingConfig(args.model, args.revision, args.device, args.batch_size,
                                       args.cache_dir, args.max_tokens, args.local_files_only))
        if not 1 <= args.top_k <= 100:
            raise ValueError("Top-k must be between 1 and 100.")
        args.report_dir.mkdir(parents=True, exist_ok=True)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    report = (diagnostics(args, model) if args.smoke_test or args.evaluate else
              run_generation(args.test_database, model, commit=args.commit))
    stamp = datetime.fromisoformat(report["generated_at"]).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.report_dir / f"hospital_embeddings_{report['mode']}_{stamp}.json"
    print(f"{report['status'].upper()} | Database: {report['actual_database']} | "
          f"Device: {report['device']} | {report['transaction_outcome']}")
    print(f"Hospitals: {report['hospitals_processed']} | Documents: {report['documents_generated']} | "
          f"Chunks: {report['chunks_generated']} | Embeddings generated: {report['embeddings_generated']}")
    print(", ".join(f"{key}={value}" for key, value in report["actions"].items()))
    for error in report["errors"]:
        print(f"{error['phase']}: {error['message']}", file=sys.stderr)
    try:
        with path.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, ensure_ascii=False, allow_nan=False)
            output.write("\n")
    except OSError:
        print("Unable to save report. See the transaction outcome above.", file=sys.stderr)
        return 2
    print(f"Report: {path}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

