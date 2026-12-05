"""Load validated synthetic fixtures into the explicitly selected test database."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.data_ingestion.synthetic_ingestion import ingest_dataset
from app.services.data_ingestion.validators.synthetic_dataset import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/synthetic")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "data/reports")
    parser.add_argument("--test-database", required=True, help="Authorized target hospital_ai_test")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Verify writes and roll them back (default)")
    mode.add_argument("--commit", action="store_true", help="Explicitly commit verified fixture writes")
    args = parser.parse_args()

    report = ingest_dataset(args.input_dir, args.test_database, commit=args.commit)
    print(f"{report['status'].upper()} | Database: {report['actual_database']} | "
          f"Transaction: {report['transaction_outcome']}")
    for table, counts in report["actions"].items():
        print(f"{table}: " + ", ".join(f"{key}={value}" for key, value in counts.items()))
    print(f"Validation warnings: {len(report['warnings'])}")
    for error in report["errors"]:
        print(f"{error['phase']}: {error['message']}", file=sys.stderr)
    stamp = datetime.fromisoformat(report["generated_at"]).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.report_dir / f"synthetic_dataset_ingestion_{stamp}.json"
    try:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, ensure_ascii=False)
            output.write("\n")
    except OSError:
        print("Unable to save the ingestion report. See the transaction outcome above.", file=sys.stderr)
        return 2
    print(f"Report: {path}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
