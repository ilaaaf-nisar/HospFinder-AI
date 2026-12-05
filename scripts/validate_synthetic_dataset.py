"""Validate all synthetic fixtures and write an offline validation report."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.data_ingestion.validators.synthetic_dataset import (
    PROJECT_ROOT,
    validate_dataset,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/synthetic")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "data/reports")
    args = parser.parse_args()
    report = validate_dataset(args.input_dir)
    print("Synthetic dataset validation")
    print(f"{'Dataset':30} {'Processed':>9} {'Valid':>6} {'Invalid':>7} {'Duplicates':>10}")
    for name, stats in report["datasets"].items():
        print(f"{name:30} {stats['processed']:9} {stats['valid']:6} "
              f"{stats['invalid']:7} {stats['duplicate_records']:10}")
    counts = report["error_counts"]
    print(f"Referential integrity errors: {counts.get('referential_integrity', 0)}")
    print(f"Consistency errors: {counts.get('consistency', 0)}")
    print(f"Blocking errors: {sum(counts.values())}")
    print(f"Warnings: {report['warning_count']}")
    print("Coverage status (schema-valid rows): " + ", ".join(
        f"{status}={count}" for status, count in report["coverage_status_distribution"].items()
    ))
    for issue in report["issues"]:
        location = issue["dataset"]
        if issue["record"] is not None:
            location += f" row {issue['record']}"
        print(f"[{issue['severity'].upper()}] {location}: {issue['message']}")
    print(f"Overall validation: {report['status'].upper()}")
    print("Genuine verification: NO | Production recommendation eligibility: NO")

    stamp = datetime.fromisoformat(report["generated_at"]).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.report_dir / f"synthetic_dataset_validation_{stamp}.json"
    try:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, ensure_ascii=False)
            output.write("\n")
    except OSError as error:
        print(f"Could not write validation report: {error}", file=sys.stderr)
        return 2
    print(f"Report: {path}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
