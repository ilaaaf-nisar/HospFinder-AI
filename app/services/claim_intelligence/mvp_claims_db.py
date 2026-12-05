"""Isolated Local Synthetic Claims Database (Engineering MVP Only).

STRICT SAFETY & ISOLATION GUARANTEES:
  - Completely isolated from Module A PostgreSQL production/preview databases.
  - Stored locally in SQLite with `CHECK (is_synthetic = 1)` enforced at schema level.
  - All extracted records enter as PROVISIONAL (`human_approval_status = 'pending'`).
  - `review_required` and `rejected` records are STRICTLY ISOLATED from trusted payment totals.
  - Unsupported or unresolved monetary amounts are stored as NULL (NEVER converted to 0.00).
  - Stores required assignment fields (`claim_type`, `diagnosis`, `procedure_text`, `claim_amount`,
    `claim_amount_currency`, `admission_date`) WITHOUT conflating `claim_amount` with `invoice_total`,
    `approved_amount`, or `paid_amount`.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import sqlite3
from typing import Any
from uuid import uuid4

from app.services.claim_intelligence.claim_type_classifier import extract_required_assignment_fields
from app.services.claim_intelligence.mvp_pipeline import (
    MVP_CONTRACT_VERSION,
    PROVISIONAL_DISCLAIMER,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MVP_DB_PATH = Path(
    os.environ.get(
        "CLAIMS_MVP_DB_PATH",
        str(REPO_ROOT / "logs" / "mvp_synthetic_claims" / "synthetic_claims_mvp.db"),
    )
)

_TABLES_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS claims_records (
    record_id TEXT PRIMARY KEY,
    example_id TEXT UNIQUE NOT NULL,
    is_synthetic INTEGER NOT NULL CHECK (is_synthetic = 1),
    category TEXT NOT NULL,
    modality TEXT NOT NULL,
    stress_condition TEXT NOT NULL,
    document_reference TEXT,
    patient_name TEXT,
    provider_name TEXT,
    claim_type TEXT,
    claim_type_status TEXT DEFAULT 'unresolved',
    claim_type_method TEXT DEFAULT 'abstained_insufficient_source_evidence',
    diagnosis TEXT,
    procedure_text TEXT,
    claim_amount TEXT,
    claim_amount_currency TEXT,
    admission_date TEXT,
    inference_mode TEXT NOT NULL,
    prediction_source TEXT NOT NULL,
    decoding_mode TEXT NOT NULL,
    source_job_id TEXT,
    source_commit TEXT,
    mvp_contract_version TEXT NOT NULL,
    validation_config_version TEXT NOT NULL,
    hybrid_policy_version TEXT NOT NULL,
    partial_recovery_enabled INTEGER NOT NULL CHECK (partial_recovery_enabled IN (0, 1)),
    review_status TEXT NOT NULL CHECK (review_status IN ('validated', 'review_required', 'rejected')),
    human_review_required INTEGER NOT NULL CHECK (human_review_required IN (0, 1)),
    human_approval_status TEXT NOT NULL DEFAULT 'pending' CHECK (human_approval_status IN ('pending', 'human_approved', 'human_rejected')),
    primary_amount TEXT,
    approved_amount TEXT,
    currency TEXT,
    unresolved_monetary_fields_count INTEGER NOT NULL DEFAULT 0 CHECK (unresolved_monetary_fields_count >= 0),
    line_items_recovered_count INTEGER NOT NULL DEFAULT 0,
    identifiers_recovered_count INTEGER NOT NULL DEFAULT 0,
    partial_quarantined_count INTEGER NOT NULL DEFAULT 0,
    raw_json_sha256 TEXT NOT NULL,
    repaired_json_sha256 TEXT,
    merged_json_sha256 TEXT,
    required_fields_json TEXT NOT NULL DEFAULT '{}',
    money_summary_json TEXT NOT NULL,
    validated_payload_json TEXT,
    raw_prediction_json TEXT NOT NULL,
    evidence_catalogue_json TEXT NOT NULL,
    financial_checks_json TEXT NOT NULL,
    validation_issues_json TEXT NOT NULL,
    review_reasons_json TEXT NOT NULL,
    hybrid_audit_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS human_review_audit_log (
    audit_id TEXT PRIMARY KEY,
    record_id TEXT NOT NULL REFERENCES claims_records(record_id) ON DELETE CASCADE,
    example_id TEXT NOT NULL,
    reviewer_id TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('human_approved', 'human_rejected')),
    previous_review_status TEXT NOT NULL,
    previous_human_approval_status TEXT NOT NULL,
    resolution_notes TEXT NOT NULL,
    raw_json_sha256 TEXT NOT NULL,
    merged_json_sha256 TEXT,
    policy_versions_json TEXT NOT NULL,
    reviewed_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS processing_audit_log (
    event_id TEXT PRIMARY KEY,
    record_id TEXT,
    example_id TEXT,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);
"""

_INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS idx_claims_review_status ON claims_records(review_status);
CREATE INDEX IF NOT EXISTS idx_claims_approval_status ON claims_records(human_approval_status);
CREATE INDEX IF NOT EXISTS idx_claims_category ON claims_records(category);
CREATE INDEX IF NOT EXISTS idx_claims_claim_type ON claims_records(claim_type);
CREATE INDEX IF NOT EXISTS idx_claims_doc_ref ON claims_records(document_reference);
"""

# Kept as alias for callers inspecting full DDL; runtime _init_schema executes tables -> column migrations -> indexes.
_SCHEMA_SQL = _TABLES_SQL + "\n" + _INDEXES_SQL

SCHEMA_USER_VERSION = 3

_EXTRA_COLUMNS = (
    ("claim_type", "TEXT"),
    ("claim_type_status", "TEXT DEFAULT 'unresolved'"),
    ("claim_type_method", "TEXT DEFAULT 'abstained_insufficient_source_evidence'"),
    ("diagnosis", "TEXT"),
    ("procedure_text", "TEXT"),
    ("claim_amount", "TEXT"),
    ("claim_amount_currency", "TEXT"),
    ("admission_date", "TEXT"),
    ("required_fields_json", "TEXT NOT NULL DEFAULT '{}'"),
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


class IsolatedSyntheticClaimsDB:
    """Isolated SQLite repository enforcing synthetic-only records and payment-total review isolation."""

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_MVP_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self, *, read_only: bool = False) -> sqlite3.Connection:
        if read_only:
            uri = f"file:{self.db_path.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=10.0)
        else:
            conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def get_schema_version(self) -> int:
        with self._connect(read_only=True) as conn:
            return int(conn.execute("PRAGMA user_version").fetchone()[0])

    def _init_schema(self) -> None:
        """Idempotently initialize tables, run versioned column migrations BEFORE dependent indexes,
        and safely backfill newly added fields ONLY where independently supported by stored source evidence.

        STRICT SAFETY GUARANTEES:
          - Never deletes or resets the database.
          - Never fabricates claim_type, diagnosis, procedure, claim_amount, or admission_date.
          - Never copies primary_amount or approved_amount into claim_amount.
          - Preserves all existing records, evidence, human-review history, and audit logs verbatim.
        """
        with self._connect(read_only=False) as conn:
            version_before = int(conn.execute("PRAGMA user_version").fetchone()[0])
            table_existed = (
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='claims_records'"
                ).fetchone()
                is not None
            )

            # 1. Create base tables if missing (no-op on pre-existing legacy DBs).
            conn.executescript(_TABLES_SQL)

            # 2. Idempotently add any missing columns BEFORE creating indexes referencing those columns.
            existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(claims_records)").fetchall()}
            added_cols: list[str] = []
            for col_name, col_def in _EXTRA_COLUMNS:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE claims_records ADD COLUMN {col_name} {col_def}")
                    added_cols.append(col_name)

            # 3. Create indexes strictly AFTER column migrations succeed.
            conn.executescript(_INDEXES_SQL)

            # 4. Evidence-grounded backfill for legacy/partially migrated rows (ONLY where independently supported).
            #    Also clears any v2-era EOB billed_amount values mistakenly copied into claim_amount (v2 -> v3).
            backfilled_rows = 0
            billed_cleared_rows = 0
            if added_cols or (table_existed and version_before < SCHEMA_USER_VERSION):
                legacy_rows = conn.execute(
                    """
                    SELECT record_id, category, review_status, validated_payload_json,
                           evidence_catalogue_json, required_fields_json,
                           claim_type, claim_type_status, claim_type_method,
                           diagnosis, procedure_text, claim_amount, claim_amount_currency, admission_date
                    FROM claims_records
                    WHERE required_fields_json IS NULL
                       OR required_fields_json = '{}'
                       OR required_fields_json = ''
                       OR required_fields_json LIKE '%"claim_amount_source_role": "billed_amount"%'
                    """
                ).fetchall()
                for row in legacy_rows:
                    ev_cat = json.loads(row["evidence_catalogue_json"] or "[]")
                    prev_req = json.loads(row["required_fields_json"] or "{}") if row["required_fields_json"] else {}
                    was_billed_conflated = prev_req.get("claim_amount_source_role") == "billed_amount"
                    # Rejected payloads are NEVER trusted for monetary/clinical backfill
                    payload = (
                        json.loads(row["validated_payload_json"])
                        if (row["review_status"] != "rejected" and row["validated_payload_json"])
                        else None
                    )
                    req = extract_required_assignment_fields(
                        category=row["category"],
                        payload_dict=payload,
                        evidence_catalogue=ev_cat,
                    )
                    ct_det = req.get("claim_type_details") or {}
                    # Preserve any already-populated values from partially upgraded DBs; never fabricate!
                    new_ct = row["claim_type"] if row["claim_type"] is not None else req.get("claim_type")
                    new_ct_status = (
                        row["claim_type_status"]
                        if (row["claim_type"] is not None and row["claim_type_status"])
                        else ct_det.get("status", "unresolved")
                    )
                    new_ct_method = (
                        row["claim_type_method"]
                        if (row["claim_type"] is not None and row["claim_type_method"])
                        else ct_det.get("classification_method", "abstained_insufficient_source_evidence")
                    )
                    new_diag = row["diagnosis"] if row["diagnosis"] is not None else req.get("diagnosis")
                    new_proc = row["procedure_text"] if row["procedure_text"] is not None else req.get("procedure")
                    if was_billed_conflated:
                        new_amt = req.get("claim_amount")
                        new_amt_cur = req.get("claim_amount_currency")
                        billed_cleared_rows += 1
                    else:
                        new_amt = row["claim_amount"] if row["claim_amount"] is not None else req.get("claim_amount")
                        new_amt_cur = (
                            row["claim_amount_currency"]
                            if row["claim_amount_currency"] is not None
                            else req.get("claim_amount_currency")
                        )
                    new_adm = row["admission_date"] if row["admission_date"] is not None else req.get("admission_date")

                    conn.execute(
                        """
                        UPDATE claims_records
                        SET claim_type = ?,
                            claim_type_status = ?,
                            claim_type_method = ?,
                            diagnosis = ?,
                            procedure_text = ?,
                            claim_amount = ?,
                            claim_amount_currency = ?,
                            admission_date = ?,
                            required_fields_json = ?
                        WHERE record_id = ?
                        """,
                        (
                            new_ct,
                            new_ct_status,
                            new_ct_method,
                            new_diag,
                            new_proc,
                            new_amt,
                            new_amt_cur,
                            new_adm,
                            json.dumps(req),
                            row["record_id"],
                        ),
                    )
                    backfilled_rows += 1

            # 5. Advance SQLite PRAGMA user_version cleanly.
            if version_before < SCHEMA_USER_VERSION:
                conn.execute(f"PRAGMA user_version = {SCHEMA_USER_VERSION}")

            # 6. Record non-destructive schema migration audit event only when an existing DB was upgraded.
            if table_existed and (added_cols or version_before < SCHEMA_USER_VERSION):
                conn.execute(
                    """
                    INSERT INTO processing_audit_log (event_id, record_id, example_id, stage, status, details_json, created_at_utc)
                    VALUES (?, NULL, NULL, 'schema_migration', 'completed', ?, ?)
                    """,
                    (
                        str(uuid4()),
                        json.dumps(
                            {
                                "schema_version_before": version_before,
                                "schema_version_after": SCHEMA_USER_VERSION,
                                "added_columns": added_cols,
                                "backfilled_rows": backfilled_rows,
                                "billed_amount_conflation_cleared_rows": billed_cleared_rows,
                                "fabricated_values": False,
                                "primary_or_approved_copied_to_claim_amount": False,
                            }
                        ),
                        _now_utc(),
                    ),
                )

    def upsert_pipeline_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """Persist a synthetic pipeline output strictly as PROVISIONAL (pending human verification)."""
        if not result.get("is_synthetic", False):
            raise PermissionError("Refused non-synthetic record: only synthetic demonstration data is permitted.")

        now = _now_utc()
        haud = result.get("hybrid_audit") or {}
        entities = result.get("entities") or {}
        money = result.get("money_summary") or {}
        req_fields = result.get("required_fields") or extract_required_assignment_fields(
            category=result["category"],
            payload_dict=result.get("validated_payload"),
            evidence_catalogue=result.get("evidence_catalogue") or [],
        )
        ct_det = req_fields.get("claim_type_details") or {}

        with self._connect(read_only=False) as conn:
            existing = conn.execute(
                "SELECT record_id FROM claims_records WHERE example_id = ?",
                (result["example_id"],),
            ).fetchone()
            record_id = existing["record_id"] if existing else str(uuid4())

            conn.execute(
                """
                INSERT INTO claims_records (
                    record_id, example_id, is_synthetic, category, modality, stress_condition,
                    document_reference, patient_name, provider_name,
                    claim_type, claim_type_status, claim_type_method,
                    diagnosis, procedure_text, claim_amount, claim_amount_currency, admission_date,
                    inference_mode, prediction_source, decoding_mode, source_job_id, source_commit,
                    mvp_contract_version, validation_config_version, hybrid_policy_version,
                    partial_recovery_enabled, review_status, human_review_required, human_approval_status,
                    primary_amount, approved_amount, currency, unresolved_monetary_fields_count,
                    line_items_recovered_count, identifiers_recovered_count, partial_quarantined_count,
                    raw_json_sha256, repaired_json_sha256, merged_json_sha256,
                    required_fields_json, money_summary_json, validated_payload_json, raw_prediction_json,
                    evidence_catalogue_json, financial_checks_json, validation_issues_json,
                    review_reasons_json, hybrid_audit_json, created_at_utc, updated_at_utc
                ) VALUES (
                    ?, ?, 1, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, 'pending',
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?
                )
                ON CONFLICT(example_id) DO UPDATE SET
                    category=excluded.category,
                    modality=excluded.modality,
                    stress_condition=excluded.stress_condition,
                    document_reference=excluded.document_reference,
                    patient_name=excluded.patient_name,
                    provider_name=excluded.provider_name,
                    claim_type=excluded.claim_type,
                    claim_type_status=excluded.claim_type_status,
                    claim_type_method=excluded.claim_type_method,
                    diagnosis=excluded.diagnosis,
                    procedure_text=excluded.procedure_text,
                    claim_amount=excluded.claim_amount,
                    claim_amount_currency=excluded.claim_amount_currency,
                    admission_date=excluded.admission_date,
                    inference_mode=excluded.inference_mode,
                    prediction_source=excluded.prediction_source,
                    decoding_mode=excluded.decoding_mode,
                    source_job_id=excluded.source_job_id,
                    source_commit=excluded.source_commit,
                    mvp_contract_version=excluded.mvp_contract_version,
                    validation_config_version=excluded.validation_config_version,
                    hybrid_policy_version=excluded.hybrid_policy_version,
                    partial_recovery_enabled=excluded.partial_recovery_enabled,
                    review_status=excluded.review_status,
                    human_review_required=excluded.human_review_required,
                    human_approval_status='pending',
                    primary_amount=excluded.primary_amount,
                    approved_amount=excluded.approved_amount,
                    currency=excluded.currency,
                    unresolved_monetary_fields_count=excluded.unresolved_monetary_fields_count,
                    line_items_recovered_count=excluded.line_items_recovered_count,
                    identifiers_recovered_count=excluded.identifiers_recovered_count,
                    partial_quarantined_count=excluded.partial_quarantined_count,
                    raw_json_sha256=excluded.raw_json_sha256,
                    repaired_json_sha256=excluded.repaired_json_sha256,
                    merged_json_sha256=excluded.merged_json_sha256,
                    required_fields_json=excluded.required_fields_json,
                    money_summary_json=excluded.money_summary_json,
                    validated_payload_json=excluded.validated_payload_json,
                    raw_prediction_json=excluded.raw_prediction_json,
                    evidence_catalogue_json=excluded.evidence_catalogue_json,
                    financial_checks_json=excluded.financial_checks_json,
                    validation_issues_json=excluded.validation_issues_json,
                    review_reasons_json=excluded.review_reasons_json,
                    hybrid_audit_json=excluded.hybrid_audit_json,
                    updated_at_utc=excluded.updated_at_utc
                """,
                (
                    record_id,
                    result["example_id"],
                    result["category"],
                    result.get("modality", "canonical_text"),
                    result.get("stress_condition", "clean"),
                    entities.get("document_reference"),
                    entities.get("patient_name"),
                    entities.get("provider_name"),
                    req_fields.get("claim_type"),
                    ct_det.get("status", "unresolved"),
                    ct_det.get("classification_method", "abstained_insufficient_source_evidence"),
                    req_fields.get("diagnosis"),
                    req_fields.get("procedure"),
                    req_fields.get("claim_amount"),
                    req_fields.get("claim_amount_currency"),
                    req_fields.get("admission_date"),
                    result["inference_mode"],
                    result["prediction_source"],
                    result["decoding_mode"],
                    result.get("source_job_id"),
                    result.get("source_commit"),
                    result["mvp_contract_version"],
                    result["validation_config_version"],
                    result["hybrid_policy_version"],
                    1 if result.get("partial_recovery_enabled", True) else 0,
                    result["review_status"],
                    1 if result.get("human_review_required", True) else 0,
                    money.get("primary_amount"),
                    money.get("approved_amount"),
                    money.get("currency"),
                    int(money.get("unresolved_monetary_fields_count", 0)),
                    int(haud.get("line_items_recovered_count", 0)),
                    int(haud.get("identifiers_recovered_count", 0)),
                    len(haud.get("partial_recovered_fields") or []),
                    haud.get("raw_json_sha256", ""),
                    haud.get("repaired_json_sha256"),
                    haud.get("merged_json_sha256"),
                    json.dumps(req_fields),
                    json.dumps(money),
                    json.dumps(result["validated_payload"]) if result.get("validated_payload") is not None else None,
                    result.get("raw_prediction_json", "{}"),
                    json.dumps(result.get("evidence_catalogue") or []),
                    json.dumps(result.get("financial_checks") or []),
                    json.dumps(result.get("validation_issues") or []),
                    json.dumps(result.get("review_reasons") or []),
                    json.dumps(haud),
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO processing_audit_log (event_id, record_id, example_id, stage, status, details_json, created_at_utc)
                VALUES (?, ?, ?, 'hybrid_validation_persist', 'completed', ?, ?)
                """,
                (
                    str(uuid4()),
                    record_id,
                    result["example_id"],
                    json.dumps(
                        {
                            "review_status": result["review_status"],
                            "claim_type": req_fields.get("claim_type"),
                            "inference_mode": result["inference_mode"],
                            "validation_config_version": result["validation_config_version"],
                        }
                    ),
                    now,
                ),
            )
        return self.get_record(record_id)

    def record_human_review(
        self,
        record_id_or_example_id: str,
        *,
        reviewer_id: str,
        decision: str,
        resolution_notes: str,
    ) -> dict[str, Any]:
        if decision not in ("human_approved", "human_rejected"):
            raise ValueError("Human review decision must be 'human_approved' or 'human_rejected'.")
        if not reviewer_id.strip():
            raise ValueError("reviewer_id is required.")
        if not resolution_notes.strip():
            raise ValueError("resolution_notes are required to record human verification.")

        now = _now_utc()
        with self._connect(read_only=False) as conn:
            row = conn.execute(
                "SELECT * FROM claims_records WHERE record_id = ? OR example_id = ?",
                (record_id_or_example_id, record_id_or_example_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Record not found: {record_id_or_example_id}")
            if row["review_status"] == "rejected" and decision == "human_approved":
                raise ValueError(
                    "Rejected documents cannot be human-approved into extracted analytics; re-enter manually or mark human_rejected."
                )

            conn.execute(
                "UPDATE claims_records SET human_approval_status = ?, updated_at_utc = ? WHERE record_id = ?",
                (decision, now, row["record_id"]),
            )
            conn.execute(
                """
                INSERT INTO human_review_audit_log (
                    audit_id, record_id, example_id, reviewer_id, decision,
                    previous_review_status, previous_human_approval_status, resolution_notes,
                    raw_json_sha256, merged_json_sha256, policy_versions_json, reviewed_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    row["record_id"],
                    row["example_id"],
                    reviewer_id.strip(),
                    decision,
                    row["review_status"],
                    row["human_approval_status"],
                    resolution_notes.strip(),
                    row["raw_json_sha256"],
                    row["merged_json_sha256"],
                    json.dumps(
                        {
                            "mvp_contract": row["mvp_contract_version"],
                            "validator": row["validation_config_version"],
                            "hybrid": row["hybrid_policy_version"],
                        }
                    ),
                    now,
                ),
            )
        return self.get_record(row["record_id"])

    def _row_to_summary(self, row: sqlite3.Row) -> dict[str, Any]:
        trusted = (row["review_status"] == "validated" and row["human_approval_status"] == "human_approved")
        return {
            "record_id": row["record_id"],
            "example_id": row["example_id"],
            "is_synthetic": bool(row["is_synthetic"]),
            "category": row["category"],
            "document_type": row["category"],
            "modality": row["modality"],
            "stress_condition": row["stress_condition"],
            "document_reference": row["document_reference"],
            "patient_name": row["patient_name"],
            "provider_name": row["provider_name"],
            "claim_type": row["claim_type"],
            "claim_type_status": row["claim_type_status"],
            "claim_type_method": row["claim_type_method"],
            "diagnosis": row["diagnosis"],
            "procedure": row["procedure_text"],
            "claim_amount": row["claim_amount"],
            "claim_amount_currency": row["claim_amount_currency"],
            "admission_date": row["admission_date"],
            "inference_mode": row["inference_mode"],
            "prediction_source": row["prediction_source"],
            "decoding_mode": row["decoding_mode"],
            "review_status": row["review_status"],
            "human_review_required": bool(row["human_review_required"]),
            "human_approval_status": row["human_approval_status"],
            "trusted_for_payment_totals": trusted,
            "primary_amount": row["primary_amount"],
            "approved_amount": row["approved_amount"],
            "currency": row["currency"],
            "unresolved_monetary_fields_count": row["unresolved_monetary_fields_count"],
            "line_items_recovered_count": row["line_items_recovered_count"],
            "identifiers_recovered_count": row["identifiers_recovered_count"],
            "partial_quarantined_count": row["partial_quarantined_count"],
            "raw_json_sha256": row["raw_json_sha256"],
            "merged_json_sha256": row["merged_json_sha256"],
            "updated_at_utc": row["updated_at_utc"],
        }

    def list_records(
        self,
        *,
        review_status: str | None = None,
        category: str | None = None,
        claim_type: str | None = None,
        human_approval_status: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses = ["is_synthetic = 1"]
        params: list[Any] = []
        if review_status:
            clauses.append("review_status = ?")
            params.append(review_status)
        if category:
            clauses.append("category = ?")
            params.append(category)
        if claim_type:
            clauses.append("lower(claim_type) = lower(?)")
            params.append(claim_type)
        if human_approval_status:
            clauses.append("human_approval_status = ?")
            params.append(human_approval_status)
        sql = f"SELECT * FROM claims_records WHERE {' AND '.join(clauses)} ORDER BY updated_at_utc DESC, example_id ASC LIMIT ?"
        params.append(limit)
        with self._connect(read_only=True) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_summary(r) for r in rows]

    def get_record(self, record_id_or_example_id: str) -> dict[str, Any]:
        with self._connect(read_only=True) as conn:
            row = conn.execute(
                "SELECT * FROM claims_records WHERE record_id = ? OR example_id = ?",
                (record_id_or_example_id, record_id_or_example_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Record not found: {record_id_or_example_id}")
            audits = conn.execute(
                "SELECT * FROM human_review_audit_log WHERE record_id = ? ORDER BY reviewed_at_utc DESC",
                (row["record_id"],),
            ).fetchall()

        out = self._row_to_summary(row)
        out.update(
            {
                "source_job_id": row["source_job_id"],
                "source_commit": row["source_commit"],
                "mvp_contract_version": row["mvp_contract_version"],
                "validation_config_version": row["validation_config_version"],
                "hybrid_policy_version": row["hybrid_policy_version"],
                "partial_recovery_enabled": bool(row["partial_recovery_enabled"]),
                "repaired_json_sha256": row["repaired_json_sha256"],
                "required_fields": json.loads(row["required_fields_json"]) if row["required_fields_json"] else {},
                "money_summary": json.loads(row["money_summary_json"]),
                "validated_payload": json.loads(row["validated_payload_json"]) if row["validated_payload_json"] else None,
                "raw_prediction_json": row["raw_prediction_json"],
                "evidence_catalogue": json.loads(row["evidence_catalogue_json"]),
                "financial_checks": json.loads(row["financial_checks_json"]),
                "validation_issues": json.loads(row["validation_issues_json"]),
                "review_reasons": json.loads(row["review_reasons_json"]),
                "hybrid_audit": json.loads(row["hybrid_audit_json"]),
                "human_review_history": [dict(a) for a in audits],
                "provisional_disclaimer": PROVISIONAL_DISCLAIMER,
            }
        )
        return out

    def get_analytics(self) -> dict[str, Any]:
        with self._connect(read_only=True) as conn:
            rows = conn.execute("SELECT * FROM claims_records WHERE is_synthetic = 1").fetchall()

        by_review = defaultdict(int)
        by_approval = defaultdict(int)
        by_category = defaultdict(int)
        by_claim_type = defaultdict(int)

        trusted_validated_approved: dict[str, Decimal] = defaultdict(Decimal)
        human_approved_post_review: dict[str, Decimal] = defaultdict(Decimal)
        provisional_pending_validated: dict[str, Decimal] = defaultdict(Decimal)
        isolated_review_required_pending: dict[str, Decimal] = defaultdict(Decimal)

        trusted_count = 0
        post_review_approved_count = 0
        provisional_validated_count = 0
        isolated_review_count = 0
        rejected_excluded_count = 0
        unresolved_monetary_total = 0
        line_items_recovered_total = 0
        identifiers_recovered_total = 0
        partial_quarantined_total = 0
        financial_discrepancy_records = 0

        for r in rows:
            rs = r["review_status"]
            ha = r["human_approval_status"]
            by_review[rs] += 1
            by_approval[ha] += 1
            by_category[r["category"]] += 1
            by_claim_type[r["claim_type"] or "unresolved"] += 1

            unresolved_monetary_total += int(r["unresolved_monetary_fields_count"])
            line_items_recovered_total += int(r["line_items_recovered_count"])
            identifiers_recovered_total += int(r["identifiers_recovered_count"])
            partial_quarantined_total += int(r["partial_quarantined_count"])

            fchecks = json.loads(r["financial_checks_json"])
            if any(fc.get("outcome") == "failed" for fc in fchecks):
                financial_discrepancy_records += 1

            amt_str = r["primary_amount"]
            curr = r["currency"]
            amt_dec = Decimal(amt_str) if (amt_str is not None and curr is not None) else None

            if rs == "rejected":
                rejected_excluded_count += 1
            elif rs == "validated" and ha == "human_approved":
                trusted_count += 1
                if amt_dec is not None:
                    trusted_validated_approved[curr] += amt_dec
            elif rs == "review_required" and ha == "human_approved":
                post_review_approved_count += 1
                if amt_dec is not None:
                    human_approved_post_review[curr] += amt_dec
            elif rs == "validated" and ha == "pending":
                provisional_validated_count += 1
                if amt_dec is not None:
                    provisional_pending_validated[curr] += amt_dec
            elif rs == "review_required":
                isolated_review_count += 1
                if amt_dec is not None:
                    isolated_review_required_pending[curr] += amt_dec

        def _fmt(d: dict[str, Decimal]) -> dict[str, str]:
            return {k: f"{v:.2f}" for k, v in sorted(d.items())}

        return {
            "database_isolation": {
                "engine": "isolated_local_sqlite_synthetic_only",
                "db_path": str(self.db_path),
                "synthetic_only_check_enforced": True,
                "mvp_contract_version": MVP_CONTRACT_VERSION,
                "independent_confirmation_status": "NOT_EXECUTED",
            },
            "total_synthetic_records": len(rows),
            "counts_by_review_status": dict(sorted(by_review.items())),
            "counts_by_human_approval_status": dict(sorted(by_approval.items())),
            "counts_by_category": dict(sorted(by_category.items())),
            "counts_by_claim_type": dict(sorted(by_claim_type.items())),
            "payment_total_isolation": {
                "rule": "ONLY review_status='validated' AND human_approval_status='human_approved' enter trusted_payment_totals. Pending, review_required, and rejected records are strictly excluded. Unresolved/unreadable amounts remain NULL and are NEVER counted as 0.00.",
                "trusted_payment_totals_validated_and_human_approved": {
                    "record_count": trusted_count,
                    "totals_by_currency": _fmt(trusted_validated_approved),
                },
                "human_approved_after_review_separate_bucket": {
                    "record_count": post_review_approved_count,
                    "totals_by_currency": _fmt(human_approved_post_review),
                },
                "provisional_pending_validated_excluded_from_trusted": {
                    "record_count": provisional_validated_count,
                    "totals_by_currency": _fmt(provisional_pending_validated),
                },
                "isolated_review_required_excluded_from_trusted": {
                    "record_count": isolated_review_count,
                    "reference_amounts_by_currency_unverified": _fmt(isolated_review_required_pending),
                },
                "rejected_records_excluded": rejected_excluded_count,
                "unresolved_monetary_fields_never_zeroed_count": unresolved_monetary_total,
            },
            "safety_and_recovery_telemetry": {
                "line_items_deterministically_recovered": line_items_recovered_total,
                "clean_identifiers_deterministically_recovered": identifiers_recovered_total,
                "ocr_corrupted_fields_quarantined_partial_recovery": partial_quarantined_total,
                "records_with_financial_reconciliation_discrepancy": financial_discrepancy_records,
            },
            "provisional_disclaimer": PROVISIONAL_DISCLAIMER,
        }

