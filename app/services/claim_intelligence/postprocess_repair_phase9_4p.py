"""Phase 9.4P — Versioned Lossless Structural Repair & Evidence-Grounded Partial Recovery.

STRICT SAFETY INVARIANTS:
  - Separate versioned post-processing contracts (never mutates v1/v2/v3 validators or Pydantic schemas).
  - Never accesses development or confirmation gold annotations at runtime.
  - Never hardcodes record IDs, names, failed identifiers, corrupted strings, or document hashes.
  - Structural repair (claims-structural-repair-v1.0.0):
      * Applies ONLY explicitly authorized 1:1 lossless field aliases (AlternativeObservation observed_value -> raw_value).
      * Rejects conflicting/duplicate alias keys if both keys exist.
      * Inspects unexpected extra keys (e.g. conversion_note) and REJECTS unsupported conversion/policy/financial
        assertions and any unmapped extra keys; never silently discards evidence or uncertainty information.
      * Preserves raw JSON and repaired JSON separately with SHA-256 digests and full audit trail.
      * Always revalidates the complete repaired output under the original strict Pydantic schema and 8-layer validator.
  - Evidence-grounded partial recovery (claims-partial-recovery-v1.0.0):
      * Applies ONLY when a strict-schema-valid payload fails evidence_provenance solely on evidence_value_unsupported
        AND the verified cited source span deterministically exhibits OCR corruption / illegibility.
      * Refuses recovery on clean-source hallucinations or any locator/text/offset integrity error.
      * Quarantines ONLY the unsupported corrupted field to status='unreadable', value=None while preserving exact
        source evidence verbatim. Never infers hidden digits, never converts unreadable values to zero, never infers
        payment from total/balance, and never treats unresolved financial equations as passed.
      * Revalidates strictly and enforces review_status == 'review_required' (NEVER promotes rejected -> validated).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import re
from typing import Any

from app.schemas.document_classification import DocumentClassificationResult
from app.schemas.document_extraction import ExtractionResult
from app.schemas.structured_claims import (
    ModelExecutionMetadata,
    SchemaRouteDecision,
    StructuredExtractionEnvelope,
    StructuredValidationResult,
)
from app.services.claim_intelligence.structured_validation import (
    ValidationConfig,
    _EXPLICIT_ILLEGIBLE_SOURCE_RE,
    _norm,
    _strict_parse_json,
    validate_structured_payload,
)

STRUCTURAL_REPAIR_POLICY_VERSION = "claims-structural-repair-v1.0.0"
PARTIAL_RECOVERY_POLICY_VERSION = "claims-partial-recovery-v1.0.0"
PARTIAL_RECOVERY_EVAL_CONTRACT_VERSION = "claims-partial-recovery-eval-v1.0.0"

# Explicitly authorized, semantically equivalent 1:1 lossless field aliases.
# Keyed by parent container semantics; NO general-purpose schema relaxation.
AUTHORIZED_ALTERNATIVE_OBSERVATION_ALIASES: dict[str, str] = {
    "observed_value": "raw_value",
}

_CONVERSION_OR_ASSERTION_KEY_RE = re.compile(
    r"(?:conversion|exchange|rate|policy|assumed|inferred|estimated|derived_value|override|adjusted|corrected)",
    re.I,
)
_CONVERSION_OR_ASSERTION_VAL_RE = re.compile(
    r"\b(?:convert(?:ed|ing|sion)?|exchange\s+rate|per\s+claim\s+policy|per\s+policy|assumed|inferred|estimated|reconstructed)\b",
    re.I,
)
_EVIDENCE_OR_UNCERTAINTY_KEY_RE = re.compile(
    r"(?:evidence|citation|locator|source|uncertainty|conflict|ambigu|unreadable|warning|reason|note)",
    re.I,
)

# Deterministic OCR-corrupted numeric/glyph token detector for source spans (no gold/record hardcoding).
_CORRUPTED_SOURCE_NUMERIC_RE = re.compile(
    r"(?:"
    r"[@#?!~*]+\.\d+"  # e.g. @.00
    r"|\d+\.[A-Za-z0-9@#?!~*]*[A-Za-z@#?!~*]+[A-Za-z0-9@#?!~*]*"  # e.g. 146.e@, 297.e0, 211.0@, 1250.7a
    r"|\d+[@#?!~*]+"  # e.g. 6@, 146@
    r"|[@#?!~*]+\d+"  # e.g. @00
    r"|\b\d+[A-Za-z@#?!~*]+\d+\b"  # e.g. 1O0, 5ee -> handled below too
    r"|\b\d+[OoIlS]{1,2}\.\d+"  # confusable letter inside decimal e.g. 1O0.00
    r"|\b\d+[A-Za-z]{1,2}\s+(?:mg|mcg|g|ml|units?)\b"  # e.g. 5ee mg (requires whitespace before unit so '50mg' is never misclassified)
    r")"
)
_PATH_TOKEN_RE = re.compile(r"([^\.\[\]]+)|\[(\d+)\]")


def _sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _get_by_schema_loc(obj: Any, loc_path: str) -> tuple[bool, Any]:
    """Traverse a Pydantic dot-separated field_path (e.g. 'insurer_contribution.conversion_note' or 'a.1.b')."""
    cur = obj
    if not loc_path or loc_path == "$":
        return True, cur
    for part in loc_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return False, None
    return True, cur


def _get_by_validation_path(obj: Any, field_path: str) -> tuple[bool, Any]:
    """Traverse a _walk_extracted_fields path (e.g. 'amount_paid', 'line_items[0].allowed_amount')."""
    cur = obj
    for m in _PATH_TOKEN_RE.finditer(field_path):
        key, idx_str = m.group(1), m.group(2)
        if key is not None:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                return False, None
        elif idx_str is not None:
            idx = int(idx_str)
            if isinstance(cur, list) and 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                return False, None
    return True, cur


def classify_unexpected_extra_key(field_path: str, key_name: str, value: Any) -> tuple[str, str]:
    """Classify an unexpected extra_forbidden JSON key strictly without ever silently discarding it."""
    val_str = str(value) if value is not None else ""
    if _CONVERSION_OR_ASSERTION_KEY_RE.search(key_name) or _CONVERSION_OR_ASSERTION_VAL_RE.search(val_str):
        return (
            "unsupported_conversion_or_assertion",
            f"Unexpected key '{key_name}' at '{field_path}' makes an unsupported conversion, policy, or inferred-value assertion; repair rejected.",
        )
    if _EVIDENCE_OR_UNCERTAINTY_KEY_RE.search(key_name):
        return (
            "unmapped_evidence_or_uncertainty",
            f"Unexpected key '{key_name}' at '{field_path}' may carry evidence or uncertainty metadata and cannot be silently discarded; repair rejected.",
        )
    return (
        "unmapped_extra_key",
        f"Unexpected key '{key_name}' at '{field_path}' is not an authorized lossless schema alias; repair rejected.",
    )


@dataclass
class StructuralRepairAudit:
    policy_version: str = STRUCTURAL_REPAIR_POLICY_VERSION
    raw_json_sha256: str = ""
    repaired_json_sha256: str | None = None
    json_parsed: bool = False
    parse_error: str | None = None
    repair_attempted: bool = False
    repair_applied: bool = False
    repair_rejected_reason: str | None = None
    operations: list[dict[str, Any]] = field(default_factory=list)
    rejected_extra_keys: list[dict[str, Any]] = field(default_factory=list)
    original_schema_valid: bool | None = None
    repaired_schema_valid: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_authorized_structural_repair(
    raw_payload: bytes | str | dict,
    *,
    max_payload_bytes: int = 512_000,
) -> tuple[dict | None, StructuralRepairAudit]:
    """Apply ONLY explicitly authorized, lossless 1:1 structural aliases without mutating raw input.

    Returns (repaired_dict_or_None, audit). If no authorized alias applies, or any conflicting alias key
    is detected, returns (None, audit) so the caller preserves the original raw payload unchanged.
    """
    raw_text = (
        raw_payload
        if isinstance(raw_payload, str)
        else (raw_payload.decode("utf-8", errors="replace") if isinstance(raw_payload, bytes) else _canonical_json(raw_payload))
    )
    audit = StructuralRepairAudit(raw_json_sha256=_sha256_text(raw_text))

    parsed, parse_err = _strict_parse_json(raw_payload, max_payload_bytes)
    if parse_err is not None or parsed is None:
        audit.json_parsed = False
        audit.parse_error = parse_err
        audit.repair_rejected_reason = f"json_{parse_err}"
        return None, audit

    audit.json_parsed = True
    candidate = deepcopy(parsed)
    operations: list[dict[str, Any]] = []
    conflict_reason: str | None = None

    def _walk(node: Any, path: str) -> None:
        nonlocal conflict_reason
        if conflict_reason is not None:
            return
        if isinstance(node, dict):
            # Inspect AlternativeObservation items inside an ExtractedField's 'alternatives' list.
            alts = node.get("alternatives")
            if isinstance(alts, list) and ("status" in node or "value" in node):
                for idx, item in enumerate(alts):
                    alt_path = f"{path}.alternatives[{idx}]" if path else f"alternatives[{idx}]"
                    if not isinstance(item, dict):
                        continue
                    for alias_key, canonical_key in AUTHORIZED_ALTERNATIVE_OBSERVATION_ALIASES.items():
                        if alias_key not in item:
                            continue
                        audit.repair_attempted = True
                        if canonical_key in item:
                            conflict_reason = (
                                f"repair_rejected_conflicting_alias_key:{alt_path}:"
                                f"both_{alias_key}_and_{canonical_key}_present"
                            )
                            return
                        alias_val = item[alias_key]
                        if not isinstance(alias_val, str) or not alias_val.strip():
                            conflict_reason = (
                                f"repair_rejected_invalid_alias_value:{alt_path}.{alias_key}"
                            )
                            return
                        item[canonical_key] = item.pop(alias_key)
                        operations.append(
                            {
                                "operation": "lossless_field_alias_rename",
                                "container_type": "AlternativeObservation",
                                "path": alt_path,
                                "from_key": alias_key,
                                "to_key": canonical_key,
                                "value_preview": alias_val[:80],
                                "lossless": True,
                                "evidence_preserved": True,
                                "reason": (
                                    "AlternativeObservation 'observed_value' is a 1:1 semantically equivalent "
                                    "lexical alias for canonical 'raw_value' when 'raw_value' is absent."
                                ),
                            }
                        )
            for k, v in node.items():
                child_path = f"{path}.{k}" if path else k
                _walk(v, child_path)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    _walk(candidate, "")

    if conflict_reason is not None:
        audit.repair_applied = False
        audit.repair_rejected_reason = conflict_reason
        return None, audit

    if not operations:
        audit.repair_applied = False
        return None, audit

    audit.operations = operations
    audit.repair_applied = True
    audit.repaired_json_sha256 = _sha256_text(_canonical_json(candidate))
    return candidate, audit


def audit_rejected_extra_keys(
    raw_or_candidate: dict[str, Any],
    validation_result: StructuredValidationResult,
) -> list[dict[str, Any]]:
    """Inspect every schema_extra_forbidden issue and record explicit classification & refusal rationale."""
    findings: list[dict[str, Any]] = []
    for issue in validation_result.issues:
        if issue.layer == "category_schema" and issue.rule_id == "schema_extra_forbidden":
            found, val = _get_by_schema_loc(raw_or_candidate, issue.field_path)
            key_name = issue.field_path.split(".")[-1] if issue.field_path else ""
            classification, reason = classify_unexpected_extra_key(issue.field_path, key_name, val if found else None)
            findings.append(
                {
                    "field_path": issue.field_path,
                    "key_name": key_name,
                    "value_present": found,
                    "value_preview": (str(val)[:160] if found and val is not None else None),
                    "classification": classification,
                    "action": "rejected_no_silent_discard",
                    "reason": reason,
                }
            )
    return findings


def source_span_has_corrupted_or_unreadable_evidence(source_text: str) -> tuple[bool, list[str]]:
    """Deterministically detect OCR corruption or explicit illegibility in a cited source span."""
    norm_txt = _norm(source_text)
    triggers: list[str] = []
    if _EXPLICIT_ILLEGIBLE_SOURCE_RE.search(norm_txt):
        triggers.append("explicit_illegibility_marker")
    for m in _CORRUPTED_SOURCE_NUMERIC_RE.finditer(norm_txt):
        tok = m.group(0)
        # Exclude legitimate scientific/unit expressions like '1.73m2' in eGFR units (mL/min/1.73m2).
        if tok.lower() == "1.73m2" and "ml/min/1.73m2" in norm_txt.lower():
            continue
        triggers.append(f"corrupted_numeric_token:{tok}")
    return bool(triggers), sorted(set(triggers))


@dataclass
class PartialRecoveryAudit:
    policy_version: str = PARTIAL_RECOVERY_POLICY_VERSION
    eval_contract_version: str = PARTIAL_RECOVERY_EVAL_CONTRACT_VERSION
    recovery_attempted: bool = False
    recovery_applied: bool = False
    recovery_rejected_reason: str | None = None
    original_review_status: str = ""
    final_review_status: str = ""
    quarantined_fields: list[dict[str, Any]] = field(default_factory=list)
    independently_verified_observed_fields_count: int = 0
    financial_checks_after_recovery: list[dict[str, Any]] = field(default_factory=list)
    promoted_to_validated: bool = False  # Must ALWAYS be False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_evidence_grounded_partial_recovery(
    resolved_payload: dict[str, Any],
    initial_result: StructuredValidationResult,
    *,
    extraction: ExtractionResult,
    classification: DocumentClassificationResult,
    route: SchemaRouteDecision,
    model_metadata: ModelExecutionMetadata | None = None,
    config: ValidationConfig | None = None,
) -> tuple[StructuredExtractionEnvelope | None, StructuredValidationResult, PartialRecoveryAudit]:
    """Safely quarantine unsupported OCR-corrupted fields to status='unreadable' and revalidate strictly.

    Never infers missing digits or zero, never masks clean-source hallucinations, never recovers locator
    fabrication errors, never treats unresolved financial checks as passed, and NEVER promotes to 'validated'.
    """
    audit = PartialRecoveryAudit(
        original_review_status=initial_result.review_status,
        final_review_status=initial_result.review_status,
    )
    if initial_result.review_status != "rejected":
        return None, initial_result, audit

    error_issues = [i for i in initial_result.issues if i.severity == "error"]
    if not error_issues:
        audit.recovery_rejected_reason = "no_error_issues_to_quarantine"
        return None, initial_result, audit

    # Must ALREADY pass strict JSON and strict Pydantic schema validation, and have ONLY evidence_value_unsupported errors.
    non_recoverable = [
        i for i in error_issues
        if not (i.layer == "evidence_provenance" and i.rule_id == "evidence_value_unsupported")
    ]
    if non_recoverable:
        audit.recovery_rejected_reason = (
            "non_recoverable_errors_present:"
            + ",".join(sorted({f"{i.layer}:{i.rule_id}" for i in non_recoverable}))
        )
        return None, initial_result, audit

    audit.recovery_attempted = True
    candidate = deepcopy(resolved_payload)
    quarantined: list[dict[str, Any]] = []

    for err in error_issues:
        fpath = err.field_path
        found, fld = _get_by_validation_path(candidate, fpath)
        if not found or not isinstance(fld, dict):
            audit.recovery_rejected_reason = f"field_path_not_located:{fpath}"
            return None, initial_result, audit
        if fld.get("status") != "observed":
            audit.recovery_rejected_reason = f"field_not_observed:{fpath}"
            return None, initial_result, audit
        ev_list = fld.get("evidence")
        if not isinstance(ev_list, list) or not ev_list:
            audit.recovery_rejected_reason = f"missing_verified_evidence:{fpath}"
            return None, initial_result, audit

        # Verify independently from cited source spans that the source span truly exhibits OCR corruption/illegibility.
        span_triggers: list[str] = []
        raw_sources: list[str] = []
        for ev in ev_list:
            src_txt = ev.get("source_text", "") if isinstance(ev, dict) else ""
            raw_sources.append(src_txt)
            has_corr, trigs = source_span_has_corrupted_or_unreadable_evidence(src_txt)
            if has_corr:
                span_triggers.extend(trigs)

        if not span_triggers:
            # Clean source text where model simply hallucinated a wrong number -> MUST STAY REJECTED!
            audit.recovery_rejected_reason = f"partial_recovery_rejected_clean_source_hallucination:{fpath}"
            return None, initial_result, audit

        original_value = deepcopy(fld.get("value"))
        fld["status"] = "unreadable"
        fld["value"] = None
        fld["uncertainty_note"] = (
            "Unsupported observed value quarantined; cited source span contains OCR-corrupted or unreadable evidence."
        )
        quarantined.append(
            {
                "field_path": fpath,
                "original_status": "observed",
                "original_unsupported_value": original_value,
                "quarantined_status": "unreadable",
                "quarantined_value": None,
                "preserved_source_texts": raw_sources,
                "corruption_triggers": sorted(set(span_triggers)),
                "inferred_zero_or_hidden_digits": False,
            }
        )

    # Full strict revalidation under original unmodified Pydantic schema and 8-layer validator.
    reval_env, reval_res = validate_structured_payload(
        candidate,
        extraction=extraction,
        classification=classification,
        route=route,
        model_metadata=model_metadata,
        config=config,
    )

    if reval_env is None or reval_res.review_status != "review_required":
        # Hard guard: NEVER promote a partially recovered document to 'validated'; never accept if still rejected.
        audit.recovery_rejected_reason = f"revalidation_failed_or_invalid_status:{reval_res.review_status}"
        audit.final_review_status = initial_result.review_status
        return None, initial_result, audit

    # Count independently verified observed/derived fields on the strictly revalidated envelope.
    from app.services.claim_intelligence.structured_validation import _walk_extracted_fields

    verified_obs = sum(
        1
        for _, fld_obj in _walk_extracted_fields(reval_env.payload)
        if fld_obj.status in ("observed", "derived") and fld_obj.value is not None
    )

    audit.recovery_applied = True
    audit.final_review_status = reval_res.review_status
    audit.quarantined_fields = quarantined
    audit.independently_verified_observed_fields_count = verified_obs
    audit.financial_checks_after_recovery = [
        {
            "check_id": fc.check_id,
            "outcome": fc.outcome,
            "operands_present": list(fc.operands_present),
            "operands_missing": list(fc.operands_missing),
        }
        for fc in reval_res.financial_checks
    ]
    audit.promoted_to_validated = False
    return reval_env, reval_res, audit
