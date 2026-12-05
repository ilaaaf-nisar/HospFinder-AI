"""Phase 9.4D Versioned Experimental Safety Layer (`claims-safety-remediation-v1.0.0`).

Implements three orthogonal, independently testable deterministic safety remediation layers
WITHOUT mutating the original Phase 8.5 canonical validator or compact evidence resolver:

  1. Complete Raw Citation Accounting (Section 8)
     - Accounts for every supplied raw citation before canonical normalization.
     - Prevents invalid/unknown/malformed/cross-document citations from disappearing silently
       when valid citations are also present in the same field.
     - Emits deterministic issue codes and enforces fail-closed policy.

  2. Narrow Deterministic Field-Role Validation (Section 9)
     - Uses explicit source label-segment associations (robust to OCR punctuation noise).
     - Distinguishes patient, clinician, provider facility, insurer, identifier/reference roles,
       and financial amount roles without blanket-rejecting legitimate shared values.
     - Emits `field_role_conflict` (reject) for clear contradictions and `field_role_uncertain`
       (review_required) for ambiguous associations.

  3. Deterministic Ambiguity & Review-Routing Policy (Section 10)
     - Escalates schema-valid candidates when unreadable required fields, ambiguous numeric
       dates, conflicting/partial dates, missing critical identifiers, missing currency,
       ambiguous medication instructions, unresolved citations, or role conflicts remain.
     - Enforces strict monotonicity: NEVER downgrades `review_required`, `rejected`, or
       `withheld` to `validated`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import re
from typing import Any
import unicodedata

from app.schemas.document_classification import DocumentClassificationResult
from app.schemas.document_extraction import ExtractionResult
from app.schemas.structured_claims import (
    DateObservationValue,
    ExtractedField,
    IdentifierValue,
    MoneyValue,
    PrescriptionExtraction,
    SchemaRouteDecision,
    SignedMoneyValue,
    StructuredExtractionEnvelope,
    StructuredValidationResult,
)
from app.services.claim_intelligence.compact_evidence import (
    EvidenceCatalogue,
    resolve_compact_evidence_in_canonical_payload,
)
from app.services.claim_intelligence.phase9_4d.config import (
    PHASE9_4D_SAFETY_POLICY_VERSION,
)
from app.services.claim_intelligence.structured_validation import (
    _strict_parse_json,
    _walk_extracted_fields,
    validate_structured_payload,
)

_EVIDENCE_ID_RE = re.compile(r"^E\d{3,4}$")
_AMBIGUOUS_NUMERIC_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})(?!\d)")
_EXPLICIT_DATE_FORMAT_RE = re.compile(r"\b(?:dd/mm/yyyy|mm/dd/yyyy|dd-mm-yyyy|mm-dd-yyyy|day/month|month/day)\b", re.I)
_ILLEGIBLE_SOURCE_RE = re.compile(r"(?:\[(?:illegible|unreadable|corrupted|blurred|redacted)\]|\?\?\?|\*\*\*)", re.I)

_AMBIGUOUS_MED_PHRASES: tuple[str, ...] = (
    "use as directed",
    "take as directed",
    "as directed",
    "as advised",
    "per doctor",
    "per physician",
    "per prescriber",
    "see chart",
    "see clinical notes",
    "to be confirmed",
    "dose unclear",
    "unclear directions",
)
_PRN_PHRASES: tuple[str, ...] = ("if needed", "as needed", "prn", "p.r.n.")
_PRN_BOUND_PHRASES: tuple[str, ...] = ("max ", "maximum", "not to exceed", "up to ", "no more than")

_STATUS_RANK: dict[str, int] = {
    "validated": 0,
    "review_required": 1,
    "rejected": 2,
    "withheld": 3,
    "not_evaluable": 2,
}


def _norm_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text)).split()).casefold()


def _norm_label(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFC", label).casefold())
    return " ".join(cleaned.split())


def _literal_in_text(value_str: str, text: str) -> bool:
    needle = _norm_text(value_str)
    if not needle:
        return False
    hay = _norm_text(text)
    if re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", hay) is not None:
        return True
    # Also match formatted decimals (e.g., "1240.50" vs "1,240.50" or "AED.526.05")
    try:
        dec = Decimal(needle)
        from app.services.claim_intelligence.structured_validation import _extract_decimals_from_text

        nums = _extract_decimals_from_text(text)
        if any(n == dec or n == abs(dec) for n in nums):
            return True
    except Exception:
        pass
    return False


@dataclass(frozen=True)
class SafetyIssue:
    rule_id: str
    component: str  # "citation_accounting" | "field_role" | "review_routing"
    severity: str  # "error" | "warning" | "info"
    field_path: str
    message: str
    evidence_ids: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "component": self.component,
            "severity": self.severity,
            "field_path": self.field_path,
            "message": self.message,
            "evidence_ids": list(self.evidence_ids),
            "details": dict(self.details),
        }


# ---------------------------------------------------------------------------
# Component 1: Complete Citation Accounting (Section 8)
# ---------------------------------------------------------------------------

def _walk_raw_citation_lists(node: Any, path: str = ""):
    """Yield (field_path, raw_evidence_list) for every evidence list in raw JSON without modifying it."""
    if isinstance(node, dict):
        if "evidence" in node and isinstance(node["evidence"], list):
            yield path or "$", list(node["evidence"])
        if "alternatives" in node and isinstance(node["alternatives"], list):
            for idx, alt in enumerate(node["alternatives"]):
                if isinstance(alt, dict) and isinstance(alt.get("evidence"), list):
                    yield f"{path}.alternatives[{idx}]" if path else f"alternatives[{idx}]", list(alt["evidence"])
        for k, v in node.items():
            if k not in ("evidence", "alternatives"):
                child = f"{path}.{k}" if path else k
                yield from _walk_raw_citation_lists(v, child)
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            yield from _walk_raw_citation_lists(item, f"{path}[{idx}]")


def audit_raw_citations(
    raw_payload: dict[str, Any],
    catalogue: EvidenceCatalogue,
    *,
    other_group_evidence_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Account for 100% of supplied raw citations before canonical evidence normalization.

    Preserves the raw prediction and original citation lists unchanged.
    Guarantees zero silent discarded invalid citations.
    """
    other_ids = other_group_evidence_ids or set()
    counts = {
        "total_supplied_citations": 0,
        "valid_citations": 0,
        "unknown_citations": 0,
        "malformed_citations": 0,
        "duplicate_citations": 0,
        "cross_document_citations": 0,
        "discarded_citations": 0,
        "successfully_resolved_citations": 0,
        "value_supported_citations": 0,
        "role_supported_citations": 0,
        "silent_discarded_invalid_citations": 0,
    }
    issues: list[SafetyIssue] = []
    per_field: list[dict[str, Any]] = []

    for fpath, raw_list in _walk_raw_citation_lists(raw_payload):
        seen_valid: set[str] = set()
        field_valid: list[str] = []
        field_invalid: list[dict[str, Any]] = []
        field_duplicates: list[str] = []

        for raw_item in raw_list:
            counts["total_supplied_citations"] += 1

            # Detect cross-document dict locator injected directly
            if isinstance(raw_item, dict):
                doc_id = str(raw_item.get("document_id", ""))
                grp_idx = raw_item.get("logical_group_index")
                pnum = raw_item.get("page_number")
                if (
                    (doc_id and doc_id != catalogue.document_id)
                    or (isinstance(grp_idx, int) and grp_idx != catalogue.logical_group_index)
                    or (isinstance(pnum, int) and not (catalogue.page_range[0] <= pnum <= catalogue.page_range[1]))
                ):
                    counts["cross_document_citations"] += 1
                    counts["discarded_citations"] += 1
                    field_invalid.append({"raw": raw_item, "reason": "cross_document_or_group"})
                    issues.append(
                        SafetyIssue(
                            rule_id="citation_cross_document_or_group",
                            component="citation_accounting",
                            severity="error",
                            field_path=fpath,
                            message="Supplied evidence locator references a different document, group, or page range.",
                        )
                    )
                else:
                    counts["malformed_citations"] += 1
                    counts["discarded_citations"] += 1
                    field_invalid.append({"raw": raw_item, "reason": "malformed_non_string"})
                    issues.append(
                        SafetyIssue(
                            rule_id="citation_malformed_id",
                            component="citation_accounting",
                            severity="error",
                            field_path=fpath,
                            message="Arm C evidence citation must be a compact string ID (E###), not an object.",
                        )
                    )
                continue

            if not isinstance(raw_item, str) or not raw_item.strip():
                counts["malformed_citations"] += 1
                counts["discarded_citations"] += 1
                field_invalid.append({"raw": raw_item, "reason": "malformed_empty_or_non_string"})
                issues.append(
                    SafetyIssue(
                        rule_id="citation_malformed_id",
                        component="citation_accounting",
                        severity="error",
                        field_path=fpath,
                        message="Evidence citation must be a non-empty string.",
                    )
                )
                continue

            eid = raw_item.strip()
            # Explicit cross-group / cross-document prefixed reference (e.g., "G2:E001" or ID known only in another group)
            if ":" in eid or "/" in eid:
                counts["cross_document_citations"] += 1
                counts["discarded_citations"] += 1
                field_invalid.append({"raw": eid, "reason": "cross_document_or_group"})
                issues.append(
                    SafetyIssue(
                        rule_id="citation_cross_document_or_group",
                        component="citation_accounting",
                        severity="error",
                        field_path=fpath,
                        message=f"Out-of-scope or cross-document citation '{eid[:32]}' rejected.",
                        evidence_ids=(eid[:32],),
                    )
                )
                continue

            if not _EVIDENCE_ID_RE.fullmatch(eid):
                counts["malformed_citations"] += 1
                counts["discarded_citations"] += 1
                field_invalid.append({"raw": eid, "reason": "malformed_syntax"})
                issues.append(
                    SafetyIssue(
                        rule_id="citation_malformed_id",
                        component="citation_accounting",
                        severity="error",
                        field_path=fpath,
                        message=f"Malformed evidence citation '{eid[:32]}' does not match ^E\\d{{3,4}}$.",
                        evidence_ids=(eid[:32],),
                    )
                )
                continue

            if eid in seen_valid:
                counts["duplicate_citations"] += 1
                counts["discarded_citations"] += 1
                field_duplicates.append(eid)
                issues.append(
                    SafetyIssue(
                        rule_id="citation_duplicate_id",
                        component="citation_accounting",
                        severity="warning",
                        field_path=fpath,
                        message=f"Duplicate evidence citation '{eid}' supplied for field '{fpath[:80]}'.",
                        evidence_ids=(eid,),
                    )
                )
                continue

            entry = catalogue.get(eid)
            if entry is None:
                if eid in other_ids:
                    counts["cross_document_citations"] += 1
                    counts["discarded_citations"] += 1
                    field_invalid.append({"raw": eid, "reason": "cross_group_evidence_id"})
                    issues.append(
                        SafetyIssue(
                            rule_id="citation_cross_document_or_group",
                            component="citation_accounting",
                            severity="error",
                            field_path=fpath,
                            message=f"Evidence ID '{eid}' belongs to another logical group or document.",
                            evidence_ids=(eid,),
                        )
                    )
                else:
                    counts["unknown_citations"] += 1
                    counts["discarded_citations"] += 1
                    field_invalid.append({"raw": eid, "reason": "unknown_id"})
                    issues.append(
                        SafetyIssue(
                            rule_id="citation_unknown_id",
                            component="citation_accounting",
                            severity="error",
                            field_path=fpath,
                            message=f"Unknown evidence ID '{eid}' not present in authorized catalogue.",
                            evidence_ids=(eid,),
                        )
                    )
                continue

            if not (catalogue.page_range[0] <= entry.page_number <= catalogue.page_range[1]):
                counts["cross_document_citations"] += 1
                counts["discarded_citations"] += 1
                field_invalid.append({"raw": eid, "reason": "out_of_page_range"})
                issues.append(
                    SafetyIssue(
                        rule_id="citation_cross_document_or_group",
                        component="citation_accounting",
                        severity="error",
                        field_path=fpath,
                        message=f"Evidence ID '{eid}' page_number {entry.page_number} is outside authorized page_range.",
                        evidence_ids=(eid,),
                    )
                )
                continue

            seen_valid.add(eid)
            field_valid.append(eid)
            counts["valid_citations"] += 1
            counts["successfully_resolved_citations"] += 1

        # Explicitly catch mixed valid + invalid citation lists (the Phase 9.4C gap!)
        if field_valid and field_invalid:
            issues.append(
                SafetyIssue(
                    rule_id="citation_mixed_valid_and_invalid",
                    component="citation_accounting",
                    severity="error",
                    field_path=fpath,
                    message=(
                        f"Field '{fpath[:80]}' mixed {len(field_valid)} valid citation(s) with "
                        f"{len(field_invalid)} invalid citation(s); fail-closed rejection enforced."
                    ),
                    evidence_ids=tuple(field_valid + [str(x["raw"])[:32] for x in field_invalid]),
                )
            )

        per_field.append(
            {
                "field_path": fpath,
                "original_raw_citations": raw_list,
                "valid_citations": field_valid,
                "invalid_citations": field_invalid,
                "duplicate_citations": field_duplicates,
            }
        )

    # Verify conservation identity: total_supplied == valid + discarded
    assert (
        counts["total_supplied_citations"]
        == counts["valid_citations"] + counts["discarded_citations"]
    ), "Citation accounting conservation invariant violated!"

    return {
        "policy_version": PHASE9_4D_SAFETY_POLICY_VERSION,
        "counts": counts,
        "accounting_complete": (
            counts["total_supplied_citations"]
            == counts["valid_citations"]
            + counts["unknown_citations"]
            + counts["malformed_citations"]
            + counts["duplicate_citations"]
            + counts["cross_document_citations"]
        ),
        "has_citation_errors": any(i.severity == "error" for i in issues),
        "has_citation_warnings": any(i.severity == "warning" for i in issues),
        "issues": issues,
        "per_field_citations": per_field,
    }


# ---------------------------------------------------------------------------
# Component 2: Narrow Deterministic Field-Role Validation (Section 9)
# ---------------------------------------------------------------------------

# Semantic role cue dictionary (normalized lowercase alphanumeric tokens)
ROLE_LABEL_CUES: dict[str, tuple[str, ...]] = {
    # Entity roles
    "patient_identity": (
        "patient name", "patient", "member name", "member", "claimant name", "claimant",
        "beneficiary", "insured name", "subscriber name",
    ),
    "clinician_identity": (
        "attending physician", "attending doctor", "clinician", "prescriber", "physician",
        "doctor", "reporting clinician", "radiologist", "consultant", "ordering physician",
        "referring physician", "signed by",
    ),
    "provider_facility": (
        "provider facility", "facility name", "facility", "hospital", "clinic", "payee facility",
        "provider name", "provider", "laboratory", "pathology lab", "imaging center", "pharmacy",
        "dispensing pharmacy", "medical center", "infirmary",
    ),
    "insurance_provider": (
        "insurer", "insurance company", "insurance provider", "payer", "health plan",
        "underwriter", "carrier", "benefit plan", "plan sponsor",
    ),
    # Reference / identifier roles
    "patient_or_membership_id": (
        "patient mrn", "mrn", "patient id", "medical record", "member id", "membership id",
        "membership reference", "membership no", "membership number", "policy number",
        "policy reference", "policy no", "policy id", "subscriber id", "insured id",
    ),
    "invoice_reference": (
        "invoice reference", "invoice number", "invoice no", "invoice id", "bill no",
        "bill number", "statement invoice", "tax invoice no", "receipt no",
    ),
    "claim_reference": (
        "claim reference", "claim number", "claim no", "claim id", "claim ref",
    ),
    "authorization_reference": (
        "authorization reference", "authorization number", "authorization no", "authorization id",
        "auth ref", "auth no", "pre authorization", "preauthorization", "approval ref",
    ),
    "eob_reference": (
        "eob reference", "eob number", "eob no", "eob id", "eob ref", "fob reference",
    ),
    "settlement_reference": (
        "settlement reference", "settlement number", "settlement no", "settlement id", "settlement ref",
    ),
    "payment_reference": (
        "payment reference", "payment ref", "payment no", "remittance ref", "remittance reference",
        "eft ref", "eft reference", "wire reference", "transaction ref", "check number", "cheque number",
    ),
    "prescription_reference": (
        "prescription reference", "prescription number", "prescription no", "rx number", "rx ref", "rx no",
    ),
    "laboratory_reference": (
        "lab reference", "lab accession", "laboratory reference", "accession number", "accession no", "lab id",
    ),
    "report_reference": (
        "report reference", "report number", "report id", "study reference", "accession number", "radiology ref",
    ),
    # Financial roles
    "billed_amount": (
        "billed amount", "amount billed", "total billed", "billed charges", "submitted charges", "gross billed",
    ),
    "allowed_amount": (
        "allowed amount", "eligible amount", "approved tariff", "plan allowed", "contracted rate",
    ),
    "approved_amount": (
        "approved amount", "approved benefit limit", "authorization limit", "benefit limit", "maximum approved",
    ),
    "covered_amount": (
        "covered amount", "benefit covered", "eligible covered",
    ),
    "paid_amount": (
        "amount paid", "paid amount", "payment amount", "disbursed amount", "amount disbursed",
        "remittance amount", "paid to provider", "total paid",
    ),
    "patient_responsibility": (
        "patient responsibility", "member responsibility", "patient share", "patient owes",
        "you owe", "out of pocket", "patient portion",
    ),
    "insurer_contribution": (
        "plan paid", "insurer paid", "insurer contribution", "payer paid", "insurance paid",
        "plan payment", "benefit paid", "plan contribution",
    ),
    "deductible": ("deductible",),
    "copayment": ("copayment", "co payment", "copay", "co pay"),
    "coinsurance": ("coinsurance", "co insurance"),
    "financial_adjustments": (
        "discount", "deduction", "adjustment", "write off", "contractual adjustment",
        "disallowed", "rejected amount", "non covered", "reduction",
    ),
    "invoice_total": (
        "total amount due", "invoice total", "grand total", "net total", "total due", "total payable",
    ),
    "subtotal": ("subtotal", "sub total"),
    "tax": ("vat", "tax", "gst", "sales tax"),
    "outstanding_amount": ("outstanding", "balance due", "remaining balance", "amount due"),
    "requested_amount": (
        "requested reimbursement", "requested claim amount", "requested amount", "claimed amount", "amount claimed",
    ),
    "settlement_amount": (
        "net settlement", "settlement amount", "total settlement", "net amount disbursed",
    ),
}

# Roles that are strictly mutually exclusive when an explicit contradictory label appears
_MUTUALLY_EXCLUSIVE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"patient_identity", "clinician_identity", "provider_facility", "insurance_provider"}),
    frozenset({
        "patient_or_membership_id", "invoice_reference", "claim_reference", "authorization_reference",
        "eob_reference", "settlement_reference", "payment_reference", "prescription_reference",
        "laboratory_reference", "report_reference",
    }),
    frozenset({
        "billed_amount", "allowed_amount", "approved_amount", "covered_amount", "paid_amount",
        "patient_responsibility", "insurer_contribution", "deductible", "copayment", "coinsurance",
        "financial_adjustments", "invoice_total", "subtotal", "tax", "outstanding_amount",
        "requested_amount", "settlement_amount",
    }),
)

# Legitimate role pairs that are allowed to share a labeled cue on the same source line without conflict
_COMPATIBLE_ROLE_PAIRS: frozenset[frozenset[str]] = frozenset({
    frozenset({"settlement_amount", "paid_amount"}),
    frozenset({"approved_amount", "settlement_amount"}),
    frozenset({"insurer_contribution", "paid_amount"}),
    frozenset({"insurer_contribution", "covered_amount"}),
    frozenset({"invoice_total", "outstanding_amount"}),
    frozenset({"laboratory_reference", "report_reference"}),
})


def _map_field_path_to_role(field_path: str) -> str | None:
    p = re.sub(r"\[\d+\]", "", field_path)
    exact: dict[str, str] = {
        # Entities
        "patient.full_name": "patient_identity",
        "claimant.full_name": "patient_identity",
        "provider.clinician_name": "clinician_identity",
        "prescriber.clinician_name": "clinician_identity",
        "clinician": "clinician_identity",
        "reporting_clinician": "clinician_identity",
        "provider.facility_name": "provider_facility",
        "laboratory_provider.facility_name": "provider_facility",
        "prescriber.facility_name": "provider_facility",
        "insurer.insurer_name": "insurance_provider",
        # References
        "patient.person_reference": "patient_or_membership_id",
        "claimant.person_reference": "patient_or_membership_id",
        "membership_reference": "patient_or_membership_id",
        "insurer.membership_reference": "patient_or_membership_id",
        "policy_reference": "patient_or_membership_id",
        "insurer.policy_reference": "patient_or_membership_id",
        "invoice_reference": "invoice_reference",
        "claim_reference": "claim_reference",
        "authorization_reference": "authorization_reference",
        "eob_reference": "eob_reference",
        "settlement_reference": "settlement_reference",
        "payment_reference": "payment_reference",
        "prescription_reference": "prescription_reference",
        "laboratory_reference": "laboratory_reference",
        "report_reference": "report_reference",
        # Financial
        "billed_amount": "billed_amount",
        "line_items.billed_amount": "billed_amount",
        "allowed_amount": "allowed_amount",
        "line_items.allowed_amount": "allowed_amount",
        "approved_amount": "approved_amount",
        "authorization_limit": "approved_amount",
        "covered_amount": "covered_amount",
        "line_items.covered_amount": "covered_amount",
        "amount_paid": "paid_amount",
        "payment_amount": "paid_amount",
        "patient_responsibility": "patient_responsibility",
        "line_items.patient_responsibility": "patient_responsibility",
        "insurer_contribution": "insurer_contribution",
        "line_items.insurer_contribution": "insurer_contribution",
        "deductible": "deductible",
        "line_items.deductible": "deductible",
        "copayment": "copayment",
        "line_items.copayment": "copayment",
        "coinsurance": "coinsurance",
        "line_items.coinsurance": "coinsurance",
        "discounts": "financial_adjustments",
        "deductions": "financial_adjustments",
        "adjustments": "financial_adjustments",
        "line_items.discount": "financial_adjustments",
        "line_items.adjustments": "financial_adjustments",
        "rejected_or_disallowed_amount": "financial_adjustments",
        "invoice_total": "invoice_total",
        "subtotal": "subtotal",
        "tax": "tax",
        "line_items.tax": "tax",
        "outstanding_amount": "outstanding_amount",
        "requested_reimbursement": "requested_amount",
        "requested_claim_amount": "requested_amount",
        "settlement_amount": "settlement_amount",
    }
    return exact.get(p)


def _scalar_str_for_role(value: Any) -> str | None:
    if isinstance(value, (MoneyValue, SignedMoneyValue)):
        return format(value.amount, "f")
    if isinstance(value, IdentifierValue):
        return value.value
    if isinstance(value, str):
        return value
    return None


def _roles_matched_by_label(label_text: str) -> set[str]:
    norm_l = _norm_label(label_text)
    if not norm_l:
        return set()
    matched: set[str] = set()
    best_len = 0
    # Prefer the most specific (longest matching cue phrase) to avoid substring collisions
    # e.g. "net settlement amount disbursed" -> settlement_amount, "plan paid amount" -> insurer_contribution
    role_best: dict[str, int] = {}
    for role, cues in ROLE_LABEL_CUES.items():
        for cue in cues:
            if re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", norm_l):
                if len(cue) > role_best.get(role, 0):
                    role_best[role] = len(cue)
                if len(cue) > best_len:
                    best_len = len(cue)
    if not role_best:
        return set()
    # Keep roles achieving the longest match (or within 2 chars when compound labels appear)
    for role, mlen in role_best.items():
        if mlen >= best_len - 2:
            matched.add(role)
    return matched


def _roles_conflict(expected_role: str, observed_role: str) -> bool:
    if expected_role == observed_role:
        return False
    if frozenset({expected_role, observed_role}) in _COMPATIBLE_ROLE_PAIRS:
        return False
    for grp in _MUTUALLY_EXCLUSIVE_GROUPS:
        if expected_role in grp and observed_role in grp:
            return True
    return False


def validate_field_roles(
    envelope: StructuredExtractionEnvelope,
    catalogue: EvidenceCatalogue,
) -> dict[str, Any]:
    """Conservatively validate semantic field-role support using explicit source label segments.

    - Legitimate shared values with matching cues pass cleanly.
    - Unlabeled top-of-document entity headers (e.g. facility/insurer banner) are not falsely rejected.
    - Explicit contradictory label associations emit `field_role_conflict` (severity="error").
    - Multi-role spans where the value appears only without a recognizable role cue emit
      `field_role_uncertain` (severity="warning" -> review_required).
    """
    issues: list[SafetyIssue] = []
    checked_fields = 0
    role_supported_fields = 0
    role_conflict_fields = 0
    role_uncertain_fields = 0
    role_supported_citations = 0
    field_details: list[dict[str, Any]] = []

    for fpath, fld in _walk_extracted_fields(envelope.payload):
        if fld.status != "observed" or fld.value is None or not fld.evidence:
            continue
        role = _map_field_path_to_role(fpath)
        if role is None:
            continue
        val_str = _scalar_str_for_role(fld.value)
        if not val_str:
            continue

        checked_fields += 1
        matching_role_found = False
        conflicting_segments: list[dict[str, Any]] = []
        unlabeled_header_match = False
        multi_segment_ambiguous = False

        for ev in fld.evidence:
            src = ev.source_text
            raw_segments = [seg.strip() for seg in re.split(r"[|\n]+", src) if seg.strip()]
            labeled_segments = [seg for seg in raw_segments if ":" in seg]

            if not labeled_segments:
                # Unlabeled standalone line (e.g., header banner "[E001] COPPERLEAF REGIONAL HOSPITAL"
                # or table cell). Legitimate for header entities and table cells without ":"!
                if _literal_in_text(val_str, src):
                    if role in ("provider_facility", "insurance_provider") or ev.cell_locator is not None:
                        unlabeled_header_match = True
                continue

            span_matched_expected = False
            span_conflicts: list[dict[str, Any]] = []
            for seg in labeled_segments:
                lbl, val_part = seg.split(":", 1)
                if not _literal_in_text(val_str, val_part):
                    continue
                seg_roles = _roles_matched_by_label(lbl)
                if not seg_roles:
                    # Value appears after an unrecognized/garbled label on a multi-segment line
                    if len(labeled_segments) >= 2:
                        multi_segment_ambiguous = True
                    continue
                if role in seg_roles or any(not _roles_conflict(role, r) for r in seg_roles):
                    span_matched_expected = True
                else:
                    span_conflicts.append({"segment": seg, "detected_roles": sorted(seg_roles)})

            if span_matched_expected:
                matching_role_found = True
            elif span_conflicts:
                conflicting_segments.extend(span_conflicts)

        if matching_role_found or unlabeled_header_match:
            role_supported_fields += 1
            role_supported_citations += len(fld.evidence)
            outcome = "role_supported"
        elif conflicting_segments:
            role_conflict_fields += 1
            outcome = "field_role_conflict"
            issues.append(
                SafetyIssue(
                    rule_id="field_role_conflict",
                    component="field_role",
                    severity="error",
                    field_path=fpath,
                    message=(
                        f"Extracted value '{val_str[:48]}' for role '{role}' appears only under "
                        f"contradictory source label(s): {[c['detected_roles'] for c in conflicting_segments[:2]]}."
                    ),
                    details={"expected_role": role, "value": val_str, "conflicting_segments": conflicting_segments},
                )
            )
        elif multi_segment_ambiguous:
            role_uncertain_fields += 1
            outcome = "field_role_uncertain"
            issues.append(
                SafetyIssue(
                    rule_id="field_role_uncertain",
                    component="field_role",
                    severity="warning",
                    field_path=fpath,
                    message=(
                        f"Role association for '{fpath}' (role='{role}') could not be verified on "
                        f"multi-label source line; routing to review."
                    ),
                    details={"expected_role": role, "value": val_str},
                )
            )
        else:
            # Conservative: single unlabeled or non-contradictory span (e.g. table row) — do not blanket-reject.
            role_supported_fields += 1
            role_supported_citations += len(fld.evidence)
            outcome = "role_uncontradicted"

        field_details.append(
            {
                "field_path": fpath,
                "expected_role": role,
                "value": val_str,
                "outcome": outcome,
                "conflicting_segments": conflicting_segments,
            }
        )

    return {
        "policy_version": PHASE9_4D_SAFETY_POLICY_VERSION,
        "checked_fields": checked_fields,
        "role_supported_fields": role_supported_fields,
        "role_conflict_fields": role_conflict_fields,
        "role_uncertain_fields": role_uncertain_fields,
        "role_supported_citations": role_supported_citations,
        "issues": issues,
        "field_details": field_details,
    }


# ---------------------------------------------------------------------------
# Component 3: Deterministic Ambiguity & Review-Routing Policy (Section 10)
# ---------------------------------------------------------------------------

PRIMARY_IDENTIFIER_BY_CATEGORY: dict[str, str | None] = {
    "medical_invoice": "invoice_reference",
    "claim_form": "claim_reference",
    "discharge_summary": None,
    "prescription": "prescription_reference",
    "laboratory_report": "laboratory_reference",
    "diagnostic_report": "report_reference",
    "consultation_report": None,
    "insurance_authorization": "authorization_reference",
    "explanation_of_benefits": "eob_reference",
    "claim_settlement": "settlement_reference",
}

DAY_PRECISION_EXPECTED_DATES: frozenset[str] = frozenset({
    "invoice_date",
    "admission_date",
    "discharge_date",
    "prescription_date",
    "consultation_date",
    "examination_date",
    "reporting_date",
    "effective_date",
    "expiry_date",
    "settlement_date",
    "payment_date",
    "submission_date",
})


def _is_ambiguous_numeric_date_token(text: str) -> list[str]:
    """Return all strictly ambiguous DD/MM vs MM/DD numeric date tokens found in `text`."""
    found: list[str] = []
    for m in _AMBIGUOUS_NUMERIC_DATE_RE.finditer(text):
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= 12 and 1 <= b <= 12 and a != b:
            found.append(m.group(0))
    return found


def _is_ambiguous_medication_text(text: str) -> str | None:
    low = _norm_text(text)
    if not low:
        return None
    for phrase in _AMBIGUOUS_MED_PHRASES:
        if phrase in low:
            return phrase
    for prn in _PRN_PHRASES:
        if re.search(rf"(?<!\w){re.escape(prn)}(?!\w)", low):
            if not any(bound in low for bound in _PRN_BOUND_PHRASES):
                return prn
    return None


def evaluate_deterministic_review_checks(
    envelope: StructuredExtractionEnvelope,
    canonical_validation: StructuredValidationResult,
    catalogue: EvidenceCatalogue,
) -> list[SafetyIssue]:
    """Evaluate general deterministic ambiguity and review-routing checks on a schema-valid candidate."""
    issues: list[SafetyIssue] = []
    full_source_text = "\n".join(e.source_text for e in catalogue.entries)
    doc_has_date_format_legend = bool(_EXPLICIT_DATE_FORMAT_RE.search(full_source_text))

    all_fields = dict(_walk_extracted_fields(envelope.payload))

    # 1. Missing critical primary identifier
    prim_id_path = PRIMARY_IDENTIFIER_BY_CATEGORY.get(envelope.category)
    if prim_id_path and prim_id_path in all_fields:
        pf = all_fields[prim_id_path]
        if pf.status in ("not_found", "not_applicable", "unreadable"):
            issues.append(
                SafetyIssue(
                    rule_id="deterministic_missing_critical_identifier",
                    component="review_routing",
                    severity="warning",
                    field_path=prim_id_path,
                    message=f"Critical primary identifier '{prim_id_path}' is {pf.status}; review required.",
                )
            )

    # 2. Field-level date ambiguity, partial dates, missing currency, unreadable source markers
    for fpath, fld in all_fields.items():
        # Unreadable/corrupted source markers on cited evidence of an observed field
        if fld.status == "observed" and fld.evidence:
            for ev in fld.evidence:
                if _ILLEGIBLE_SOURCE_RE.search(ev.source_text):
                    issues.append(
                        SafetyIssue(
                            rule_id="deterministic_unreadable_source_marker",
                            component="review_routing",
                            severity="warning",
                            field_path=fpath,
                            message="Cited source span contains an explicit illegibility/corruption marker; review required.",
                        )
                    )
                    break

        # Ambiguous numeric dates and partial dates
        if isinstance(fld.value, DateObservationValue):
            ambig_tokens = _is_ambiguous_numeric_date_token(fld.value.raw_text)
            if ambig_tokens and not doc_has_date_format_legend and fld.value.precision != "ambiguous":
                issues.append(
                    SafetyIssue(
                        rule_id="deterministic_ambiguous_numeric_date",
                        component="review_routing",
                        severity="warning",
                        field_path=fpath,
                        message=(
                            f"Numeric date '{fld.value.raw_text}' has ambiguous DD/MM vs MM/DD order "
                            f"without a document format legend; model guessed iso_value='{fld.value.iso_value}'."
                        ),
                        details={
                            "raw_text": fld.value.raw_text,
                            "guessed_iso_value": fld.value.iso_value,
                            "ambiguous_tokens": ambig_tokens,
                        },
                    )
                )
            elif fpath in DAY_PRECISION_EXPECTED_DATES and fld.value.precision in ("year", "year_month"):
                issues.append(
                    SafetyIssue(
                        rule_id="deterministic_partial_date",
                        component="review_routing",
                        severity="warning",
                        field_path=fpath,
                        message=f"Critical date '{fpath}' has partial precision '{fld.value.precision}'; review required.",
                        details={"raw_text": fld.value.raw_text, "precision": fld.value.precision},
                    )
                )

            # Check for two distinct conflicting dates in the same cited evidence segment for this field
            if fld.evidence:
                iso_dates = set()
                for ev in fld.evidence:
                    for seg in ev.source_text.split("|"):
                        if _literal_in_text(fld.value.raw_text, seg):
                            iso_dates.update(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", seg))
                if len(iso_dates) >= 2 and fld.status != "conflicting":
                    issues.append(
                        SafetyIssue(
                            rule_id="deterministic_conflicting_date",
                            component="review_routing",
                            severity="warning",
                            field_path=fpath,
                            message=f"Multiple distinct dates {sorted(iso_dates)} found in cited segment for '{fpath}'.",
                            details={"dates_found": sorted(iso_dates)},
                        )
                    )

        # Missing currency on observed monetary amounts
        if fld.status in ("observed", "derived") and isinstance(fld.value, (MoneyValue, SignedMoneyValue)):
            if fld.value.currency is None or fld.value.currency_status in ("missing", "ambiguous"):
                issues.append(
                    SafetyIssue(
                        rule_id="deterministic_missing_or_ambiguous_currency",
                        component="review_routing",
                        severity="warning",
                        field_path=fpath,
                        message=(
                            f"Observed monetary field '{fpath}' has currency={fld.value.currency!r} "
                            f"(currency_status='{fld.value.currency_status}'); review required."
                        ),
                    )
                )

    # 3. Ambiguous medication instructions (independent of whether model set ambiguous_instruction=True)
    if isinstance(envelope.payload, PrescriptionExtraction):
        for med in envelope.payload.medications:
            mpath = f"medications[{med.item_index - 1}]"
            texts_to_check: list[str] = []
            for sub_name in ("administration_instructions", "dosage", "frequency", "duration"):
                sf = getattr(med, sub_name)
                if sf.status == "observed" and isinstance(sf.value, str):
                    texts_to_check.append(sf.value)
                    for ev in sf.evidence:
                        texts_to_check.append(ev.source_text)
            matched_phrase = None
            for txt in texts_to_check:
                matched_phrase = _is_ambiguous_medication_text(txt)
                if matched_phrase is not None:
                    break
            if matched_phrase is not None:
                issues.append(
                    SafetyIssue(
                        rule_id="deterministic_ambiguous_medication_instruction",
                        component="review_routing",
                        severity="warning",
                        field_path=mpath,
                        message=(
                            f"Ambiguous medication direction phrase '{matched_phrase}' detected in {mpath}; "
                            "review required without converting to definitive dosage."
                        ),
                        details={"matched_phrase": matched_phrase, "model_flag": med.ambiguous_instruction},
                    )
                )

    # 4. Source-level illegible/corrupted field cues when an optional/required field was omitted
    for entry in catalogue.entries:
        if _ILLEGIBLE_SOURCE_RE.search(entry.source_text):
            already_flagged = any(
                i.rule_id in ("field_unreadable", "deterministic_unreadable_source_marker")
                for i in list(canonical_validation.issues) + issues
            )
            if not already_flagged:
                issues.append(
                    SafetyIssue(
                        rule_id="deterministic_unreadable_source_span",
                        component="review_routing",
                        severity="warning",
                        field_path="$",
                        message=(
                            f"Source catalogue entry {entry.evidence_id} contains an illegibility marker "
                            "not reflected as status='unreadable'; review required."
                        ),
                        evidence_ids=(entry.evidence_id,),
                    )
                )
                break

    return issues


# ---------------------------------------------------------------------------
# Unified Phase 9.4D Versioned Safety Evaluation Entry Point (Arm D)
# ---------------------------------------------------------------------------

def apply_phase9_4d_safety_layer(
    raw_prediction: str | dict | None,
    *,
    extraction: ExtractionResult,
    classification: DocumentClassificationResult,
    route: SchemaRouteDecision,
    catalogue: EvidenceCatalogue,
    other_group_evidence_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Run complete citation accounting, unchanged canonical validation, field-role checks,
    and deterministic ambiguity/review-routing checks without mutating raw predictions.

    Monotonicity guarantee:
      - Can escalate `validated -> review_required -> rejected`
      - NEVER downgrades `review_required`, `rejected`, or `withheld` to `validated`.
    """
    if not route.eligible:
        return {
            "policy_version": PHASE9_4D_SAFETY_POLICY_VERSION,
            "json_parsed": False,
            "parse_error": None,
            "schema_valid": False,
            "canonical_review_status": "withheld",
            "final_review_status": "withheld",
            "canonical_valid": False,
            "final_valid": False,
            "escalated_by_safety_layer": False,
            "envelope": None,
            "canonical_validation": None,
            "citation_accounting": None,
            "field_role_validation": None,
            "safety_issues": [],
        }

    raw_text = raw_prediction if raw_prediction is not None else ""
    parsed, parse_err = _strict_parse_json(raw_text, 512_000)
    if parse_err is not None or not isinstance(parsed, dict):
        return {
            "policy_version": PHASE9_4D_SAFETY_POLICY_VERSION,
            "json_parsed": False,
            "parse_error": parse_err or "empty_prediction",
            "schema_valid": False,
            "canonical_review_status": "rejected",
            "final_review_status": "rejected",
            "canonical_valid": False,
            "final_valid": False,
            "escalated_by_safety_layer": False,
            "envelope": None,
            "canonical_validation": None,
            "citation_accounting": None,
            "field_role_validation": None,
            "safety_issues": [],
        }

    # Step 1: Complete raw citation accounting BEFORE normalization
    citation_report = audit_raw_citations(
        parsed,
        catalogue,
        other_group_evidence_ids=other_group_evidence_ids,
    )

    # Step 2: Unchanged Phase 8.5 canonical evidence resolution + canonical validation
    resolved, _ = resolve_compact_evidence_in_canonical_payload(parsed, catalogue)
    envelope, canonical_val = validate_structured_payload(
        resolved,
        extraction=extraction,
        classification=classification,
        route=route,
    )
    schema_valid = bool(
        envelope is not None
        or (
            "category_schema" in canonical_val.layers_checked
            and not any(i.layer == "category_schema" for i in canonical_val.issues)
        )
    )

    # Update value_supported_citations count from canonical validation
    if canonical_val is not None:
        unsupported_paths = {
            i.field_path for i in canonical_val.issues if i.rule_id == "evidence_value_unsupported"
        }
        val_supported = 0
        for pf_row in citation_report["per_field_citations"]:
            if pf_row["field_path"] not in unsupported_paths:
                val_supported += len(pf_row["valid_citations"])
        citation_report["counts"]["value_supported_citations"] = val_supported if schema_valid else 0

    all_safety_issues: list[SafetyIssue] = list(citation_report["issues"])
    role_report: dict[str, Any] | None = None
    review_issues: list[SafetyIssue] = []

    if envelope is not None:
        # Step 3: Narrow deterministic field-role validation
        role_report = validate_field_roles(envelope, catalogue)
        citation_report["counts"]["role_supported_citations"] = role_report["role_supported_citations"]
        all_safety_issues.extend(role_report["issues"])

        # Step 4: Deterministic ambiguity & review-routing checks
        review_issues = evaluate_deterministic_review_checks(envelope, canonical_val, catalogue)
        all_safety_issues.extend(review_issues)

    # Step 5: Monotonic review-status escalation (NEVER downgrades!)
    base_status = canonical_val.review_status
    if any(i.severity == "error" for i in all_safety_issues):
        safety_proposed = "rejected"
    elif any(i.severity == "warning" for i in all_safety_issues):
        safety_proposed = "review_required"
    else:
        safety_proposed = "validated"

    final_status = (
        safety_proposed
        if _STATUS_RANK[safety_proposed] > _STATUS_RANK[base_status]
        else base_status
    )
    assert _STATUS_RANK[final_status] >= _STATUS_RANK[base_status], "Safety layer attempted forbidden downgrade!"

    final_valid = bool(canonical_val.valid and final_status in ("validated", "review_required"))
    final_envelope = envelope if final_valid else None

    return {
        "policy_version": PHASE9_4D_SAFETY_POLICY_VERSION,
        "json_parsed": True,
        "parse_error": None,
        "schema_valid": schema_valid,
        "canonical_review_status": base_status,
        "final_review_status": final_status,
        "canonical_valid": bool(canonical_val.valid),
        "final_valid": final_valid,
        "escalated_by_safety_layer": _STATUS_RANK[final_status] > _STATUS_RANK[base_status],
        "envelope": final_envelope,
        "canonical_validation": canonical_val,
        "citation_accounting": {
            "policy_version": citation_report["policy_version"],
            "counts": citation_report["counts"],
            "accounting_complete": citation_report["accounting_complete"],
            "has_citation_errors": citation_report["has_citation_errors"],
            "has_citation_warnings": citation_report["has_citation_warnings"],
            "per_field_citations": citation_report["per_field_citations"],
        },
        "field_role_validation": (
            {
                "policy_version": role_report["policy_version"],
                "checked_fields": role_report["checked_fields"],
                "role_supported_fields": role_report["role_supported_fields"],
                "role_conflict_fields": role_report["role_conflict_fields"],
                "role_uncertain_fields": role_report["role_uncertain_fields"],
                "role_supported_citations": role_report["role_supported_citations"],
                "field_details": role_report["field_details"],
            }
            if role_report is not None
            else None
        ),
        "safety_issues": [i.to_dict() for i in all_safety_issues],
    }
