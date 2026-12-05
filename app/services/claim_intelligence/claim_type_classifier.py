"""Evidence-Grounded Claim Type Classification & Required Assignment Field Projection (Sections 10 & 11).

EXPLICIT ARCHITECTURAL DISTINCTION:
  - `document_category` (e.g., medical_invoice, claim_form, discharge_summary, prescription, explanation_of_benefits)
    identifies the FORM of the document.
  - `claim_type` (`inpatient`, `outpatient`, `maternity`, `dental`, `other`, or `unresolved`) identifies the
    CLINICAL/COVERAGE TYPE of the claim.
  - The frozen V2 Step 250 model predicts `documented_claim_type` ONLY on `claim_form` payloads; for all other
    document categories, `claim_type` is NOT predicted directly by the fine-tuned LLM.
  - This module therefore implements a conservative, evidence-grounded `claim_type` classifier that:
      1. First checks an observed `documented_claim_type` extracted by the fine-tuned LLM (when present & valid).
      2. Otherwise inspects explicit source-text evidence spans in the document's EvidenceCatalogue.
      3. NEVER invents `claim_type` from `document_category` alone!
      4. When evidence is missing or conflicting across categories (e.g., both dental and maternity signals without
         an explicit claim type header), preserves `status = 'unresolved'` (`value = None`) and requires human review!
      5. Projects the 6 required assignment fields (`document_type`, `claim_type`, `diagnosis`, `procedure`,
         `claim_amount`, `admission_date`) strictly WITHOUT conflating `claim_amount` with `invoice_total`,
         `approved_amount`, or `paid_amount`!
"""
from __future__ import annotations

import re
from typing import Any

CLAIM_TYPE_CLASSIFIER_VERSION = "claims-evidence-claim-type-v1.0.0"

CANONICAL_CLAIM_TYPES: tuple[str, ...] = ("inpatient", "outpatient", "maternity", "dental", "other")

# Explicit printed header/label patterns (highest precedence)
_EXPLICIT_CLAIM_TYPE_LABEL_RE = re.compile(
    r"\b(?:claim\s+type|documented\s+claim\s+type|benefit\s+category|encounter\s+type|visit\s+type|service\s+setting)\s*[:=-]\s*([^\|\n]{2,60})",
    re.I,
)

# Evidence-grounded clinical/coverage cue patterns (checked ONLY against verbatim source spans)
_CLAIM_TYPE_CUE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "maternity": (
        re.compile(r"\b(?:maternity|obstetric(?:s)?|antenatal|prenatal|postnatal|cesarean|caesarean|c-section|normal\s+vaginal\s+delivery|labor\s+and\s+delivery|labour\s+and\s+delivery|gestational|pregnancy)\b", re.I),
    ),
    "dental": (
        re.compile(r"\b(?:dental|dentistry|root\s+canal|endodontic|periodontal|orthodontic|tooth\s+extraction|molar|gingivitis|crown\s+placement|scaling\s+and\s+polishing|oral\s+surgery)\b", re.I),
    ),
    "inpatient": (
        re.compile(r"\b(?:inpatient|hospital\s+admission|admission\s+date|admitted\s+to\s+ward|in-patient|ward\s+stay|hospital\s+course|discharge\s+date|bed\s+charges|icu\s+stay|overnight\s+admission)\b", re.I),
    ),
    "outpatient": (
        re.compile(r"\b(?:outpatient|out-patient|ambulatory|clinic\s+visit|day\s+clinic|outpatient\s+clinic|consultation\s+visit|follow-up\s+visit|opd\b|triage\s+bay|short-stay\s+triage)\b", re.I),
    ),
    "other": (
        re.compile(r"\b(?:other\s+claim|durable\s+medical\s+equipment|medical\s+equipment|optical|vision\s+benefit|rehabilitation\s+equipment|ambulance\s+transport|home\s+health\s+supply|pharmacy\s+only|preventive\s+wellness)\b", re.I),
    ),
}


def _map_label_text_to_claim_type(raw_label: str) -> str | None:
    low = " ".join(raw_label.casefold().split())
    if any(k in low for k in ("maternity", "obstetric", "delivery", "prenatal")):
        return "maternity"
    if any(k in low for k in ("dental", "dentistry", "orthodontic", "endodontic")):
        return "dental"
    if any(k in low for k in ("inpatient", "in-patient", "hospitalization", "hospitalisation")):
        return "inpatient"
    if any(k in low for k in ("outpatient", "out-patient", "ambulatory", "opd", "day care")):
        return "outpatient"
    if any(k in low for k in ("other", "optical", "vision", "equipment", "pharmacy", "wellness", "miscellaneous")):
        return "other"
    return None


def classify_claim_type(
    *,
    payload_dict: dict[str, Any] | None,
    evidence_catalogue: list[dict[str, Any]],
) -> dict[str, Any]:
    """Conservatively classify `claim_type` into {inpatient, outpatient, maternity, dental, other} or unresolved."""
    # 1. Check fine-tuned LLM's observed `documented_claim_type` (ClaimFormExtraction) first.
    if isinstance(payload_dict, dict):
        dct = payload_dict.get("documented_claim_type")
        if isinstance(dct, dict) and dct.get("status") == "observed" and isinstance(dct.get("value"), str):
            mapped = _map_label_text_to_claim_type(dct["value"])
            if mapped is not None:
                return {
                    "claim_type": mapped,
                    "status": "observed",
                    "classification_method": "fine_tuned_llm_documented_claim_type",
                    "classifier_version": CLAIM_TYPE_CLASSIFIER_VERSION,
                    "supporting_evidence": [
                        {
                            "source": "validated_payload.documented_claim_type",
                            "raw_value": dct["value"],
                        }
                    ],
                    "conflicting_candidates": [],
                    "requires_human_review": False,
                }

    # 2. Check explicit printed "Claim Type: ..." labels in source evidence spans.
    explicit_hits: dict[str, list[dict[str, Any]]] = {}
    for entry in evidence_catalogue:
        src = str(entry.get("source_text") or "")
        for m in _EXPLICIT_CLAIM_TYPE_LABEL_RE.finditer(src):
            mapped = _map_label_text_to_claim_type(m.group(1))
            if mapped is not None:
                explicit_hits.setdefault(mapped, []).append(
                    {
                        "evidence_id": entry.get("evidence_id"),
                        "matched_text": m.group(0),
                        "source_text": src,
                    }
                )

    if len(explicit_hits) == 1:
        chosen = next(iter(explicit_hits))
        return {
            "claim_type": chosen,
            "status": "observed",
            "classification_method": "deterministic_explicit_source_label",
            "classifier_version": CLAIM_TYPE_CLASSIFIER_VERSION,
            "supporting_evidence": explicit_hits[chosen],
            "conflicting_candidates": [],
            "requires_human_review": False,
        }
    if len(explicit_hits) > 1:
        return {
            "claim_type": None,
            "status": "conflicting",
            "classification_method": "deterministic_explicit_source_label_conflict",
            "classifier_version": CLAIM_TYPE_CLASSIFIER_VERSION,
            "supporting_evidence": [ev for evs in explicit_hits.values() for ev in evs],
            "conflicting_candidates": sorted(explicit_hits.keys()),
            "requires_human_review": True,
        }

    # 3. Check evidence-grounded clinical/coverage cues across verbatim source spans (never document_type alone!).
    cue_hits: dict[str, list[dict[str, Any]]] = {}
    for entry in evidence_catalogue:
        src = str(entry.get("source_text") or "")
        for ctype, patterns in _CLAIM_TYPE_CUE_PATTERNS.items():
            for pat in patterns:
                m = pat.search(src)
                if m:
                    cue_hits.setdefault(ctype, []).append(
                        {
                            "evidence_id": entry.get("evidence_id"),
                            "matched_text": m.group(0),
                            "source_text": src,
                        }
                    )
                    break

    # Domain rule: maternity / dental take precedence over generic inpatient/outpatient encounter cues ONLY when
    # explicit maternity or dental clinical evidence is present without conflicting between maternity and dental;
    # otherwise multiple conflicting categories remain unresolved -> review_required!
    if "maternity" in cue_hits and "dental" in cue_hits:
        return {
            "claim_type": None,
            "status": "conflicting",
            "classification_method": "deterministic_source_cue_conflict",
            "classifier_version": CLAIM_TYPE_CLASSIFIER_VERSION,
            "supporting_evidence": cue_hits["maternity"] + cue_hits["dental"],
            "conflicting_candidates": ["dental", "maternity"],
            "requires_human_review": True,
        }
    if "maternity" in cue_hits:
        return {
            "claim_type": "maternity",
            "status": "derived_from_source_evidence",
            "classification_method": "deterministic_source_evidence_cues",
            "classifier_version": CLAIM_TYPE_CLASSIFIER_VERSION,
            "supporting_evidence": cue_hits["maternity"],
            "conflicting_candidates": [],
            "requires_human_review": False,
        }
    if "dental" in cue_hits:
        return {
            "claim_type": "dental",
            "status": "derived_from_source_evidence",
            "classification_method": "deterministic_source_evidence_cues",
            "classifier_version": CLAIM_TYPE_CLASSIFIER_VERSION,
            "supporting_evidence": cue_hits["dental"],
            "conflicting_candidates": [],
            "requires_human_review": False,
        }

    if len(cue_hits) == 1:
        chosen = next(iter(cue_hits))
        return {
            "claim_type": chosen,
            "status": "derived_from_source_evidence",
            "classification_method": "deterministic_source_evidence_cues",
            "classifier_version": CLAIM_TYPE_CLASSIFIER_VERSION,
            "supporting_evidence": cue_hits[chosen],
            "conflicting_candidates": [],
            "requires_human_review": False,
        }
    if len(cue_hits) > 1:
        return {
            "claim_type": None,
            "status": "conflicting",
            "classification_method": "deterministic_source_cue_conflict",
            "classifier_version": CLAIM_TYPE_CLASSIFIER_VERSION,
            "supporting_evidence": [ev for evs in cue_hits.values() for ev in evs],
            "conflicting_candidates": sorted(cue_hits.keys()),
            "requires_human_review": True,
        }

    # 4. Missing evidence -> preserve unresolved & require human review (NEVER invent from document_category!).
    return {
        "claim_type": None,
        "status": "unresolved",
        "classification_method": "abstained_insufficient_source_evidence",
        "classifier_version": CLAIM_TYPE_CLASSIFIER_VERSION,
        "supporting_evidence": [],
        "conflicting_candidates": [],
        "requires_human_review": True,
    }


def extract_required_assignment_fields(
    *,
    category: str,
    payload_dict: dict[str, Any] | None,
    evidence_catalogue: list[dict[str, Any]],
) -> dict[str, Any]:
    """Project the 6 mandatory assignment fields cleanly without conflating financial roles.

    Fields:
      - document_type
      - claim_type (evidence-grounded; unresolved if missing/conflicting)
      - diagnosis
      - procedure
      - claim_amount (STRICTLY claimed/requested/billed claim amount — NEVER conflated with invoice_total,
        approved_amount, or paid_amount; those remain in separate explicit fields!)
      - admission_date
    """
    ct_info = classify_claim_type(payload_dict=payload_dict, evidence_catalogue=evidence_catalogue)
    p = payload_dict if isinstance(payload_dict, dict) else {}

    # Diagnosis
    diagnoses: list[str] = []
    if isinstance(p.get("diagnoses"), list):
        for item in p["diagnoses"]:
            stmt = item.get("statement") if isinstance(item, dict) else None
            if isinstance(stmt, dict) and stmt.get("status") == "observed" and stmt.get("value"):
                diagnoses.append(str(stmt["value"]))
    for k in ("admission_reason", "reason_for_claim", "impression", "assessment", "presenting_complaint"):
        fld = p.get(k)
        if not diagnoses and isinstance(fld, dict) and fld.get("status") == "observed" and fld.get("value"):
            diagnoses.append(str(fld["value"]))

    # Procedure / Services
    procedures: list[str] = []
    if isinstance(p.get("procedures"), list):
        for item in p["procedures"]:
            stmt = item.get("statement") if isinstance(item, dict) else None
            if isinstance(stmt, dict) and stmt.get("status") == "observed" and stmt.get("value"):
                procedures.append(str(stmt["value"]))
    if not procedures and isinstance(p.get("line_items"), list):
        for li in p["line_items"]:
            desc = li.get("description") if isinstance(li, dict) else None
            if isinstance(desc, dict) and desc.get("status") == "observed" and desc.get("value"):
                procedures.append(str(desc["value"]))
    if not procedures and isinstance(p.get("authorized_services"), list):
        for s in p["authorized_services"]:
            if isinstance(s, dict) and s.get("status") == "observed" and s.get("value"):
                procedures.append(str(s["value"]))
    if not procedures and isinstance(p.get("medications"), list):
        for m in p["medications"]:
            mn = m.get("medication_name_as_written") if isinstance(m, dict) else None
            if isinstance(mn, dict) and mn.get("status") == "observed" and mn.get("value"):
                procedures.append(f"Medication: {mn['value']}")

    # Claim Amount (STRICT role distinction — ONLY authoritative claimed/requested reimbursement fields;
    # NEVER conflate with billed_amount, invoice_total, approved_amount, or paid_amount!)
    claim_amount_field = None
    claim_amount_role = None
    for role_key in ("requested_reimbursement", "requested_claim_amount"):
        fld = p.get(role_key)
        if isinstance(fld, dict) and fld.get("status") in ("observed", "derived", "unreadable", "ambiguous", "conflicting"):
            claim_amount_field = fld
            claim_amount_role = role_key
            break

    claim_amount_value = None
    claim_amount_currency = None
    claim_amount_status = "not_found"
    if claim_amount_field is not None:
        claim_amount_status = str(claim_amount_field.get("status", "not_found"))
        val = claim_amount_field.get("value")
        if claim_amount_status in ("observed", "derived") and isinstance(val, dict) and "amount" in val:
            claim_amount_value = str(val["amount"])
            claim_amount_currency = val.get("currency")

    # Separate distinct financial roles preserved explicitly
    def _money_role(key: str) -> dict[str, Any] | None:
        fld = p.get(key)
        if not isinstance(fld, dict):
            return None
        st = fld.get("status")
        val = fld.get("value")
        if st in ("observed", "derived") and isinstance(val, dict) and "amount" in val:
            return {"status": st, "amount": str(val["amount"]), "currency": val.get("currency")}
        if st in ("unreadable", "ambiguous", "conflicting"):
            return {"status": st, "amount": None, "currency": None}
        return None

    # Admission date (strictly admission_date; never substitutes invoice_date or settlement_date!)
    adm_fld = p.get("admission_date")
    admission_date_val = None
    admission_date_status = "not_found"
    if isinstance(adm_fld, dict):
        admission_date_status = str(adm_fld.get("status", "not_found"))
        val = adm_fld.get("value")
        if admission_date_status in ("observed", "derived") and isinstance(val, dict):
            admission_date_val = val.get("iso_value") or val.get("raw_text")

    return {
        "document_type": category,
        "claim_type": ct_info["claim_type"],
        "claim_type_details": ct_info,
        "diagnosis": "; ".join(diagnoses) if diagnoses else None,
        "diagnosis_status": "observed" if diagnoses else "not_found",
        "procedure": "; ".join(procedures) if procedures else None,
        "procedure_status": "observed" if procedures else "not_found",
        "claim_amount": claim_amount_value,
        "claim_amount_currency": claim_amount_currency,
        "claim_amount_status": claim_amount_status,
        "claim_amount_source_role": claim_amount_role,
        "admission_date": admission_date_val,
        "admission_date_status": admission_date_status,
        "separate_financial_roles": {
            "invoice_total": _money_role("invoice_total"),
            "billed_amount": _money_role("billed_amount"),
            "claimed_amount": _money_role("requested_claim_amount") or _money_role("requested_reimbursement"),
            "allowed_amount": _money_role("allowed_amount"),
            "approved_amount": _money_role("approved_amount"),
            "paid_amount": _money_role("amount_paid") or _money_role("payment_amount") or _money_role("insurer_contribution"),
            "patient_responsibility": _money_role("patient_responsibility"),
        },
    }
