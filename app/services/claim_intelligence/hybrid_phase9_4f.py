"""Experimental source-only reconciliation for frozen development replay."""
from collections import defaultdict
from copy import deepcopy
from datetime import date
from decimal import Decimal
import json
import re
from typing import get_args

from pydantic import ValidationError

from app.schemas.structured_claims import (
    DateObservationValue, IdentifierValue, MoneyValue, SignedMoneyValue,
)
from app.services.claim_intelligence.compact_evidence import resolve_compact_evidence_in_canonical_payload
from app.services.claim_intelligence.phase9_4d.safety_layer import audit_raw_citations, apply_phase9_4d_safety_layer
from app.services.claim_intelligence.structured_schema_registry import SCHEMA_REGISTRY
from app.services.claim_intelligence.structured_validation import _strict_parse_json, validate_structured_payload

VERSION = "claims-hybrid-explicit-labels-v1"

# Multiple destinations are schema alternatives. If more than one exists, abstain.
LABEL_PATHS = {
    "patient id": ("patient.person_reference", "claimant.person_reference"),
    "patient mrn": ("patient.person_reference", "claimant.person_reference"),
    "member id": ("membership_reference", "insurer.membership_reference", "patient.person_reference", "claimant.person_reference"),
    "policy number": ("policy_reference", "insurer.policy_reference"),
    "policy reference": ("policy_reference", "insurer.policy_reference"),
    "invoice reference": ("invoice_reference",), "invoice number": ("invoice_reference",),
    "claim reference": ("claim_reference",), "authorization reference": ("authorization_reference",),
    "eob reference": ("eob_reference",), "settlement reference": ("settlement_reference",),
    "payment reference": ("payment_reference",),
    "billing currency": ("currency",), "currency": ("currency",),
    "billed amount": ("billed_amount",), "allowed amount": ("allowed_amount",),
    "approved amount": ("approved_amount",), "approved benefit limit": ("authorization_limit",),
    "plan paid amount": ("insurer_contribution",), "insurer contribution": ("insurer_contribution",),
    "payment amount": ("payment_amount",), "amount paid": ("amount_paid",),
    "patient responsibility": ("patient_responsibility",), "deductible": ("deductible",),
    "copayment": ("copayment",), "coinsurance": ("coinsurance",),
    "net settlement amount": ("settlement_amount",),
    "net settlement amount disbursed": ("settlement_amount",),
    "invoice total": ("invoice_total",), "total amount due": ("invoice_total",),
    "requested reimbursement": ("requested_reimbursement",),
    "invoice date": ("invoice_date",), "admission date": ("admission_date",),
    "discharge date": ("discharge_date",), "settlement date": ("settlement_date",),
    "payment date": ("payment_date",), "effective date": ("effective_date",),
    "expiry date": ("expiry_date",), "authorization expiry date": ("expiry_date",),
}


def observation_type(category, path):
    model = SCHEMA_REGISTRY[category].model_cls
    for key in path.split("."):
        if key not in model.model_fields:
            return None
        model = model.model_fields[key].annotation
    return model if hasattr(model, "model_fields") and "value" in model.model_fields else None


def normalize_value(field_type, literal):
    """Use typed money/ID/date values and preserve lexical text separately."""
    values = get_args(field_type.model_fields["value"].annotation)
    if IdentifierValue in values and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9./-]{0,79}", literal):
        return IdentifierValue(value=literal).model_dump(mode="json", exclude_none=True), "identifier_verbatim"
    if DateObservationValue in values and re.fullmatch(r"\d{4}-\d{2}-\d{2}", literal):
        try:
            iso = date.fromisoformat(literal).isoformat()
        except ValueError:
            return None
        return {"iso_value": iso, "raw_text": literal, "precision": "day"}, "iso_date_verbatim"
    money_kind = next((t for t in values if t in (MoneyValue, SignedMoneyValue)), None)
    if money_kind is not None:
        match = re.fullmatch(r"(?:(?P<currency>[A-Z]{3})\s+)?(?P<amount>-?\d+(?:\.\d{1,4})?)", literal)
        if match is None:
            return None
        currency, amount = match.group("currency", "amount")
        if money_kind is MoneyValue and Decimal(amount) < 0:
            return None
        value = {"amount": amount, "currency": currency, "currency_status": "observed" if currency else "missing"}
        return value, "explicit_decimal_and_currency" if currency else "explicit_decimal_currency_missing"
    if re.fullmatch(r"[A-Z]{3}", literal):
        return literal, "explicit_currency"
    return None


def extract_candidates(route, catalogue):
    candidates = defaultdict(list)
    for span in catalogue.entries:
        if (span.document_id != str(route.document_id) or span.source_sha256 != route.source_sha256
                or span.logical_group_index != route.logical_group_index
                or not route.page_range[0] <= span.page_number <= route.page_range[1]):
            continue
        for section in span.source_text.split("|"):
            label, sep, value = section.partition(":")
            if not sep:
                continue
            key = " ".join(label.casefold().split())
            options = [(path, observation_type(route.category, path)) for path in LABEL_PATHS.get(key, ())]
            options = [(path, kind) for path, kind in options if kind is not None]
            if len(options) != 1:
                continue
            path, field_type = options[0]
            try:
                result = normalize_value(field_type, value.strip())
                if result is None:
                    continue
                typed, normalization = result
                field = field_type.model_validate({
                    "status": "observed", "value": typed, "evidence": [span.to_canonical_evidence_dict()],
                })
            except ValidationError:
                continue
            candidates[path].append({
                "origin": "explicit_source_label", "path": path, "label": label.strip(),
                "source_literal": value.strip(), "source_span": span.source_text,
                "normalization": normalization, "evidence_ids": [span.evidence_id],
                "canonical_locator": span.to_canonical_evidence_dict(),
                "observation": {"status": "observed", "value": field.model_dump(mode="json")["value"],
                                "evidence": [span.evidence_id]},
            })
    return dict(candidates)


def _lookup(payload, path):
    parent = payload
    for key in path.split(".")[:-1]:
        parent = parent.get(key, {})
        if not isinstance(parent, dict):
            return None
    return parent.get(path.split(".")[-1])


def _put(payload, path, value):
    parent = payload
    keys = path.split(".")
    for key in keys[:-1]:
        parent = parent.setdefault(key, {})
    parent[keys[-1]] = value


def value_identity(value):
    if isinstance(value, dict) and "amount" in value:
        # The explicit amount label does not independently license a sign role.
        # Retain the existing signed semantics when amount and currency agree.
        return Decimal(value["amount"]), value["currency"]
    return json.dumps(value, sort_keys=True)


def reconcile(raw, *, extraction, classification, route, catalogue):
    """Accept additive assembly only from a schema-valid draft with fully accounted citations."""
    parsed, parse_error = _strict_parse_json(raw, 512_000)
    candidates = extract_candidates(route, catalogue) if route.eligible else {}
    result = {"version": VERSION, "candidates": candidates, "decisions": [], "raw_parse_error": parse_error,
              "payload": None, "envelope": None, "validation": None, "enhanced_status": None, "safety": None}
    if not route.eligible or not isinstance(parsed, dict):
        return result
    original_safety = apply_phase9_4d_safety_layer(
        raw, extraction=extraction, classification=classification, route=route, catalogue=catalogue
    )
    if not original_safety["schema_valid"] or not original_safety["final_valid"]:
        result["decisions"].append({"decision": "retain_rejection_candidates_for_review",
                                    "reason": "existing_schema_canonical_or_citation_rejection"})
        return result
    if audit_raw_citations(parsed, catalogue)["counts"]["discarded_citations"]:
        result["decisions"].append({"decision": "retain_original_citation_anomaly"})
        return result
    draft = deepcopy(parsed)
    pending_review = False
    for path, options in sorted(candidates.items()):
        original = _lookup(parsed, path)
        distinct = {value_identity(option["observation"]["value"]) for option in options}
        decision = {"path": path, "raw_candidate": original, "deterministic_candidates": len(options)}
        if len(distinct) != 1:
            decision["decision"] = "conflicting_source_candidates"
            pending_review = True
        elif original is None:
            proposed = deepcopy(options[0]["observation"])
            proposed["evidence"] = list(dict.fromkeys(eid for item in options for eid in item["evidence_ids"]))
            if len(proposed["evidence"]) > 10:
                decision["decision"] = "source_citations_exceed_canonical_capacity"
                result["decisions"].append(decision)
                pending_review = True
                continue
            _put(draft, path, proposed)
            decision["decision"] = "add_explicitly_present_observation"
        else:
            compact = options[0]["observation"]
            kind = observation_type(route.category, path)
            resolved, _ = resolve_compact_evidence_in_canonical_payload({"field": original}, catalogue)
            model_observation = kind.model_validate(resolved["field"])
            if (model_observation.status == "observed"
                    and value_identity(model_observation.model_dump(mode="json")["value"]) == value_identity(compact["value"])):
                evidence = list(dict.fromkeys([
                    *original.get("evidence", []), *(eid for item in options for eid in item["evidence_ids"]),
                ]))
                if len(evidence) <= 10:
                    _put(draft, path, {**deepcopy(original), "evidence": evidence})
                    decision["decision"] = "agree_preserve_citations"
                else:
                    decision["decision"] = "agree_retain_raw_at_citation_capacity"
            else:
                decision["decision"] = "disagreement_retain_raw_for_review"
                pending_review = True
        result["decisions"].append(decision)
    resolved, errors = resolve_compact_evidence_in_canonical_payload(draft, catalogue)
    if errors:
        raise ValueError("Reconciliation introduced unresolvable evidence")
    env, validation = validate_structured_payload(
        resolved, extraction=extraction, classification=classification, route=route
    )
    safety = apply_phase9_4d_safety_layer(
        json.dumps(draft), extraction=extraction, classification=classification, route=route, catalogue=catalogue
    )
    # Review floors apply to the final safety arm even when additional evidence
    # independently resolves the original role uncertainty.
    rank = {"validated": 0, "review_required": 1, "rejected": 2, "withheld": 3}
    status = max((original_safety["final_review_status"], safety["final_review_status"],
                  "review_required" if pending_review else "validated"), key=rank.__getitem__)
    result.update(payload=draft, envelope=env, validation=validation, enhanced_status=status, safety=safety)
    return result
