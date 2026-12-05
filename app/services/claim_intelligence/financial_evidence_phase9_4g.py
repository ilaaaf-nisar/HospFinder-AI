"""Experimental financial associations scoped to existing canonical evidence."""
from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
import json
import re
from typing import get_args

from app.schemas.structured_claims import SignedMoneyValue

from app.services.claim_intelligence.hybrid_phase9_4f import observation_type
from app.services.claim_intelligence.phase9_4d.safety_layer import apply_phase9_4d_safety_layer
from app.services.claim_intelligence.structured_validation import _strict_parse_json

VERSION = "claims-financial-evidence-v1"
ROLES = {
    "billed amount": ("billed_amount", "billed_amount"),
    "allowed amount": ("allowed_amount", "allowed_amount"),
    "approved amount": ("approved_amount", "approved_amount"),
    "insurer contribution": ("insurer_contribution", "insurer_contribution"),
    "insurer payment": ("insurer_payment", None),
    "patient responsibility": ("patient_responsibility", "patient_responsibility"),
    "deductible": ("deductible", "deductible"),
    "copayment": ("copayment", "copayment"),
    "coinsurance": ("coinsurance", "coinsurance"),
    "adjustment": ("adjustment", None),
    "discount": ("discount", None),
    "reimbursement": ("reimbursement", "requested_reimbursement"),
    "requested reimbursement": ("reimbursement", "requested_reimbursement"),
    "settlement amount": ("settlement_amount", "settlement_amount"),
    "payment amount": ("payment_amount", "payment_amount"),
    "outstanding balance": ("outstanding_balance", "outstanding_amount"),
    "invoice total": ("invoice_total", "invoice_total"),
    "subtotal": ("subtotal", "subtotal"),
    "approval limit": ("authorization_limit", "authorization_limit"),
    "plan paid amount": ("insurer_payment", None),
    "net settlement amount": ("settlement_amount", "settlement_amount"),
    "net settlement amount disbursed": ("settlement_amount", "settlement_amount"),
}
ROW_FIELDS = {"billed_amount", "allowed_amount", "insurer_contribution", "patient_responsibility",
              "deductible", "copayment", "coinsurance"}
SUMMARY_HEADERS = ("document role", "amount")
SERVICE_HEADERS = {"service", "service description", "service item"}


def norm(text):
    return " ".join(text.casefold().split())


def parse_amount(text, currency_context=None):
    match = re.fullmatch(r"(?:(?P<code>[A-Z]{3})\s+)?(?P<amount>-?\d+(?:\.\d{1,4})?)", text.strip())
    if not match:
        return None
    currency, amount = match.group("code", "amount")
    if currency and currency_context and currency != currency_context:
        return None
    return {"amount": amount, "currency": currency or currency_context,
            "currency_status": "observed" if currency else "inherited_document" if currency_context else "missing"}


def parse_comparator_literal(text):
    """Preserve an explicit printed comparator in a component fixture."""
    match = re.fullmatch(r"\s*(<=|>=|<|>|=|≤|≥)\s*(\d+(?:\.\d+)?)\s+([A-Za-z]+(?:/[A-Za-z]+)?)\s*", text)
    if match is None:
        return None
    comparator, number, unit = match.groups()
    return {"comparator": {"≤": "<=", "≥": ">="}.get(comparator, comparator),
            "value_numeric": number, "unit": unit, "source_literal": text}


def _cell(text, span, box=None):
    return {"text": text, "evidence_id": span.evidence_id if span else None,
            "box": box.model_dump(mode="json") if box else None}


def _native_grids(page, spans):
    for table in page.tables:
        measured = defaultdict(dict)
        duplicate = False
        for c in table.cells:
            duplicate |= c.column in measured[c.row]
            measured[c.row][c.column] = c
        widths = [sorted(row) for row in measured.values()]
        valid = bool(widths) and not duplicate and sorted(measured) == list(range(len(measured)))
        valid = valid and all(cols == list(range(len(widths[0]))) for cols in widths)
        grid = []
        if valid:
            header = measured[0]
            previous_bottom = -1
            for row_index in sorted(measured):
                row = measured[row_index]
                boxes = [c.box for c in row.values()]
                if any(box is None for box in boxes):
                    valid = False
                    break
                if (min(box.y0 for box in boxes) < previous_bottom - 1
                        or max(box.y0 for box in boxes) - min(box.y0 for box in boxes) > 1
                        or any(abs(c.box.x0 - header[col].box.x0) > 1
                               or abs(c.box.x1 - header[col].box.x1) > 1 for col, c in row.items())
                        or any(row[col].box.x1 > row[col + 1].box.x0 + 1 for col in range(len(row) - 1))):
                    valid = False
                    break
                previous_bottom = max(box.y1 for box in boxes)
                grid.append([_cell(row[col].text or "", spans.get(row[col].locator), row[col].box)
                             for col in sorted(row)])
        yield table.locator, grid if valid else [], "native_aligned_grid", None if valid else "irregular_or_merged_grid"


def _delimited_grids(page, spans):
    """Use literal separators on OCR/text lines. Never synthesize canonical table cells."""
    current = []
    index = 0
    for span in [*spans, None]:
        parts = [s.strip() for s in span.source_text.split("|")] if span else []
        header = bool(parts) and norm(parts[0]) in {*SERVICE_HEADERS, SUMMARY_HEADERS[0]}
        if current and (header or len(parts) != len(current[0])):
            index += 1
            yield f"p{page.number}/delimited/{index}", current, "explicit_line_delimiters", None
            current = []
        if header or current:
            current.append([_cell(part, span) for part in parts])


def financial_evidence(extraction, route, catalogue):
    if route.document_id != extraction.document_id or route.source_sha256 != extraction.source_sha256:
        raise ValueError("Financial evidence route identity mismatch")
    if not route.eligible:
        return {"version": VERSION, "candidates": [], "ambiguities": []}
    candidates, ambiguity = [], []
    scoped = [e for e in catalogue.entries if e.document_id == str(route.document_id)
              and e.source_sha256 == route.source_sha256 and e.logical_group_index == route.logical_group_index
              and route.page_range[0] <= e.page_number <= route.page_range[1]]
    for page in extraction.pages:
        if not route.page_range[0] <= page.number <= route.page_range[1]:
            continue
        page_entries = [e for e in scoped if e.page_number == page.number]
        native = {e.cell_locator: e for e in page_entries if e.cell_locator}
        grids = _native_grids(page, native) if page.tables else _delimited_grids(
            page, [e for e in page_entries if e.line_locator]
        )
        for table, grid, provenance, issue in grids:
            headers = [norm(c["text"]) for c in grid[0]] if grid else []
            header_roles = [re.sub(r" \([a-z]{3}\)$", "", h) for h in headers[1:]]
            summary = bool(headers) and (headers[0], *header_roles) == SUMMARY_HEADERS
            service = bool(headers) and headers[0] in SERVICE_HEADERS
            if issue or not (summary or service) or not header_roles or len(set(header_roles)) != len(header_roles):
                ambiguity.append({"page": page.number, "table": table, "reason": issue or "missing_or_duplicate_role_headers"})
                continue
            labels = Counter(norm(row[0]["text"]) for row in grid[1:])
            for row_index, row in enumerate(grid[1:], 1):
                label = row[0]["text"]
                if not norm(label) or labels[norm(label)] != 1:
                    ambiguity.append({"table": table, "row": row_index, "reason": "missing_or_duplicate_row_identity"})
                    continue
                for column, cell in enumerate(row[1:], 1):
                    key = norm(label) if summary else header_roles[column - 1]
                    role = ROLES.get(key)
                    if role is None or not cell["evidence_id"] or not row[0]["evidence_id"] or not grid[0][column]["evidence_id"]:
                        ambiguity.append({"table": table, "row": row_index, "column": column, "reason": "unmapped_role_or_missing_evidence"})
                        continue
                    printed_header = grid[0][column]["text"]
                    header_currency = re.search(r"\(([A-Z]{3})\)$", printed_header)
                    value = parse_amount(cell["text"], header_currency.group(1) if header_currency else None)
                    if value is None:
                        ambiguity.append({"table": table, "row": row_index, "column": column, "reason": "unreadable_or_ambiguous_amount"})
                        continue
                    role_id, target = role
                    if service:
                        target = f"line_items[].{target}" if route.category == "explanation_of_benefits" and target in ROW_FIELDS else None
                    elif target is not None and observation_type(route.category, target) is None:
                        target = None
                    candidates.append({
                        "document_id": str(route.document_id), "source_sha256": route.source_sha256,
                        "group_index": route.logical_group_index, "page": page.number, "table": table,
                        "row": row_index, "column": column, "row_label": label, "column_header": printed_header,
                        "raw_cell_text": cell["text"], "cell_box": cell["box"], "row_label_box": row[0]["box"],
                        "column_header_box": grid[0][column]["box"], "amount_evidence_id": cell["evidence_id"],
                        "row_evidence_id": row[0]["evidence_id"], "column_evidence_id": grid[0][column]["evidence_id"],
                        "scope": "document_summary" if summary else "service_row",
                        "role": role_id, "role_mapping_label": key, "canonical_target": target,
                        "value": value, "currency_context": header_currency.group(1) if header_currency else None,
                        "association_provenance": provenance, "ambiguous": False,
                    })
    for candidate in candidates:
        if candidate["scope"] == "document_summary":
            values = {(_money_identity(c["value"])) for c in candidates
                      if c["scope"] == "document_summary" and c["role"] == candidate["role"]}
            if len(values) > 1:
                candidate["ambiguous"] = True
                ambiguity.append({"table": candidate["table"], "row": candidate["row"], "reason": "conflicting_summary_role"})
    return {"version": VERSION, "candidates": candidates, "ambiguities": ambiguity}


def _money_identity(value):
    return Decimal(value["amount"]), value.get("currency")


def augment_messages(messages, evidence):
    suffix = "\n<<<END_UNTRUSTED_DOCUMENT_TEXT>>>"
    tables = defaultdict(list)
    for candidate in evidence["candidates"]:
        if not candidate["ambiguous"]:
            tables[candidate["table"]].append(candidate)
    hints = []
    for cols in tables.values():
        rows = defaultdict(list)
        for c in cols:
            rows[c["row"]].append(c)
        if cols[0]["association_provenance"] == "explicit_line_delimiters":
            label = "Summary" if cols[0]["scope"] == "document_summary" else "Services"
            hints.append(f"{label} pipe rows " + " ".join(row[0]["row_evidence_id"] for row in rows.values()))
        elif cols[0]["scope"] == "document_summary":
            hints.append("Summary label/value " + " ".join(f'{c["row_evidence_id"]}/{c["amount_evidence_id"]}' for c in cols))
        else:
            columns = {c["column"]: c["column_evidence_id"] for c in cols}
            order = sorted(columns)
            hints.append("Columns " + " ".join(columns[index] for index in order))
            for row in rows.values():
                amounts = {c["column"]: c["amount_evidence_id"] for c in row}
                hints.append(f'{row[0]["row_evidence_id"]}: ' + " ".join(amounts.get(index, "-") for index in order))
    if not hints:
        return deepcopy(messages)
    result = deepcopy(messages)
    content = result[1]["content"]
    before, marker, after = content.rpartition(suffix)
    if not marker:
        raise ValueError("Unexpected Arm C source boundary")
    result[1]["content"] = before + "\nFinancial links:\n" + "\n".join(hints) + marker + after
    return result


def reconcile_financial(raw, context, evidence):
    """Add explicit observations only to valid drafts. Preserve raw data and disposition floor."""
    safety = apply_phase9_4d_safety_layer(raw, **context)
    draft, _ = _strict_parse_json(raw, 512_000)
    if not isinstance(draft, dict) or not safety["final_valid"]:
        return None, safety, [{"decision": "original_rejection_preserved"}]
    decisions = []
    needs_review = any(item["reason"] == "conflicting_summary_role" for item in evidence["ambiguities"])
    items = draft.get("line_items", [])
    source_rows = defaultdict(set)
    for c in evidence["candidates"]:
        if c["scope"] == "service_row":
            source_rows[norm(c["row_label"])].add((c["table"], c["row"]))
    for c in evidence["candidates"]:
        target = c["canonical_target"]
        if c["ambiguous"] or not target:
            continue
        parent = draft
        if target.startswith("line_items[]."):
            label = norm(c["row_label"])
            matches = [item for item in items if norm(item.get("description", {}).get("value") or "") == label]
            if len(matches) != 1 or len(source_rows[label]) != 1:
                decisions.append({"decision": "service_row_identity_unresolved", "candidate": c})
                continue
            parent, target = matches[0], target.split(".")[-1]
        original = parent.get(target)
        if original is not None:
            value = original.get("value")
            if original.get("status") != "observed" or not isinstance(value, dict) or _money_identity(value) != _money_identity(c["value"]):
                needs_review = True
                decisions.append({"decision": "observed_disagreement_retained", "candidate": c, "original": original})
            continue
        field_type = observation_type(context["route"].category, target) if c["scope"] == "document_summary" else None
        signed = field_type is not None and SignedMoneyValue in get_args(field_type.model_fields["value"].annotation)
        if Decimal(c["value"]["amount"]) < 0 and not signed:
            needs_review = True
            decisions.append({"decision": "signed_candidate_requires_explicit_signed_target", "candidate": c})
            continue
        evidence_ids = [c["amount_evidence_id"]]
        if c["value"]["currency_status"] == "inherited_document" and c["column_evidence_id"] not in evidence_ids:
            evidence_ids.append(c["column_evidence_id"])
        parent[target] = {"status": "observed", "value": c["value"], "evidence": evidence_ids}
        decisions.append({"decision": "added_source_observation", "candidate": c})
    assembled = json.dumps(draft)
    checked = apply_phase9_4d_safety_layer(assembled, **context)
    if not checked["final_valid"]:
        return assembled, checked, decisions
    if needs_review or safety["final_review_status"] == "review_required":
        checked["final_review_status"] = "review_required"
    return assembled, checked, decisions
