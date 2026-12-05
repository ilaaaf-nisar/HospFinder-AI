"""Phase 9.4R — Generalized Deterministic Financial Table Extraction, Semantic Completeness & Evidence-Grounded Hybrid Merge.

STRICT SAFETY & ANTI-OVERFITTING INVARIANTS:
  - Versioned separately as claims-hybrid-financial-recovery-v1.0.0.
  - Reuses existing Phase 9.4F explicit-label definitions, Phase 9.4G native grid/role mappings,
    Phase 9.4P corruption detection & partial recovery, and strict numeric completeness (v4.1.0/v4.2.0).
  - NEVER accesses development or confirmation gold annotations at runtime.
  - NEVER hardcodes record IDs, patient/provider names, failed amounts, claim references, document hashes,
    template IDs, expected line-item counts, or expected review outcomes.
  - NEVER infers financial roles from column position when headers are missing or ambiguous.
  - NEVER copies billed amounts into paid amounts, infers hidden OCR digits, converts unreadable values to zero,
    invents currency conversions, or treats arithmetic as proof of an unreadable source value.
  - NEVER silently overwrites conflicting observed LLM values; preserves uncertainty and routes to review_required.
  - NEVER promotes previously rejected documents directly to validated.
  - Always revalidates the complete merged payload under the unmodified strict Pydantic schema and 8-layer validator.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import re
from typing import Any, get_args

from pydantic import ValidationError

from app.schemas.document_classification import DocumentClassificationResult
from app.schemas.document_extraction import ExtractionResult
from app.schemas.structured_claims import (
    IdentifierValue,
    ModelExecutionMetadata,
    MoneyValue,
    SchemaRouteDecision,
    SignedMoneyValue,
    StructuredExtractionEnvelope,
    StructuredValidationResult,
)
from app.services.claim_intelligence.compact_evidence import (
    EvidenceCatalogue,
    EvidenceCatalogueEntry,
    build_evidence_catalogue,
    resolve_compact_evidence_in_canonical_payload,
)
from app.services.claim_intelligence.financial_evidence_phase9_4g import (
    ROLES as BASE_FINANCIAL_ROLES,
    SERVICE_HEADERS as BASE_SERVICE_HEADERS,
    SUMMARY_HEADERS as BASE_SUMMARY_HEADERS,
    _native_grids,
    norm as _norm_ws,
)
from app.services.claim_intelligence.hybrid_phase9_4f import (
    LABEL_PATHS as BASE_LABEL_PATHS,
    observation_type,
)
from app.services.claim_intelligence.postprocess_repair_phase9_4p import (
    PartialRecoveryAudit,
    StructuralRepairAudit,
    apply_authorized_structural_repair,
    apply_evidence_grounded_partial_recovery,
    source_span_has_corrupted_or_unreadable_evidence,
)
from app.services.claim_intelligence.structured_validation import (
    ValidationConfig,
    _EXPLICIT_ILLEGIBLE_SOURCE_RE,
    _STRICT_NUM_TOKEN_RE,
    _strict_parse_json,
    validate_structured_payload,
)

HYBRID_FINANCIAL_POLICY_VERSION = "claims-hybrid-financial-recovery-v1.0.0"

FINANCIAL_DOCUMENT_CATEGORIES: frozenset[str] = frozenset(
    {
        "medical_invoice",
        "explanation_of_benefits",
        "claim_settlement",
        "insurance_authorization",
    }
)

# Extended generalized service-table column-0 header labels (case-folded).
EXTENDED_SERVICE_HEADERS: frozenset[str] = frozenset(
    {
        *BASE_SERVICE_HEADERS,
        "description",
        "item",
        "item description",
        "service / item",
        "procedure",
        "procedure description",
        "service name",
        "line item",
    }
)

# Extended generalized financial role map built directly on Phase 9.4G ROLES.
# Maps normalized column/row label -> (semantic_role_id, canonical_field_name_or_None).
EXTENDED_FINANCIAL_ROLES: dict[str, tuple[str, str | None]] = {
    **BASE_FINANCIAL_ROLES,
    "billed": ("billed_amount", "billed_amount"),
    "charges": ("billed_amount", "billed_amount"),
    "charged amount": ("billed_amount", "billed_amount"),
    "claimed amount": ("claimed_amount", "requested_claim_amount"),
    "requested claim amount": ("claimed_amount", "requested_claim_amount"),
    "allowed": ("allowed_amount", "allowed_amount"),
    "approved": ("approved_amount", "approved_amount"),
    "covered amount": ("covered_amount", "covered_amount"),
    "copay": ("copayment", "copayment"),
    "co-payment": ("copayment", "copayment"),
    "co-insurance": ("coinsurance", "coinsurance"),
    "adjustments": ("adjustment", "adjustments"),
    "contractual adjustment": ("adjustment", "adjustments"),
    "plan paid": ("insurer_contribution", "insurer_contribution"),
    "benefit paid": ("insurer_contribution", "insurer_contribution"),
    "paid amount": ("paid_amount", "amount_paid"),
    "amount paid": ("paid_amount", "amount_paid"),
    "patient share": ("patient_responsibility", "patient_responsibility"),
    "tax": ("tax", "tax"),
    "vat": ("tax", "tax"),
    "line total": ("line_amount", "line_amount"),
    "line amount": ("line_amount", "line_amount"),
    "extended amount": ("line_amount", "line_amount"),
    "unit price": ("unit_price", "unit_price"),
    "rate": ("unit_price", "unit_price"),
    "quantity": ("quantity", "quantity"),
    "qty": ("quantity", "quantity"),
    "code": ("billing_code", "billing_code"),
    "billing code": ("billing_code", "billing_code"),
    "service code": ("billing_code", "billing_code"),
    "cpt code": ("billing_code", "billing_code"),
    "authorization limit": ("authorization_limit", "authorization_limit"),
    "benefit limit": ("authorization_limit", "authorization_limit"),
    "approved benefit limit": ("authorization_limit", "authorization_limit"),
    "rejected or disallowed amount": ("disallowed_amount", "rejected_or_disallowed_amount"),
    "disallowed amount": ("disallowed_amount", "rejected_or_disallowed_amount"),
    "deduction": ("deduction", "deductions"),
    "deductions": ("deduction", "deductions"),
    "total amount due": ("invoice_total", "invoice_total"),
}

EOB_ROW_MONEY_FIELDS: frozenset[str] = frozenset(
    {
        "billed_amount",
        "allowed_amount",
        "covered_amount",
        "insurer_contribution",
        "deductible",
        "copayment",
        "coinsurance",
        "patient_responsibility",
    }
)
EOB_ROW_SIGNED_LIST_FIELDS: frozenset[str] = frozenset({"adjustments"})

INVOICE_ROW_MONEY_FIELDS: frozenset[str] = frozenset({"unit_price", "tax"})
INVOICE_ROW_SIGNED_FIELDS: frozenset[str] = frozenset({"discount", "line_amount"})
INVOICE_ROW_EXTRA_FIELDS: frozenset[str] = frozenset({"billing_code", "quantity"})

SIGNED_CANONICAL_TARGETS: frozenset[str] = frozenset(
    {
        "adjustments",
        "discount",
        "discounts",
        "deductions",
        "line_amount",
        "invoice_total",
        "outstanding_amount",
        "settlement_amount",
    }
)

# Extended identifier label paths reusing Phase 9.4F LABEL_PATHS.
IDENTIFIER_LABEL_PATHS: dict[str, tuple[str, ...]] = {
    **{
        k: v
        for k, v in BASE_LABEL_PATHS.items()
        if any(
            seg in p
            for p in v
            for seg in ("reference", "person_reference", "policy_reference", "membership_reference")
        )
    },
    "prescription reference": ("prescription_reference",),
    "prescription number": ("prescription_reference",),
    "laboratory reference": ("laboratory_reference",),
    "lab reference": ("laboratory_reference",),
    "report reference": ("report_reference",),
    "claim number": ("claim_reference",),
    "eob number": ("eob_reference",),
    "settlement number": ("settlement_reference",),
    "authorization number": ("authorization_reference",),
}

_CURRENCY_SYMBOL_TO_ISO: dict[str, str] = {"$": "USD", "€": "EUR", "£": "GBP"}
_ISO_CURRENCY_RE = re.compile(r"\b([A-Z]{3})\b")
_KNOWN_ISO_CURRENCIES: frozenset[str] = frozenset(
    {"USD", "EUR", "GBP", "SAR", "AED", "INR", "CAD", "AUD", "CHF", "JPY", "KWD", "QAR", "BHD", "OMR", "SGD", "ZAR"}
)
_HEADER_CURRENCY_RE = re.compile(r"\(([A-Z]{3})\)\s*$")
_HEADER_SYMBOL_RE = re.compile(r"\(([$€£])\)\s*$")
_TOTAL_ROW_RE = re.compile(
    r"^(?:grand\s+|sub\s*|invoice\s+|claim\s+|net\s+|summary\s+)?(?:total|subtotal|balance\s+due|amount\s+due|summary\s+total)\b",
    re.I,
)
_PAGE_CONTINUATION_HEADER_RE = re.compile(
    r"^(?:page\s+\d+(?:\s+of\s+\d+)?|continued(?:\s+from\s+previous\s+page)?|service\s+breakdown\s*\(continued\)|itemized\s+charges\s*\(continued\))$",
    re.I,
)
_STRUCTURED_INVOICE_ITEM_RE = re.compile(
    r"^Item\s+(?P<idx>\d+)\s*:\s*(?P<desc>[^|]+?)(?:\s*\|\s*(?P<rest>.+))?$",
    re.I,
)
_CLEAN_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9./-]{1,79}$")
_CORRUPTION_GLYPH_RE = re.compile(r"[@#?!~*]")
_QUANTITY_RE = re.compile(r"^(?P<num>\d+(?:\.\d{1,4})?)(?:\s+(?P<unit>[A-Za-z]{1,16}))?$")
_DOCUMENT_CURRENCY_LINE_RE = re.compile(
    r"^(?:billing\s+currency|currency)\s*:\s*([A-Z]{3})\s*$",
    re.I,
)


def _sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _money_identity(val: dict[str, Any]) -> tuple[Decimal, str | None]:
    return Decimal(str(val["amount"])), val.get("currency")


def _extract_ocr_disagreement_locators(extraction: ExtractionResult, page_range: tuple[int, int]) -> set[str]:
    """Collect every line_locator flagged with a multi-pass OCR disagreement within page_range."""
    flagged: set[str] = set()
    for page in extraction.pages:
        if not (page_range[0] <= page.number <= page_range[1]):
            continue
        agreement = getattr(page, "ocr_agreement", None)
        if agreement is None:
            continue
        for dis in getattr(agreement, "disagreements", []) or []:
            loc = getattr(dis, "primary_line_locator", None) or getattr(dis, "line_locator", None)
            if loc:
                flagged.add(loc)
    return flagged


def _detect_document_currency_context(entries: list[EvidenceCatalogueEntry]) -> tuple[str | None, bool]:
    """Detect a single unambiguous explicit document-level currency from 'Currency: XXX' lines."""
    found: set[str] = set()
    for entry in entries:
        for seg in entry.source_text.split("|"):
            m = _DOCUMENT_CURRENCY_LINE_RE.match(seg.strip())
            if m and m.group(1) in _KNOWN_ISO_CURRENCIES:
                found.add(m.group(1))
    if len(found) == 1:
        return next(iter(found)), False
    if len(found) > 1:
        return None, True
    return None, False


def parse_strict_money_cell(
    raw_text: str,
    *,
    header_currency: str | None = None,
    document_currency: str | None = None,
    allow_negative: bool = False,
) -> dict[str, Any]:
    """Strictly parse a financial cell without digit inference, zero coercion, or currency invention.

    Returns dict with keys:
      - status: 'observed' | 'unreadable' | 'ambiguous' | 'not_found'
      - value: MoneyValue/SignedMoneyValue dict or None
      - reason: diagnostic code
    """
    text = raw_text.strip()
    if not text or text in {"-", "--", "—", "N/A", "n/a", "NA"}:
        return {"status": "not_found", "value": None, "reason": "empty_or_na_cell"}

    # 1. Explicit illegibility or OCR-corrupted numeric tokens MUST become 'unreadable' (never guessed/zeroed).
    has_corr, triggers = source_span_has_corrupted_or_unreadable_evidence(text)
    if has_corr or _EXPLICIT_ILLEGIBLE_SOURCE_RE.search(text) or _CORRUPTION_GLYPH_RE.search(text):
        return {
            "status": "unreadable",
            "value": None,
            "reason": "ocr_corrupted_or_illegible_cell",
            "triggers": triggers or ["corruption_glyph_present"],
        }

    # 2. Detect explicit ISO currency codes and currency symbols in the cell.
    iso_codes = [c for c in _ISO_CURRENCY_RE.findall(text) if c in _KNOWN_ISO_CURRENCIES]
    symbols = [ch for ch in text if ch in _CURRENCY_SYMBOL_TO_ISO]
    symbol_isos = [_CURRENCY_SYMBOL_TO_ISO[s] for s in symbols]
    explicit_currencies = list(dict.fromkeys([*iso_codes, *symbol_isos]))

    if len(explicit_currencies) > 1:
        return {
            "status": "ambiguous",
            "value": None,
            "reason": "multiple_currencies_in_cell",
            "currencies_detected": explicit_currencies,
        }

    cell_currency = explicit_currencies[0] if explicit_currencies else None
    if cell_currency and header_currency and cell_currency != header_currency:
        return {
            "status": "ambiguous",
            "value": None,
            "reason": "cell_currency_conflicts_with_header_currency",
            "cell_currency": cell_currency,
            "header_currency": header_currency,
        }

    # Reject slash-separated dual-currency expressions (e.g. "USD/EUR 50.00" or "50.00 / 45.00").
    if "/" in text:
        return {"status": "ambiguous", "value": None, "reason": "ambiguous_slash_expression"}

    # Strip the single recognized currency code/symbol for strict numeric validation.
    stripped = text
    if iso_codes:
        stripped = re.sub(rf"\b{re.escape(iso_codes[0])}\b", "", stripped, count=1).strip()
    if symbols:
        stripped = stripped.replace(symbols[0], "", 1).strip()

    # Handle leading sign before symbol, e.g., "-$40.00" or "($40.00)".
    # Strict numeric completeness check: the ENTIRE stripped token must be a single valid _STRICT_NUM_TOKEN_RE match.
    matches = list(_STRICT_NUM_TOKEN_RE.finditer(stripped))
    if len(matches) != 1 or matches[0].group(0).strip() != stripped:
        # Distinguish European comma-decimal or garbled alphanumeric digits vs unreadable.
        if re.search(r"\d+[A-Za-z]|[A-Za-z]\d+", stripped):
            return {
                "status": "unreadable",
                "value": None,
                "reason": "alphanumeric_ocr_corruption_in_number",
            }
        return {
            "status": "ambiguous",
            "value": None,
            "reason": "non_strict_or_multiple_numeric_tokens",
        }

    tok = matches[0].group(0).strip()
    negative_paren = tok.startswith("(") and tok.endswith(")")
    if negative_paren:
        inner = tok[1:-1].strip().replace(",", "")
        num_str = f"-{inner}"
    else:
        num_str = tok.replace(",", "")

    try:
        dec = Decimal(num_str)
    except InvalidOperation:
        return {"status": "ambiguous", "value": None, "reason": "decimal_parse_failed"}

    if dec < Decimal("0") and not allow_negative:
        return {
            "status": "ambiguous",
            "value": None,
            "reason": "signed_negative_on_unsigned_role",
        }

    # Determine currency & currency_status strictly without inventing conversions.
    if cell_currency:
        final_currency = cell_currency
        currency_status = "observed"
    elif header_currency:
        final_currency = header_currency
        currency_status = "inherited_document"
    elif document_currency:
        final_currency = document_currency
        currency_status = "inherited_document"
    else:
        final_currency = None
        currency_status = "missing"

    return {
        "status": "observed",
        "value": {
            "amount": num_str,
            "currency": final_currency,
            "currency_status": currency_status,
        },
        "reason": "strict_numeric_match",
    }


def _extract_header_role_and_currency(raw_header: str) -> tuple[str | None, str | None, str | None]:
    """Parse a table column header into (role_id, canonical_field, header_currency).

    Returns (None, None, None) if header is missing or unmapped (NEVER guesses by column position).
    """
    cleaned = _norm_ws(raw_header)
    if not cleaned:
        return None, None, None

    header_currency: str | None = None
    m_iso = _HEADER_CURRENCY_RE.search(raw_header.strip())
    if m_iso and m_iso.group(1) in _KNOWN_ISO_CURRENCIES:
        header_currency = m_iso.group(1)
        cleaned = _norm_ws(raw_header.strip()[: m_iso.start()])
    else:
        m_sym = _HEADER_SYMBOL_RE.search(raw_header.strip())
        if m_sym:
            header_currency = _CURRENCY_SYMBOL_TO_ISO[m_sym.group(1)]
            cleaned = _norm_ws(raw_header.strip()[: m_sym.start()])

    # Check for conflicting currencies inside the same header (e.g. "Billed (USD/EUR)").
    iso_in_hdr = [c for c in _ISO_CURRENCY_RE.findall(raw_header) if c in _KNOWN_ISO_CURRENCIES]
    if len(set(iso_in_hdr)) > 1:
        return None, None, None

    role = EXTENDED_FINANCIAL_ROLES.get(cleaned)
    if role is None:
        return None, None, header_currency
    return role[0], role[1], header_currency


def _is_probable_wrapped_description_continuation(text: str) -> bool:
    """Detect a safe, unambiguous multi-line wrapped service description continuation."""
    s = text.strip()
    if not s or "|" in s:
        return False
    if ":" in s:
        return False
    if _TOTAL_ROW_RE.match(s) or _PAGE_CONTINUATION_HEADER_RE.match(s):
        return False
    # Reject lines containing numeric currency/money tokens, dates, or standard section markers.
    if _STRICT_NUM_TOKEN_RE.search(s) or _EXPLICIT_ILLEGIBLE_SOURCE_RE.search(s):
        return False
    if re.match(r"^(?:notes?|remarks?|end\s+of|explanation|provider|patient|claim|eob|invoice|settlement|authorization)\b", s, re.I):
        return False
    # Must look like a short descriptive phrase (1-8 words, letters/hyphens/parentheses).
    words = s.split()
    if not (1 <= len(words) <= 8):
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9\s/(),&-]{1,80}", s))


def _is_delimited_table_header(parts: list[str]) -> tuple[bool, str | None]:
    """Check whether a pipe-split row is a recognized service or summary table header."""
    if len(parts) < 2:
        return False, None
    col0 = _norm_ws(parts[0])
    if (col0, *[_norm_ws(re.sub(r"\s*\([A-Za-z$€£]{1,3}\)\s*$", "", p)) for p in parts[1:]]) == BASE_SUMMARY_HEADERS:
        return True, "document_summary"
    if col0 in EXTENDED_SERVICE_HEADERS:
        return True, "service_table"
    return False, None


def _collect_delimited_tables_across_pages(
    scoped_entries: list[EvidenceCatalogueEntry],
    pages_with_native_tables: set[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Segment delimited pipe tables across pages, handling wrapped descriptions and multi-page continuations."""
    tables: list[dict[str, Any]] = []
    ambiguities: list[dict[str, Any]] = []

    by_page: dict[int, list[EvidenceCatalogueEntry]] = defaultdict(list)
    for entry in scoped_entries:
        if entry.line_locator and entry.page_number not in pages_with_native_tables:
            by_page[entry.page_number].append(entry)

    active_table: dict[str, Any] | None = None
    table_counter = 0

    def _finalize_active() -> None:
        nonlocal active_table
        if active_table is not None:
            if len(active_table["rows"]) >= 1:
                tables.append(active_table)
            else:
                ambiguities.append(
                    {
                        "page": active_table["start_page"],
                        "table": active_table["table_id"],
                        "reason": "header_without_data_rows",
                    }
                )
            active_table = None

    sorted_pages = sorted(by_page)
    for p_idx, page_num in enumerate(sorted_pages):
        entries = by_page[page_num]
        # Allow multi-page continuation ONLY if previous page ended inside an active service table.
        continued_from_prev = (
            active_table is not None
            and active_table["kind"] == "service_table"
            and p_idx > 0
            and page_num == sorted_pages[p_idx - 1] + 1
        )
        if not continued_from_prev:
            _finalize_active()

        for entry_idx, entry in enumerate(entries):
            raw_line = entry.source_text.strip()
            if not raw_line:
                if not continued_from_prev:
                    _finalize_active()
                continue

            # Skip benign page-top continuation banners when continuing a multi-page service table.
            if continued_from_prev and entry_idx <= 2 and _PAGE_CONTINUATION_HEADER_RE.match(raw_line):
                continue

            if "|" in raw_line:
                parts = [p.strip() for p in raw_line.split("|")]
                is_hdr, hdr_kind = _is_delimited_table_header(parts)

                # Multi-page repeated header matching active table -> continue seamlessly!
                if (
                    is_hdr
                    and continued_from_prev
                    and active_table is not None
                    and hdr_kind == active_table["kind"]
                    and [_norm_ws(p) for p in parts] == [_norm_ws(c["text"]) for c in active_table["header_cells"]]
                ):
                    active_table["pages"].add(page_num)
                    active_table["is_multipage"] = True
                    continued_from_prev = False
                    continue

                if is_hdr:
                    _finalize_active()
                    table_counter += 1
                    active_table = {
                        "table_id": f"p{page_num}/delimited/{table_counter}",
                        "kind": hdr_kind,
                        "start_page": page_num,
                        "pages": {page_num},
                        "is_multipage": False,
                        "provenance": "explicit_line_delimiters",
                        "header_cells": [
                            {"text": part, "evidence_id": entry.evidence_id, "line_locator": entry.line_locator, "box": None}
                            for part in parts
                        ],
                        "rows": [],
                    }
                    continued_from_prev = False
                    continue

                if active_table is not None:
                    expected_cols = len(active_table["header_cells"])
                    if len(parts) == expected_cols:
                        # Check for wrapped continuation row formatted as "continuation text | | | "
                        if (
                            active_table["kind"] == "service_table"
                            and active_table["rows"]
                            and parts[0]
                            and all(not p for p in parts[1:])
                            and _is_probable_wrapped_description_continuation(parts[0])
                        ):
                            prev_row = active_table["rows"][-1]
                            prev_row["cells"][0].setdefault("primary_text", prev_row["cells"][0]["text"])
                            prev_row["cells"][0]["text"] = f"{prev_row['cells'][0]['text']} {parts[0]}".strip()
                            prev_row["cells"][0]["extra_evidence_ids"].append(entry.evidence_id)
                            prev_row["wrapped_continuation"] = True
                            continue

                        if continued_from_prev:
                            active_table["is_multipage"] = True
                            continued_from_prev = False
                        active_table["pages"].add(page_num)
                        active_table["rows"].append(
                            {
                                "page": page_num,
                                "line_locator": entry.line_locator,
                                "wrapped_continuation": False,
                                "cells": [
                                    {
                                        "text": part,
                                        "evidence_id": entry.evidence_id,
                                        "extra_evidence_ids": [],
                                        "line_locator": entry.line_locator,
                                        "box": None,
                                    }
                                    for part in parts
                                ],
                            }
                        )
                        continue
                    else:
                        # Column count mismatch ends the table; record ambiguity if it looked like a malformed row.
                        if len(parts) >= 2 and not any(":" in p for p in parts):
                            ambiguities.append(
                                {
                                    "page": page_num,
                                    "table": active_table["table_id"],
                                    "evidence_id": entry.evidence_id,
                                    "reason": "column_count_mismatch_in_delimited_row",
                                    "expected_columns": expected_cols,
                                    "observed_columns": len(parts),
                                }
                            )
                        _finalize_active()
                        continued_from_prev = False
                        continue
                else:
                    # Pipe-delimited numeric row with NO valid recognized header -> record missing/ambiguous header!
                    if (
                        len(parts) >= 3
                        and not any(":" in p for p in parts)
                        and sum(1 for p in parts[1:] if _STRICT_NUM_TOKEN_RE.search(p)) >= 2
                    ):
                        ambiguities.append(
                            {
                                "page": page_num,
                                "evidence_id": entry.evidence_id,
                                "reason": "missing_or_ambiguous_table_header",
                                "raw_text": raw_line[:120],
                            }
                        )
                    continue
            else:
                # Non-pipe line inside an active service table: check for wrapped service description.
                if (
                    active_table is not None
                    and active_table["kind"] == "service_table"
                    and active_table["rows"]
                    and not continued_from_prev
                    and _is_probable_wrapped_description_continuation(raw_line)
                ):
                    prev_row = active_table["rows"][-1]
                    prev_row["cells"][0].setdefault("primary_text", prev_row["cells"][0]["text"])
                    prev_row["cells"][0]["text"] = f"{prev_row['cells'][0]['text']} {raw_line}".strip()
                    prev_row["cells"][0]["extra_evidence_ids"].append(entry.evidence_id)
                    prev_row["wrapped_continuation"] = True
                    continue
                _finalize_active()
                continued_from_prev = False

    _finalize_active()
    return tables, ambiguities


def _extract_structured_invoice_line_items(
    scoped_entries: list[EvidenceCatalogueEntry],
    *,
    document_currency: str | None,
    ocr_disagreement_locators: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract explicitly labeled invoice line items of the form:
    'Item N: <description> | Code: <code> | Line Total: <amount>' (or Qty / Unit Price).
    """
    rows: list[dict[str, Any]] = []
    ambiguities: list[dict[str, Any]] = []

    for entry in scoped_entries:
        if not entry.line_locator:
            continue
        m = _STRUCTURED_INVOICE_ITEM_RE.match(entry.source_text.strip())
        if not m:
            continue
        desc_raw = m.group("desc").strip()
        rest = m.group("rest") or ""
        if not desc_raw:
            ambiguities.append(
                {
                    "page": entry.page_number,
                    "evidence_id": entry.evidence_id,
                    "reason": "structured_invoice_item_missing_description",
                }
            )
            continue

        has_line_disagreement = entry.line_locator in ocr_disagreement_locators
        cells: dict[str, dict[str, Any]] = {}
        for segment in [s.strip() for s in rest.split("|") if s.strip()]:
            lbl, sep, val = segment.partition(":")
            if not sep:
                continue
            key = _norm_ws(lbl)
            role_info = EXTENDED_FINANCIAL_ROLES.get(key)
            if role_info is None:
                continue
            role_id, canonical_field = role_info
            val_s = val.strip()

            if canonical_field == "billing_code":
                if _CLEAN_IDENTIFIER_RE.fullmatch(val_s) and not _CORRUPTION_GLYPH_RE.search(val_s):
                    cells["billing_code"] = {
                        "role": role_id,
                        "canonical_field": "billing_code",
                        "status": "observed",
                        "value": {"value": val_s},
                        "raw_text": val_s,
                        "evidence_ids": [entry.evidence_id],
                        "column_header": lbl.strip(),
                        "has_ocr_disagreement": has_line_disagreement,
                        "ambiguity_reason": None,
                    }
                else:
                    cells["billing_code"] = {
                        "role": role_id,
                        "canonical_field": "billing_code",
                        "status": "unreadable",
                        "value": None,
                        "raw_text": val_s,
                        "evidence_ids": [entry.evidence_id],
                        "column_header": lbl.strip(),
                        "has_ocr_disagreement": has_line_disagreement,
                        "ambiguity_reason": "corrupted_billing_code",
                    }
            elif canonical_field == "quantity":
                qm = _QUANTITY_RE.fullmatch(val_s)
                if qm:
                    qval: dict[str, Any] = {"value": qm.group("num")}
                    if qm.group("unit"):
                        qval["unit"] = qm.group("unit")
                    cells["quantity"] = {
                        "role": role_id,
                        "canonical_field": "quantity",
                        "status": "observed",
                        "value": qval,
                        "raw_text": val_s,
                        "evidence_ids": [entry.evidence_id],
                        "column_header": lbl.strip(),
                        "has_ocr_disagreement": has_line_disagreement,
                        "ambiguity_reason": None,
                    }
                else:
                    cells["quantity"] = {
                        "role": role_id,
                        "canonical_field": "quantity",
                        "status": "unreadable",
                        "value": None,
                        "raw_text": val_s,
                        "evidence_ids": [entry.evidence_id],
                        "column_header": lbl.strip(),
                        "has_ocr_disagreement": has_line_disagreement,
                        "ambiguity_reason": "unreadable_quantity",
                    }
            elif canonical_field in (*INVOICE_ROW_MONEY_FIELDS, *INVOICE_ROW_SIGNED_FIELDS):
                allow_neg = canonical_field in SIGNED_CANONICAL_TARGETS
                parsed = parse_strict_money_cell(
                    val_s,
                    document_currency=document_currency,
                    allow_negative=allow_neg,
                )
                cells[canonical_field] = {
                    "role": role_id,
                    "canonical_field": canonical_field,
                    "status": parsed["status"],
                    "value": parsed["value"],
                    "raw_text": val_s,
                    "evidence_ids": [entry.evidence_id],
                    "column_header": lbl.strip(),
                    "has_ocr_disagreement": has_line_disagreement,
                    "ambiguity_reason": None if parsed["status"] == "observed" else parsed["reason"],
                }

        if cells:
            rows.append(
                {
                    "table_id": f"p{entry.page_number}/structured_items",
                    "provenance": "explicit_item_key_value",
                    "page": entry.page_number,
                    "row_index": int(m.group("idx")),
                    "description": desc_raw,
                    "description_norm": _norm_ws(desc_raw),
                    "description_evidence_ids": [entry.evidence_id],
                    "wrapped_continuation": False,
                    "is_multipage_table": False,
                    "has_ocr_disagreement": has_line_disagreement,
                    "duplicate_description": False,
                    "cells": cells,
                }
            )

    desc_counts = Counter(r["description_norm"] for r in rows)
    for r in rows:
        if desc_counts[r["description_norm"]] > 1:
            r["duplicate_description"] = True
    return rows, ambiguities


def extract_financial_tables_and_candidates(
    extraction: ExtractionResult,
    route: SchemaRouteDecision,
    catalogue: EvidenceCatalogue,
) -> dict[str, Any]:
    """Deterministically extract structured financial tables, service rows, and document summaries.

    Strictly scoped to (document_id, source_sha256, logical_group_index, page_range).
    Returns empty tables for non-financial categories.
    """
    if route.document_id != extraction.document_id or route.source_sha256 != extraction.source_sha256:
        raise ValueError("Hybrid financial extraction route identity mismatch.")

    base_out: dict[str, Any] = {
        "policy_version": HYBRID_FINANCIAL_POLICY_VERSION,
        "category": route.category,
        "applicable_financial_category": route.category in FINANCIAL_DOCUMENT_CATEGORIES,
        "service_rows": [],
        "summary_candidates": [],
        "ambiguities": [],
        "tables_audited": 0,
        "multipage_tables_detected": 0,
        "wrapped_rows_detected": 0,
        "duplicate_service_rows_detected": 0,
        "total_rows_separated_from_line_items": 0,
    }
    if not route.eligible or route.category not in FINANCIAL_DOCUMENT_CATEGORIES:
        return base_out

    scoped_entries = [
        e
        for e in catalogue.entries
        if e.document_id == str(route.document_id)
        and e.source_sha256 == route.source_sha256
        and e.logical_group_index == route.logical_group_index
        and route.page_range[0] <= e.page_number <= route.page_range[1]
    ]
    ocr_disagreement_locators = _extract_ocr_disagreement_locators(extraction, route.page_range)
    doc_currency, doc_currency_conflict = _detect_document_currency_context(scoped_entries)
    if doc_currency_conflict:
        base_out["ambiguities"].append({"reason": "conflicting_document_level_currencies"})

    # 1. Collect native PDF coordinate-aligned grids (reusing Phase 9.4G _native_grids).
    raw_tables: list[dict[str, Any]] = []
    ambiguities: list[dict[str, Any]] = list(base_out["ambiguities"])
    pages_with_native_tables: set[int] = set()

    for page in extraction.pages:
        if not (route.page_range[0] <= page.number <= route.page_range[1]):
            continue
        if not page.tables:
            continue
        pages_with_native_tables.add(page.number)
        page_entries = [e for e in scoped_entries if e.page_number == page.number]
        native_map = {e.cell_locator: e for e in page_entries if e.cell_locator}
        for table_loc, grid, provenance, issue in _native_grids(page, native_map):
            if issue or len(grid) < 2:
                ambiguities.append(
                    {
                        "page": page.number,
                        "table": table_loc,
                        "reason": issue or "empty_native_grid",
                    }
                )
                continue
            header_texts = [c["text"] for c in grid[0]]
            is_hdr, hdr_kind = _is_delimited_table_header(header_texts)
            if not is_hdr:
                ambiguities.append(
                    {
                        "page": page.number,
                        "table": table_loc,
                        "reason": "missing_or_ambiguous_native_table_header",
                        "headers": header_texts,
                    }
                )
                continue
            raw_tables.append(
                {
                    "table_id": table_loc,
                    "kind": hdr_kind,
                    "start_page": page.number,
                    "pages": {page.number},
                    "is_multipage": False,
                    "provenance": provenance,
                    "header_cells": [
                        {
                            "text": c["text"],
                            "evidence_id": c["evidence_id"],
                            "line_locator": None,
                            "box": c["box"],
                        }
                        for c in grid[0]
                    ],
                    "rows": [
                        {
                            "page": page.number,
                            "line_locator": None,
                            "wrapped_continuation": False,
                            "cells": [
                                {
                                    "text": c["text"],
                                    "evidence_id": c["evidence_id"],
                                    "extra_evidence_ids": [],
                                    "line_locator": None,
                                    "box": c["box"],
                                }
                                for c in row
                            ],
                        }
                        for row in grid[1:]
                    ],
                }
            )

    # 2. Collect delimited pipe tables across pages (handling wrapped descriptions + multi-page continuations).
    delim_tables, delim_ambig = _collect_delimited_tables_across_pages(scoped_entries, pages_with_native_tables)
    raw_tables.extend(delim_tables)
    ambiguities.extend(delim_ambig)

    service_rows: list[dict[str, Any]] = []
    summary_candidates: list[dict[str, Any]] = []
    multipage_count = 0
    wrapped_count = 0
    total_rows_separated = 0

    for tbl in raw_tables:
        base_out["tables_audited"] += 1
        if tbl["is_multipage"]:
            multipage_count += 1

        hdr_cells = tbl["header_cells"]
        if tbl["kind"] == "document_summary":
            # Two-column summary table: Document Role | Amount
            _, _, hdr_currency = _extract_header_role_and_currency(hdr_cells[1]["text"])
            for r_idx, row in enumerate(tbl["rows"], 1):
                lbl = row["cells"][0]["text"].strip()
                val_cell = row["cells"][1]
                role_info = EXTENDED_FINANCIAL_ROLES.get(_norm_ws(lbl))
                if role_info is None or not val_cell["evidence_id"] or not row["cells"][0]["evidence_id"]:
                    ambiguities.append(
                        {
                            "page": row["page"],
                            "table": tbl["table_id"],
                            "row": r_idx,
                            "reason": "unmapped_summary_role_or_missing_evidence",
                            "label": lbl,
                        }
                    )
                    continue
                role_id, canonical_field = role_info
                if canonical_field and observation_type(route.category, canonical_field) is None:
                    canonical_field = None
                allow_neg = canonical_field in SIGNED_CANONICAL_TARGETS if canonical_field else role_id in {"adjustment", "deduction"}
                parsed = parse_strict_money_cell(
                    val_cell["text"],
                    header_currency=hdr_currency,
                    document_currency=doc_currency,
                    allow_negative=allow_neg,
                )
                eids = list(
                    dict.fromkeys(
                        eid
                        for eid in (
                            val_cell["evidence_id"],
                            row["cells"][0]["evidence_id"],
                            hdr_cells[1]["evidence_id"] if parsed["value"] and parsed["value"]["currency_status"] == "inherited_document" and hdr_currency else None,
                        )
                        if eid
                    )
                )
                summary_candidates.append(
                    {
                        "scope": "document_summary",
                        "table_id": tbl["table_id"],
                        "provenance": tbl["provenance"],
                        "page": row["page"],
                        "row": r_idx,
                        "row_label": lbl,
                        "role": role_id,
                        "canonical_field": canonical_field,
                        "status": parsed["status"],
                        "value": parsed["value"],
                        "raw_text": val_cell["text"],
                        "evidence_ids": eids,
                        "has_ocr_disagreement": bool(row["line_locator"] and row["line_locator"] in ocr_disagreement_locators),
                        "ambiguity_reason": None if parsed["status"] == "observed" else parsed["reason"],
                    }
                )
            continue

        # Service table: validate column headers strictly (NEVER guess by column position!).
        col_mappings: list[tuple[int, str, str | None, str | None, str, str | None]] = []
        seen_roles: set[str] = set()
        header_invalid_reason: str | None = None

        for col_idx, hcell in enumerate(hdr_cells[1:], 1):
            role_id, canonical_field, hdr_currency = _extract_header_role_and_currency(hcell["text"])
            if role_id is None:
                header_invalid_reason = f"unmapped_or_ambiguous_column_header:{hcell['text']}"
                break
            if role_id in seen_roles:
                header_invalid_reason = f"duplicate_role_header:{role_id}"
                break
            seen_roles.add(role_id)
            col_mappings.append((col_idx, role_id, canonical_field, hdr_currency, hcell["text"], hcell["evidence_id"]))

        if header_invalid_reason is not None or not col_mappings:
            ambiguities.append(
                {
                    "page": tbl["start_page"],
                    "table": tbl["table_id"],
                    "reason": header_invalid_reason or "no_mapped_financial_columns",
                    "headers": [c["text"] for c in hdr_cells],
                }
            )
            continue

        row_seq = 0
        for row in tbl["rows"]:
            desc_cell = row["cells"][0]
            desc_text = desc_cell["text"].strip()
            if not desc_text:
                ambiguities.append(
                    {
                        "page": row["page"],
                        "table": tbl["table_id"],
                        "reason": "missing_service_row_description",
                    }
                )
                continue

            has_line_disagreement = bool(row["line_locator"] and row["line_locator"] in ocr_disagreement_locators)

            # Separate embedded total/summary rows cleanly from service line items!
            if _TOTAL_ROW_RE.match(desc_text):
                total_rows_separated += 1
                for col_idx, role_id, canonical_field, hdr_currency, col_hdr, col_eid in col_mappings:
                    cell = row["cells"][col_idx]
                    if not cell["text"].strip():
                        continue
                    allow_neg = canonical_field in SIGNED_CANONICAL_TARGETS if canonical_field else role_id in {"adjustment", "deduction"}
                    parsed = parse_strict_money_cell(
                        cell["text"],
                        header_currency=hdr_currency,
                        document_currency=doc_currency,
                        allow_negative=allow_neg,
                    )
                    summary_field = canonical_field if (canonical_field and observation_type(route.category, canonical_field) is not None) else None
                    eids = list(
                        dict.fromkeys(
                            eid
                            for eid in (
                                cell["evidence_id"],
                                col_eid if parsed["value"] and parsed["value"]["currency_status"] == "inherited_document" and hdr_currency else None,
                            )
                            if eid
                        )
                    )
                    summary_candidates.append(
                        {
                            "scope": "table_total_row",
                            "table_id": tbl["table_id"],
                            "provenance": tbl["provenance"],
                            "page": row["page"],
                            "row_label": desc_text,
                            "column_header": col_hdr,
                            "role": role_id,
                            "canonical_field": summary_field,
                            "status": parsed["status"],
                            "value": parsed["value"],
                            "raw_text": cell["text"],
                            "evidence_ids": eids,
                            "has_ocr_disagreement": has_line_disagreement,
                            "ambiguity_reason": None if parsed["status"] == "observed" else parsed["reason"],
                        }
                    )
                continue

            row_seq += 1
            if row["wrapped_continuation"]:
                wrapped_count += 1

            desc_eids = list(dict.fromkeys(eid for eid in [desc_cell["evidence_id"], *desc_cell["extra_evidence_ids"]] if eid))
            primary_desc = desc_cell.get("primary_text", desc_text)
            parsed_cells: dict[str, dict[str, Any]] = {}
            for col_idx, role_id, canonical_field, hdr_currency, col_hdr, col_eid in col_mappings:
                cell = row["cells"][col_idx]
                # Restrict canonical row target to fields actually supported on the routed category's line_item schema.
                row_target: str | None = None
                if route.category == "explanation_of_benefits":
                    if canonical_field in EOB_ROW_MONEY_FIELDS or canonical_field in EOB_ROW_SIGNED_LIST_FIELDS:
                        row_target = canonical_field
                elif route.category == "medical_invoice":
                    if (
                        canonical_field in INVOICE_ROW_MONEY_FIELDS
                        or canonical_field in INVOICE_ROW_SIGNED_FIELDS
                        or canonical_field in INVOICE_ROW_EXTRA_FIELDS
                    ):
                        row_target = canonical_field
                    elif role_id == "billed_amount":
                        # On a medical invoice line-item table, 'Billed Amount' / 'Charges' maps to line_amount only if no separate line_amount column exists.
                        if not any(m[2] == "line_amount" for m in col_mappings):
                            row_target = "line_amount"

                if row_target == "billing_code":
                    val_s = cell["text"].strip()
                    if not val_s:
                        continue
                    if _CLEAN_IDENTIFIER_RE.fullmatch(val_s) and not _CORRUPTION_GLYPH_RE.search(val_s):
                        parsed_cells["billing_code"] = {
                            "role": role_id,
                            "canonical_field": "billing_code",
                            "status": "observed",
                            "value": {"value": val_s},
                            "raw_text": val_s,
                            "evidence_ids": [cell["evidence_id"]] if cell["evidence_id"] else [],
                            "column_header": col_hdr,
                            "column_index": col_idx,
                            "has_ocr_disagreement": has_line_disagreement,
                            "ambiguity_reason": None,
                        }
                    else:
                        parsed_cells["billing_code"] = {
                            "role": role_id,
                            "canonical_field": "billing_code",
                            "status": "unreadable",
                            "value": None,
                            "raw_text": val_s,
                            "evidence_ids": [cell["evidence_id"]] if cell["evidence_id"] else [],
                            "column_header": col_hdr,
                            "column_index": col_idx,
                            "has_ocr_disagreement": has_line_disagreement,
                            "ambiguity_reason": "corrupted_billing_code",
                        }
                    continue

                if row_target == "quantity":
                    val_s = cell["text"].strip()
                    if not val_s:
                        continue
                    qm = _QUANTITY_RE.fullmatch(val_s)
                    if qm:
                        qval: dict[str, Any] = {"value": qm.group("num")}
                        if qm.group("unit"):
                            qval["unit"] = qm.group("unit")
                        parsed_cells["quantity"] = {
                            "role": role_id,
                            "canonical_field": "quantity",
                            "status": "observed",
                            "value": qval,
                            "raw_text": val_s,
                            "evidence_ids": [cell["evidence_id"]] if cell["evidence_id"] else [],
                            "column_header": col_hdr,
                            "column_index": col_idx,
                            "has_ocr_disagreement": has_line_disagreement,
                            "ambiguity_reason": None,
                        }
                    else:
                        parsed_cells["quantity"] = {
                            "role": role_id,
                            "canonical_field": "quantity",
                            "status": "unreadable",
                            "value": None,
                            "raw_text": val_s,
                            "evidence_ids": [cell["evidence_id"]] if cell["evidence_id"] else [],
                            "column_header": col_hdr,
                            "column_index": col_idx,
                            "has_ocr_disagreement": has_line_disagreement,
                            "ambiguity_reason": "unreadable_quantity",
                        }
                    continue

                allow_neg = (row_target in SIGNED_CANONICAL_TARGETS) or (role_id in {"adjustment", "deduction", "discount"})
                parsed = parse_strict_money_cell(
                    cell["text"],
                    header_currency=hdr_currency,
                    document_currency=doc_currency,
                    allow_negative=allow_neg,
                )
                cell_eids = list(
                    dict.fromkeys(
                        eid
                        for eid in (
                            cell["evidence_id"],
                            col_eid if parsed["value"] and parsed["value"]["currency_status"] == "inherited_document" and hdr_currency else None,
                        )
                        if eid
                    )
                )
                cell_key = row_target or role_id
                parsed_cells[cell_key] = {
                    "role": role_id,
                    "canonical_field": row_target,
                    "status": parsed["status"],
                    "value": parsed["value"],
                    "raw_text": cell["text"],
                    "evidence_ids": cell_eids,
                    "column_header": col_hdr,
                    "column_index": col_idx,
                    "has_ocr_disagreement": has_line_disagreement,
                    "ambiguity_reason": None if parsed["status"] == "observed" else parsed["reason"],
                }
                if parsed["status"] == "ambiguous":
                    ambiguities.append(
                        {
                            "page": row["page"],
                            "table": tbl["table_id"],
                            "row": row_seq,
                            "column": col_idx,
                            "role": role_id,
                            "reason": parsed["reason"],
                            "raw_text": cell["text"],
                        }
                    )

            service_rows.append(
                {
                    "table_id": tbl["table_id"],
                    "provenance": tbl["provenance"],
                    "page": row["page"],
                    "row_index": row_seq,
                    "description": desc_text,
                    "description_primary": primary_desc,
                    "description_norm": _norm_ws(desc_text),
                    "description_evidence_ids": desc_eids,
                    "wrapped_continuation": row["wrapped_continuation"],
                    "is_multipage_table": tbl["is_multipage"],
                    "has_ocr_disagreement": has_line_disagreement,
                    "duplicate_description": False,
                    "cells": parsed_cells,
                }
            )

    # 3. Also detect structured invoice key-value line items ("Item N: ... | Code: ... | Line Total: ...").
    if route.category == "medical_invoice" and not service_rows:
        kv_rows, kv_ambig = _extract_structured_invoice_line_items(
            scoped_entries,
            document_currency=doc_currency,
            ocr_disagreement_locators=ocr_disagreement_locators,
        )
        service_rows.extend(kv_rows)
        ambiguities.extend(kv_ambig)

    # 4. Mark duplicate service row descriptions cleanly (never silently merge duplicates).
    desc_counts = Counter(r["description_norm"] for r in service_rows)
    dup_count = 0
    for r in service_rows:
        if desc_counts[r["description_norm"]] > 1:
            r["duplicate_description"] = True
            dup_count += 1
            ambiguities.append(
                {
                    "page": r["page"],
                    "table": r["table_id"],
                    "row": r["row_index"],
                    "description": r["description"],
                    "reason": "duplicate_service_row_description",
                }
            )

    # 5. Detect conflicting summary candidates for the same role.
    summary_by_role: dict[str, set[tuple[Decimal, str | None]]] = defaultdict(set)
    for sc in summary_candidates:
        if sc["status"] == "observed" and sc["value"] is not None:
            summary_by_role[sc["role"]].add(_money_identity(sc["value"]))
    for sc in summary_candidates:
        if sc["status"] == "observed" and len(summary_by_role[sc["role"]]) > 1:
            sc["status"] = "conflicting"
            sc["ambiguity_reason"] = "conflicting_summary_role_values"
            ambiguities.append(
                {
                    "page": sc["page"],
                    "table": sc["table_id"],
                    "role": sc["role"],
                    "reason": "conflicting_summary_role_values",
                }
            )

    base_out.update(
        {
            "service_rows": service_rows,
            "summary_candidates": summary_candidates,
            "ambiguities": ambiguities,
            "multipage_tables_detected": multipage_count,
            "wrapped_rows_detected": wrapped_count,
            "duplicate_service_rows_detected": dup_count,
            "total_rows_separated_from_line_items": total_rows_separated,
        }
    )
    return base_out


def extract_clean_identifier_candidates(
    extraction: ExtractionResult,
    route: SchemaRouteDecision,
    catalogue: EvidenceCatalogue,
) -> dict[str, Any]:
    """Extract uniquely identifiable, uncorrupted, zero-OCR-disagreement source-supported identifiers.

    Reuses Phase 9.4F LABEL_PATHS semantics while adding strict corruption & multi-pass OCR disagreement guards.
    """
    if not route.eligible:
        return {"candidates": {}, "rejected_candidates": [], "conflicts": []}

    ocr_disagreement_locators = _extract_ocr_disagreement_locators(extraction, route.page_range)
    raw_by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejected: list[dict[str, Any]] = []

    for span in catalogue.entries:
        if (
            span.document_id != str(route.document_id)
            or span.source_sha256 != route.source_sha256
            or span.logical_group_index != route.logical_group_index
            or not (route.page_range[0] <= span.page_number <= route.page_range[1])
        ):
            continue
        for segment in span.source_text.split("|"):
            label, sep, raw_val = segment.partition(":")
            if not sep:
                continue
            key = _norm_ws(label)
            paths = IDENTIFIER_LABEL_PATHS.get(key)
            if not paths:
                continue
            valid_targets = []
            for p in paths:
                ft = observation_type(route.category, p)
                if ft is not None and IdentifierValue in get_args(ft.model_fields["value"].annotation):
                    valid_targets.append((p, ft))
            if len(valid_targets) != 1:
                continue
            target_path, field_type = valid_targets[0]
            literal = raw_val.strip()

            # Guard 1: explicit illegibility or OCR corruption in the value or span segment.
            has_corr, triggers = source_span_has_corrupted_or_unreadable_evidence(literal)
            if (
                not literal
                or has_corr
                or _EXPLICIT_ILLEGIBLE_SOURCE_RE.search(literal)
                or _CORRUPTION_GLYPH_RE.search(literal)
                or not _CLEAN_IDENTIFIER_RE.fullmatch(literal)
            ):
                rejected.append(
                    {
                        "path": target_path,
                        "label": label.strip(),
                        "raw_value": literal,
                        "evidence_id": span.evidence_id,
                        "reason": "corrupted_or_non_clean_identifier",
                        "triggers": triggers,
                    }
                )
                continue

            # Guard 2: multi-pass OCR disagreement on this exact line locator -> DO NOT treat as clean override!
            if span.line_locator and span.line_locator in ocr_disagreement_locators:
                rejected.append(
                    {
                        "path": target_path,
                        "label": label.strip(),
                        "raw_value": literal,
                        "evidence_id": span.evidence_id,
                        "line_locator": span.line_locator,
                        "reason": "multi_pass_ocr_disagreement_on_line",
                    }
                )
                continue

            try:
                validated = field_type.model_validate(
                    {
                        "status": "observed",
                        "value": {"value": literal},
                        "evidence": [span.to_canonical_evidence_dict()],
                    }
                )
            except ValidationError:
                continue

            raw_by_path[target_path].append(
                {
                    "path": target_path,
                    "label": label.strip(),
                    "literal": literal,
                    "evidence_id": span.evidence_id,
                    "line_locator": span.line_locator,
                    "source_text": span.source_text,
                    "observation": {
                        "status": "observed",
                        "value": validated.model_dump(mode="json", exclude_none=True)["value"],
                        "evidence": [span.evidence_id],
                    },
                }
            )

    clean_candidates: dict[str, dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []
    for path, items in sorted(raw_by_path.items()):
        distinct = sorted({item["literal"] for item in items})
        if len(distinct) > 1:
            conflicts.append(
                {
                    "path": path,
                    "conflicting_values": distinct,
                    "evidence_ids": [item["evidence_id"] for item in items],
                    "reason": "conflicting_source_identifiers_for_role",
                }
            )
            continue
        merged_eids = list(dict.fromkeys(item["evidence_id"] for item in items))[:10]
        entry = deepcopy(items[0])
        entry["evidence_ids"] = merged_eids
        entry["observation"]["evidence"] = merged_eids
        clean_candidates[path] = entry

    return {
        "candidates": clean_candidates,
        "rejected_candidates": rejected,
        "conflicts": conflicts,
    }


def _get_nested(payload: dict[str, Any], path: str) -> Any:
    cur: Any = payload
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _set_nested(payload: dict[str, Any], path: str, value: Any) -> None:
    cur = payload
    keys = path.split(".")
    for key in keys[:-1]:
        cur = cur.setdefault(key, {})
    cur[keys[-1]] = value


def check_semantic_completeness(
    payload_dict: dict[str, Any],
    *,
    route: SchemaRouteDecision,
    financial_extraction: dict[str, Any],
    identifier_extraction: dict[str, Any],
) -> dict[str, Any]:
    """Compare independently observable deterministic structure with LLM payload (zero gold access).

    Detects:
      - empty_line_items_with_observable_rows
      - missing_observable_rows
      - duplicate_rows (in LLM output or source)
      - incorrect_row_associations (LLM row carries monetary amounts matching a different source row)
      - missing_material_financial_fields
      - clean_identifiers_marked_unreadable (or omitted when cleanly labeled)
      - llm_deterministic_value_conflicts
    """
    issues: dict[str, list[dict[str, Any]]] = {
        "empty_line_items_with_observable_rows": [],
        "missing_observable_rows": [],
        "duplicate_rows": [],
        "incorrect_row_associations": [],
        "missing_material_financial_fields": [],
        "clean_identifiers_marked_unreadable": [],
        "llm_deterministic_value_conflicts": [],
    }

    service_rows = financial_extraction.get("service_rows", [])
    has_line_items_schema = route.category in {"explanation_of_benefits", "medical_invoice"}

    if has_line_items_schema and service_rows:
        llm_items = payload_dict.get("line_items") if isinstance(payload_dict.get("line_items"), list) else []

        if len(llm_items) == 0:
            issues["empty_line_items_with_observable_rows"].append(
                {
                    "observable_row_count": len(service_rows),
                    "observable_descriptions": [r["description"] for r in service_rows],
                }
            )

        # Check duplicate LLM rows by normalized description.
        llm_desc_counts: Counter[str] = Counter()
        llm_by_desc: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for idx, item in enumerate(llm_items):
            if not isinstance(item, dict):
                continue
            desc_fld = item.get("description")
            desc_val = desc_fld.get("value") if isinstance(desc_fld, dict) else None
            dnorm = _norm_ws(desc_val) if isinstance(desc_val, str) else ""
            if dnorm:
                llm_desc_counts[dnorm] += 1
                llm_by_desc[dnorm].append((idx, item))

        for dnorm, cnt in llm_desc_counts.items():
            if cnt > 1:
                src_cnt = sum(1 for r in service_rows if r["description_norm"] == dnorm)
                if cnt != src_cnt:
                    issues["duplicate_rows"].append(
                        {
                            "origin": "llm_line_items",
                            "description_norm": dnorm,
                            "llm_count": cnt,
                            "source_count": src_cnt,
                        }
                    )

        for r in service_rows:
            if r["duplicate_description"]:
                issues["duplicate_rows"].append(
                    {
                        "origin": "source_table",
                        "description": r["description"],
                        "table_id": r["table_id"],
                        "row_index": r["row_index"],
                    }
                )

        # Build lookup of observed monetary values per source row to detect swapped row associations.
        source_row_money_sigs: list[tuple[dict[str, Any], dict[str, tuple[Decimal, str | None]]]] = []
        for r in service_rows:
            sig: dict[str, tuple[Decimal, str | None]] = {}
            for cname, cdata in r["cells"].items():
                cf = cdata.get("canonical_field")
                if cf and cdata["status"] == "observed" and isinstance(cdata["value"], dict) and "amount" in cdata["value"]:
                    sig[cf] = _money_identity(cdata["value"])
            source_row_money_sigs.append((r, sig))

        # Match each observable source row against LLM line_items.
        for s_idx, (srow, ssig) in enumerate(source_row_money_sigs):
            dnorm = srow["description_norm"]
            matched_llm = llm_by_desc.get(dnorm, [])
            if not matched_llm:
                issues["missing_observable_rows"].append(
                    {
                        "table_id": srow["table_id"],
                        "row_index": srow["row_index"],
                        "description": srow["description"],
                        "observable_fields": [
                            cf for cf, cdata in srow["cells"].items() if cdata["canonical_field"] and cdata["status"] == "observed"
                        ],
                    }
                )
                continue

            if len(matched_llm) == 1 and not srow["duplicate_description"]:
                llm_idx, llm_item = matched_llm[0]
                for cname, cdata in srow["cells"].items():
                    cf = cdata.get("canonical_field")
                    if not cf or cf == "adjustments":
                        continue
                    llm_fld = llm_item.get(cf)
                    llm_status = llm_fld.get("status") if isinstance(llm_fld, dict) else "not_found"
                    llm_val = llm_fld.get("value") if isinstance(llm_fld, dict) else None

                    if cdata["status"] == "observed":
                        if llm_status in ("not_found", None) or llm_fld is None:
                            issues["missing_material_financial_fields"].append(
                                {
                                    "scope": "service_row",
                                    "line_index": llm_idx + 1,
                                    "description": srow["description"],
                                    "field": cf,
                                    "deterministic_value": cdata["value"],
                                    "evidence_ids": cdata["evidence_ids"],
                                }
                            )
                        elif llm_status == "observed" and isinstance(llm_val, dict) and "amount" in llm_val and "amount" in cdata["value"]:
                            llm_id = _money_identity(llm_val)
                            det_id = _money_identity(cdata["value"])
                            if llm_id != det_id:
                                # Check if llm_id matches a DIFFERENT source row's same field -> incorrect row association!
                                other_match = [
                                    other_r["description"]
                                    for other_r, other_sig in source_row_money_sigs
                                    if other_r["description_norm"] != dnorm and other_sig.get(cf) == llm_id
                                ]
                                if other_match:
                                    issues["incorrect_row_associations"].append(
                                        {
                                            "line_index": llm_idx + 1,
                                            "description": srow["description"],
                                            "field": cf,
                                            "llm_value": llm_val,
                                            "expected_row_value": cdata["value"],
                                            "matches_other_row_descriptions": other_match,
                                        }
                                    )
                                else:
                                    issues["llm_deterministic_value_conflicts"].append(
                                        {
                                            "path": f"line_items[{llm_idx}].{cf}",
                                            "llm_value": llm_val,
                                            "deterministic_value": cdata["value"],
                                            "evidence_ids": cdata["evidence_ids"],
                                        }
                                    )

    # Check document-level summary candidates vs LLM payload.
    for sc in financial_extraction.get("summary_candidates", []):
        cf = sc.get("canonical_field")
        if not cf or sc["status"] != "observed" or sc["value"] is None:
            continue
        llm_fld = _get_nested(payload_dict, cf)
        llm_status = llm_fld.get("status") if isinstance(llm_fld, dict) else "not_found"
        llm_val = llm_fld.get("value") if isinstance(llm_fld, dict) else None
        if llm_status in ("not_found", None) or llm_fld is None:
            issues["missing_material_financial_fields"].append(
                {
                    "scope": sc["scope"],
                    "field": cf,
                    "deterministic_value": sc["value"],
                    "evidence_ids": sc["evidence_ids"],
                }
            )
        elif llm_status == "observed" and isinstance(llm_val, dict) and "amount" in llm_val:
            if _money_identity(llm_val) != _money_identity(sc["value"]):
                issues["llm_deterministic_value_conflicts"].append(
                    {
                        "path": cf,
                        "llm_value": llm_val,
                        "deterministic_value": sc["value"],
                        "evidence_ids": sc["evidence_ids"],
                    }
                )

    # Check clean source-supported identifiers marked unreadable or conflicting in LLM payload.
    for path, cand in identifier_extraction.get("candidates", {}).items():
        llm_fld = _get_nested(payload_dict, path)
        llm_status = llm_fld.get("status") if isinstance(llm_fld, dict) else "not_found"
        llm_val = llm_fld.get("value") if isinstance(llm_fld, dict) else None
        if llm_status == "unreadable":
            issues["clean_identifiers_marked_unreadable"].append(
                {
                    "path": path,
                    "llm_status": llm_status,
                    "deterministic_literal": cand["literal"],
                    "evidence_ids": cand["evidence_ids"],
                }
            )
        elif llm_status == "observed" and isinstance(llm_val, dict):
            if llm_val.get("value") != cand["literal"]:
                issues["llm_deterministic_value_conflicts"].append(
                    {
                        "path": path,
                        "llm_value": llm_val,
                        "deterministic_value": cand["observation"]["value"],
                        "evidence_ids": cand["evidence_ids"],
                    }
                )

    total_issues = sum(len(v) for v in issues.values())
    return {
        "completeness_passed": total_issues == 0,
        "total_completeness_issues": total_issues,
        "issues": issues,
    }


def _build_line_item_dict_from_source_row(
    row: dict[str, Any],
    *,
    category: str,
    line_index: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a schema-compliant compact-evidence line_item dict from a deterministic service row.

    Returns (item_dict, recovered_fields_provenance, unresolved_fields_provenance).
    """
    item: dict[str, Any] = {
        "line_index": line_index,
        "description": {
            "status": "observed",
            "value": row["description"],
            "evidence": list(row["description_evidence_ids"]),
        },
    }
    recovered: list[dict[str, Any]] = [
        {
            "path": f"line_items[{line_index - 1}].description",
            "origin": "deterministic_financial_table_row_recovery",
            "table_id": row["table_id"],
            "source_row_index": row["row_index"],
            "value": row["description"],
            "evidence_ids": list(row["description_evidence_ids"]),
            "provenance": row["provenance"],
        }
    ]
    unresolved: list[dict[str, Any]] = []

    for cell_key, cell in row["cells"].items():
        cf = cell.get("canonical_field")
        if not cf:
            continue
        if cf == "adjustments" and category == "explanation_of_benefits":
            if cell["status"] == "observed" and cell["value"] is not None:
                item.setdefault("adjustments", []).append(
                    {
                        "status": "observed",
                        "value": deepcopy(cell["value"]),
                        "evidence": list(cell["evidence_ids"]),
                    }
                )
                recovered.append(
                    {
                        "path": f"line_items[{line_index - 1}].adjustments[0]",
                        "origin": "deterministic_financial_table_cell_recovery",
                        "table_id": row["table_id"],
                        "column_header": cell.get("column_header"),
                        "role": cell["role"],
                        "value": deepcopy(cell["value"]),
                        "evidence_ids": list(cell["evidence_ids"]),
                    }
                )
            elif cell["status"] == "unreadable":
                item.setdefault("adjustments", []).append(
                    {
                        "status": "unreadable",
                        "value": None,
                        "evidence": list(cell["evidence_ids"]),
                        "uncertainty_note": "OCR-corrupted or illegible adjustment cell preserved as unreadable.",
                    }
                )
                unresolved.append(
                    {
                        "path": f"line_items[{line_index - 1}].adjustments[0]",
                        "status": "unreadable",
                        "raw_text": cell["raw_text"],
                        "reason": cell["ambiguity_reason"],
                        "evidence_ids": list(cell["evidence_ids"]),
                    }
                )
            continue

        if cell["status"] == "observed" and cell["value"] is not None:
            item[cf] = {
                "status": "observed",
                "value": deepcopy(cell["value"]),
                "evidence": list(cell["evidence_ids"]),
            }
            recovered.append(
                {
                    "path": f"line_items[{line_index - 1}].{cf}",
                    "origin": "deterministic_financial_table_cell_recovery",
                    "table_id": row["table_id"],
                    "column_header": cell.get("column_header"),
                    "role": cell["role"],
                    "value": deepcopy(cell["value"]),
                    "evidence_ids": list(cell["evidence_ids"]),
                }
            )
        elif cell["status"] == "unreadable":
            item[cf] = {
                "status": "unreadable",
                "value": None,
                "evidence": list(cell["evidence_ids"]),
                "uncertainty_note": "OCR-corrupted or illegible table cell preserved as unreadable without digit inference.",
            }
            unresolved.append(
                {
                    "path": f"line_items[{line_index - 1}].{cf}",
                    "status": "unreadable",
                    "raw_text": cell["raw_text"],
                    "reason": cell["ambiguity_reason"],
                    "evidence_ids": list(cell["evidence_ids"]),
                }
            )
        elif cell["status"] == "ambiguous":
            item[cf] = {
                "status": "ambiguous",
                "value": None,
                "evidence": list(cell["evidence_ids"]),
                "uncertainty_note": f"Ambiguous table cell ({cell['ambiguity_reason']}); preserved for human review.",
            }
            unresolved.append(
                {
                    "path": f"line_items[{line_index - 1}].{cf}",
                    "status": "ambiguous",
                    "raw_text": cell["raw_text"],
                    "reason": cell["ambiguity_reason"],
                    "evidence_ids": list(cell["evidence_ids"]),
                }
            )

    return item, recovered, unresolved


@dataclass
class HybridMergeAudit:
    policy_version: str = HYBRID_FINANCIAL_POLICY_VERSION
    validation_config_version: str = ""
    partial_recovery_enabled: bool = False
    raw_json_sha256: str = ""
    repaired_json_sha256: str | None = None
    merged_json_sha256: str | None = None
    original_schema_valid: bool = False
    original_review_status: str = ""
    final_schema_valid: bool = False
    final_review_status: str = ""
    promoted_rejected_to_validated: bool = False  # MUST ALWAYS BE FALSE
    structural_repair_applied: bool = False
    partial_recovery_applied: bool = False
    hybrid_merge_applied: bool = False
    line_items_recovered_count: int = 0
    identifiers_recovered_count: int = 0
    deterministically_extracted_fields: list[dict[str, Any]] = field(default_factory=list)
    partial_recovered_fields: list[dict[str, Any]] = field(default_factory=list)
    unresolved_fields: list[dict[str, Any]] = field(default_factory=list)
    semantic_completeness_before: dict[str, Any] = field(default_factory=dict)
    semantic_completeness_after: dict[str, Any] = field(default_factory=dict)
    financial_extraction_summary: dict[str, Any] = field(default_factory=dict)
    identifier_extraction_summary: dict[str, Any] = field(default_factory=dict)
    merge_decisions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_hybrid_financial_merge(
    raw_payload_text: str,
    *,
    extraction: ExtractionResult,
    classification: DocumentClassificationResult,
    route: SchemaRouteDecision,
    catalogue: EvidenceCatalogue | None = None,
    model_metadata: ModelExecutionMetadata | None = None,
    validation_config: ValidationConfig | None = None,
    enable_structural_repair: bool = False,
    enable_partial_recovery: bool = False,
) -> tuple[StructuredExtractionEnvelope | None, StructuredValidationResult, HybridMergeAudit]:
    """Run the versioned Phase 9.4R evidence-grounded hybrid extraction, completeness check, and merge pipeline.

    Strict invariants:
      - Original raw LLM output is never mutated.
      - Strict mode (enable_partial_recovery=False) and separate partial-recovery contract (enable_partial_recovery=True)
        are kept completely distinct.
      - Never silently overwrites conflicting observed LLM values.
      - Never promotes previously rejected documents directly to 'validated'.
      - Always revalidates the complete merged payload through unmodified strict Pydantic schema & validator.
    """
    cfg = validation_config or ValidationConfig.for_hybrid_financial_safety()
    cat = catalogue or build_evidence_catalogue(extraction, route)

    audit = HybridMergeAudit(
        validation_config_version=cfg.validation_config_version,
        partial_recovery_enabled=enable_partial_recovery,
        raw_json_sha256=_sha256_text(raw_payload_text),
    )

    # 1. Deterministic table + clean identifier extraction (runs purely on runtime source evidence).
    fin_ext = extract_financial_tables_and_candidates(extraction, route, cat)
    id_ext = extract_clean_identifier_candidates(extraction, route, cat)
    audit.financial_extraction_summary = {
        "applicable_financial_category": fin_ext["applicable_financial_category"],
        "tables_audited": fin_ext["tables_audited"],
        "service_rows_detected": len(fin_ext["service_rows"]),
        "summary_candidates_detected": len(fin_ext["summary_candidates"]),
        "ambiguities_count": len(fin_ext["ambiguities"]),
        "multipage_tables_detected": fin_ext["multipage_tables_detected"],
        "wrapped_rows_detected": fin_ext["wrapped_rows_detected"],
        "duplicate_service_rows_detected": fin_ext["duplicate_service_rows_detected"],
        "total_rows_separated_from_line_items": fin_ext["total_rows_separated_from_line_items"],
    }
    audit.identifier_extraction_summary = {
        "clean_candidates_count": len(id_ext["candidates"]),
        "rejected_candidates_count": len(id_ext["rejected_candidates"]),
        "conflicts_count": len(id_ext["conflicts"]),
    }

    # 2. Parse raw LLM JSON strictly.
    parsed_raw, parse_err = _strict_parse_json(raw_payload_text, cfg.max_payload_bytes)
    if parse_err is not None or not isinstance(parsed_raw, dict):
        env_orig, res_orig = validate_structured_payload(
            raw_payload_text,
            extraction=extraction,
            classification=classification,
            route=route,
            model_metadata=model_metadata,
            config=cfg,
        )
        audit.original_schema_valid = False
        audit.original_review_status = res_orig.review_status
        audit.final_schema_valid = False
        audit.final_review_status = res_orig.review_status
        audit.merge_decisions.append({"decision": "raw_json_parse_failed", "error": parse_err})
        return env_orig, res_orig, audit

    # 3. Optional lossless structural repair (Phase 9.4P, separate provenance).
    working_compact = deepcopy(parsed_raw)
    if enable_structural_repair:
        repaired_dict, repair_audit = apply_authorized_structural_repair(raw_payload_text, max_payload_bytes=cfg.max_payload_bytes)
        if repaired_dict is not None and repair_audit.repair_applied:
            working_compact = repaired_dict
            audit.structural_repair_applied = True
            audit.repaired_json_sha256 = repair_audit.repaired_json_sha256
            audit.merge_decisions.append({"decision": "lossless_structural_repair_applied", "operations": repair_audit.operations})

    # 4. Resolve compact evidence IDs & run baseline strict validation under cfg (e.g. v4.2.0).
    resolved_orig, cite_errors_orig = resolve_compact_evidence_in_canonical_payload(working_compact, cat)
    if cite_errors_orig:
        env_orig, res_orig = validate_structured_payload(
            resolved_orig,
            extraction=extraction,
            classification=classification,
            route=route,
            model_metadata=model_metadata,
            config=cfg,
        )
        audit.original_schema_valid = False
        audit.original_review_status = "rejected"
        audit.final_schema_valid = False
        audit.final_review_status = "rejected"
        audit.merge_decisions.append({"decision": "unresolved_compact_citations_preserved_as_rejected", "errors": cite_errors_orig})
        return None, res_orig, audit

    env_orig, res_orig = validate_structured_payload(
        resolved_orig,
        extraction=extraction,
        classification=classification,
        route=route,
        model_metadata=model_metadata,
        config=cfg,
    )
    schema_errors_orig = [i for i in res_orig.issues if i.layer in ("json_parse", "category_schema") and i.severity == "error"]
    audit.original_schema_valid = len(schema_errors_orig) == 0
    audit.original_review_status = res_orig.review_status

    # Record semantic completeness BEFORE hybrid merge.
    comp_before = check_semantic_completeness(
        working_compact,
        route=route,
        financial_extraction=fin_ext,
        identifier_extraction=id_ext,
    )
    audit.semantic_completeness_before = comp_before

    # 5. Handle originally rejected payloads strictly.
    working_resolved = deepcopy(resolved_orig)
    active_env = env_orig
    active_res = res_orig
    came_from_rejected = res_orig.review_status == "rejected"

    if came_from_rejected:
        if not enable_partial_recovery:
            audit.final_schema_valid = audit.original_schema_valid
            audit.final_review_status = "rejected"
            audit.semantic_completeness_after = comp_before
            audit.merge_decisions.append({"decision": "strict_mode_preserves_original_rejection"})
            return env_orig, res_orig, audit

        # Separate partial-recovery contract (Phase 9.4P): ONLY quarantines OCR-corrupted unsupported spans.
        pr_env, pr_res, pr_audit = apply_evidence_grounded_partial_recovery(
            working_resolved,
            res_orig,
            extraction=extraction,
            classification=classification,
            route=route,
            model_metadata=model_metadata,
            config=cfg,
        )
        if not pr_audit.recovery_applied or pr_env is None:
            audit.final_schema_valid = audit.original_schema_valid
            audit.final_review_status = res_orig.review_status
            audit.semantic_completeness_after = comp_before
            audit.merge_decisions.append(
                {
                    "decision": "partial_recovery_refused",
                    "reason": pr_audit.recovery_rejected_reason,
                }
            )
            return env_orig, res_orig, audit

        audit.partial_recovery_applied = True
        audit.partial_recovered_fields = deepcopy(pr_audit.quarantined_fields)
        active_env = pr_env
        active_res = pr_res
        # Update working_compact to reflect quarantined fields (still preserving compact evidence IDs where present).
        for qf in pr_audit.quarantined_fields:
            from app.services.claim_intelligence.postprocess_repair_phase9_4p import _get_by_validation_path

            found, fld_ref = _get_by_validation_path(working_compact, qf["field_path"])
            if found and isinstance(fld_ref, dict):
                fld_ref["status"] = "unreadable"
                fld_ref["value"] = None
                fld_ref["uncertainty_note"] = (
                    "Unsupported observed value quarantined; cited source span contains OCR-corrupted or unreadable evidence."
                )

    # 6. Apply narrowly scoped, evidence-grounded deterministic merge on non-rejected working draft.
    merged_compact = deepcopy(working_compact)
    needs_review = came_from_rejected or (active_res.review_status == "review_required")
    det_fields: list[dict[str, Any]] = []
    unresolved_fields: list[dict[str, Any]] = []

    # Propagate any detected row-association errors, duplicates, or value conflicts to review floor (NEVER silently overwrite!).
    for inc in comp_before["issues"]["incorrect_row_associations"]:
        needs_review = True
        unresolved_fields.append({"type": "incorrect_row_association", **inc})
        audit.merge_decisions.append({"decision": "incorrect_row_association_retained_for_review", **inc})
    for dup in comp_before["issues"]["duplicate_rows"]:
        needs_review = True
        unresolved_fields.append({"type": "duplicate_row", **dup})
        audit.merge_decisions.append({"decision": "duplicate_row_flagged_for_review", **dup})
    for conf in comp_before["issues"]["llm_deterministic_value_conflicts"]:
        needs_review = True
        unresolved_fields.append({"type": "llm_deterministic_conflict", **conf})
        audit.merge_decisions.append({"decision": "conflicting_observed_value_not_overwritten", **conf})
    for id_conf in id_ext["conflicts"]:
        needs_review = True
        unresolved_fields.append({"type": "conflicting_source_identifier", **id_conf})

    # 6A. Recover missing observable financial line items (and missing cells on matched unambiguous rows).
    service_rows = fin_ext.get("service_rows", [])
    if route.category in {"explanation_of_benefits", "medical_invoice"} and service_rows:
        llm_items = merged_compact.get("line_items")
        if not isinstance(llm_items, list):
            llm_items = []
            merged_compact["line_items"] = llm_items

        initial_llm_empty = len(llm_items) == 0
        existing_by_desc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in llm_items:
            if isinstance(item, dict):
                d = item.get("description", {}).get("value") if isinstance(item.get("description"), dict) else None
                if isinstance(d, str) and _norm_ws(d):
                    existing_by_desc[_norm_ws(d)].append(item)

        next_line_idx = max((int(it.get("line_index", 0)) for it in llm_items if isinstance(it, dict) and isinstance(it.get("line_index"), int)), default=0) + 1

        for srow in service_rows:
            dnorm = srow["description_norm"]
            matched = [] if initial_llm_empty else existing_by_desc.get(dnorm, [])

            if len(matched) == 0:
                # Only append missing row if description is non-duplicate OR llm_items started completely empty (clean sequential recovery).
                if srow["duplicate_description"] and not initial_llm_empty:
                    needs_review = True
                    unresolved_fields.append(
                        {
                            "type": "ambiguous_duplicate_source_row_not_merged",
                            "description": srow["description"],
                            "table_id": srow["table_id"],
                        }
                    )
                    continue
                new_item, rec_flds, unres_flds = _build_line_item_dict_from_source_row(
                    srow,
                    category=route.category,
                    line_index=next_line_idx,
                )
                llm_items.append(new_item)
                if not initial_llm_empty:
                    existing_by_desc[dnorm].append(new_item)
                next_line_idx += 1
                audit.line_items_recovered_count += 1
                det_fields.extend(rec_flds)
                unresolved_fields.extend(unres_flds)
                if unres_flds or srow["has_ocr_disagreement"] or srow["duplicate_description"]:
                    needs_review = True
                audit.merge_decisions.append(
                    {
                        "decision": "recovered_missing_observable_line_item",
                        "description": srow["description"],
                        "table_id": srow["table_id"],
                        "observed_fields_recovered": len(rec_flds),
                        "unresolved_cells_preserved": len(unres_flds),
                    }
                )
            elif len(matched) == 1 and not srow["duplicate_description"]:
                # Fill ONLY missing ('not_found') cells on an unambiguously matched row; NEVER overwrite conflicting observed values.
                target_item = matched[0]
                item_idx = llm_items.index(target_item)
                for cell_key, cell in srow["cells"].items():
                    cf = cell.get("canonical_field")
                    if not cf or cf == "adjustments":
                        continue
                    cur_fld = target_item.get(cf)
                    cur_status = cur_fld.get("status") if isinstance(cur_fld, dict) else "not_found"
                    if cur_status in ("not_found", None) or cur_fld is None:
                        if cell["status"] == "observed" and cell["value"] is not None and not cell["has_ocr_disagreement"]:
                            target_item[cf] = {
                                "status": "observed",
                                "value": deepcopy(cell["value"]),
                                "evidence": list(cell["evidence_ids"]),
                            }
                            det_fields.append(
                                {
                                    "path": f"line_items[{item_idx}].{cf}",
                                    "origin": "deterministic_financial_table_cell_recovery",
                                    "table_id": srow["table_id"],
                                    "column_header": cell.get("column_header"),
                                    "role": cell["role"],
                                    "value": deepcopy(cell["value"]),
                                    "evidence_ids": list(cell["evidence_ids"]),
                                }
                            )
                            audit.merge_decisions.append(
                                {
                                    "decision": "recovered_missing_row_cell",
                                    "path": f"line_items[{item_idx}].{cf}",
                                    "value": deepcopy(cell["value"]),
                                }
                            )

    # 6B. Recover clean, uncorrupted, zero-OCR-disagreement source-supported identifiers erroneously marked unreadable.
    for path, cand in sorted(id_ext.get("candidates", {}).items()):
        cur_fld = _get_nested(merged_compact, path)
        cur_status = cur_fld.get("status") if isinstance(cur_fld, dict) else "not_found"
        if cur_status == "unreadable":
            _set_nested(merged_compact, path, deepcopy(cand["observation"]))
            audit.identifiers_recovered_count += 1
            det_fields.append(
                {
                    "path": path,
                    "origin": "deterministic_clean_identifier_recovery",
                    "previous_status": cur_status,
                    "label": cand["label"],
                    "value": cand["observation"]["value"],
                    "evidence_ids": list(cand["evidence_ids"]),
                    "ocr_disagreement_on_line": False,
                }
            )
            audit.merge_decisions.append(
                {
                    "decision": "recovered_clean_identifier_marked_unreadable",
                    "path": path,
                    "literal": cand["literal"],
                    "evidence_ids": list(cand["evidence_ids"]),
                }
            )

    # 7. If any deterministic merge changes were made, resolve & strictly revalidate the COMPLETE merged payload.
    hybrid_changed = len(det_fields) > 0
    audit.deterministically_extracted_fields = det_fields
    audit.unresolved_fields = unresolved_fields
    audit.hybrid_merge_applied = hybrid_changed

    if hybrid_changed:
        resolved_merged, cite_errors_merged = resolve_compact_evidence_in_canonical_payload(merged_compact, cat)
        if cite_errors_merged:
            audit.merge_decisions.append({"decision": "hybrid_merge_aborted_unresolvable_citation", "errors": cite_errors_merged})
            audit.final_schema_valid = audit.original_schema_valid
            audit.final_review_status = active_res.review_status
            audit.semantic_completeness_after = comp_before
            return active_env, active_res, audit

        merged_env, merged_res = validate_structured_payload(
            resolved_merged,
            extraction=extraction,
            classification=classification,
            route=route,
            model_metadata=model_metadata,
            config=cfg,
        )
        if merged_env is None or merged_res.review_status == "rejected":
            # Never bypass strict validation: if merge fails strict validation, keep rejected / active state safely.
            audit.merge_decisions.append(
                {
                    "decision": "hybrid_merge_failed_strict_revalidation",
                    "revalidation_status": merged_res.review_status,
                    "issues": [i.rule_id for i in merged_res.issues if i.severity == "error"],
                }
            )
            audit.final_schema_valid = False
            audit.final_review_status = "rejected"
            audit.semantic_completeness_after = comp_before
            return None, merged_res, audit

        active_env = merged_env
        active_res = merged_res
        audit.merged_json_sha256 = _sha256_text(_canonical_json(merged_compact))

    # 8. Enforce strict disposition floor: NEVER promote rejected -> validated, NEVER downgrade review_required -> validated!
    if active_res.review_status == "validated" and (came_from_rejected or needs_review):
        active_res = active_res.model_copy(
            update={
                "review_status": "review_required",
            }
        )

    # Hard assertion: rejected documents are NEVER promoted directly to validated.
    if came_from_rejected and active_res.review_status == "validated":
        raise RuntimeError("Invariant violation: previously rejected document cannot be promoted to validated.")

    audit.final_schema_valid = active_env is not None
    audit.final_review_status = active_res.review_status
    audit.promoted_rejected_to_validated = False
    audit.semantic_completeness_after = check_semantic_completeness(
        merged_compact,
        route=route,
        financial_extraction=fin_ext,
        identifier_extraction=id_ext,
    )
    return active_env, active_res, audit
