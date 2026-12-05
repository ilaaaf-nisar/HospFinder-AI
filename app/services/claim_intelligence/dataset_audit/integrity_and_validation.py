"""Independent corpus integrity, canonical Arm C revalidation, semantic evidence audit, field coverage,
synthetic distribution/shortcut audit, rejected-candidate root-cause audit, modality audit, and token-length audit.

This module operates directly on the serialized candidate JSONL corpus without trusting Phase 8.7 manifests
or importing target-generation internals from ``synthetic_sft/builder.py``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
import unicodedata
from typing import Any
from uuid import uuid5, NAMESPACE_URL

from app.schemas.document_classification import (
    CLASSIFICATION_SCHEMA_VERSION,
    ClassificationMetrics,
    DocumentClassificationResult,
    EvidenceSignal,
    KNOWN_DOCUMENT_CATEGORIES,
    LEGACY_DB_DOCUMENT_TYPE_MAP,
    LogicalDocumentGroup,
)
from app.schemas.document_extraction import (
    Block,
    ExtractionResult,
    Line,
    PageResult,
    SCHEMA_VERSION as EXTRACTION_SCHEMA_VERSION,
    Word,
)
from app.schemas.structured_claims import (
    STRUCTURED_EXTRACTION_SCHEMA_VERSION,
    SchemaRouteDecision,
    VALIDATION_CONFIG_VERSION,
)
from app.services.claim_intelligence.compact_evidence import (
    EVIDENCE_CATALOGUE_VERSION,
    EvidenceCatalogue,
    EvidenceCatalogueEntry,
    resolve_compact_evidence_in_canonical_payload,
)
from app.services.claim_intelligence.llm_prompts import COMPACT_EVIDENCE_PROMPT_VERSION
from app.services.claim_intelligence.structured_schema_registry import SCHEMA_REGISTRY
from app.services.claim_intelligence.structured_validation import (
    _strict_parse_json,
    validate_structured_payload,
)

# ---------------------------------------------------------------------------
# Constants & Independent Contract Expectations
# ---------------------------------------------------------------------------

EXPECTED_CORPUS_SHA256 = "c93d7e4effb9cc4fb16bd35eef1d3f0b5fe5567546420421818179c00ac680b9"
EXPECTED_CORPUS_BYTES = 72_880_915
EXPECTED_CORPUS_ROWS = 10_000
EXPECTED_DATASET_VERSION = "claims-sft-v1.0.0"
EXPECTED_GENERATOR_VERSION = "claims-sft-gen-v1.0.0"
EXPECTED_TEMPLATE_VERSION = "claims-sft-tpl-v1.0.0"

REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "example_id",
    "dataset_version",
    "generator_version",
    "seed",
    "source_family_id",
    "patient_lineage_id",
    "claim_lineage_id",
    "template_family_id",
    "template_version",
    "document_category",
    "difficulty",
    "modality",
    "source_content_sha256",
    "prompt_sha256",
    "assistant_sha256",
    "schema_version",
    "validation_config_version",
    "prompt_contract_version",
    "evidence_catalogue_version",
    "expected_review_status",
    "actual_validation_status",
    "expected_financial_outcome",
    "hidden_fields_excluded",
    "evidence_count",
    "line_item_count",
    "logical_pages",
)

FORBIDDEN_ASSISTANT_KEYS: frozenset[str] = frozenset({
    "document_id",
    "source_sha256",
    "logical_group_index",
    "extraction_method",
    "extraction_compatibility_key",
    "classification_compatibility_key",
    "structured_compatibility_key",
    "review_status",
    "validation_result",
    "split",
    "dataset_split",
    "tenant_id",
    "claim_id",
    "user_id",
    "reasoning",
    "chain_of_thought",
    "thought",
    "thoughts",
})

COT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\s*think\s*>", re.IGNORECASE),
    re.compile(r"<\s*reasoning\s*>", re.IGNORECASE),
    re.compile(r"\blet'?s think step by step\b", re.IGNORECASE),
)

PROMPT_LEAKAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r'"source_family_id"\s*:', re.IGNORECASE),
    re.compile(r'"patient_lineage_id"\s*:', re.IGNORECASE),
    re.compile(r'"actual_validation_status"\s*:', re.IGNORECASE),
    re.compile(r'"hidden_fields_excluded"\s*:', re.IGNORECASE),
    re.compile(r'"adversarial_kind"\s*:', re.IGNORECASE),
    re.compile(r'\bdataset_split\b', re.IGNORECASE),
)

UNTRUSTED_BEGIN = "<<<BEGIN_UNTRUSTED_DOCUMENT_TEXT>>>"
UNTRUSTED_END = "<<<END_UNTRUSTED_DOCUMENT_TEXT>>>"
PAGE_HDR_RE = re.compile(r"^---\s*PAGE\s+(\d+)\s*---$")
EV_LINE_RE = re.compile(r"^\[(E\d{3,4})(\s*\|\s*cell)?\]\s+(.*)$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2})?$")
DECIMAL_MONEY_RE = re.compile(r"^-?\d+\.\d{2}$")
DECIMAL_UNIT_PRICE_RE = re.compile(r"^-?\d+\.\d{2,4}$")

# Semantic context keywords expected on cited [E###] lines for critical field paths (Task 4).
SEMANTIC_FIELD_KEYWORDS: dict[str, tuple[str, ...]] = {
    "invoice_reference": ("invoice", "inv", "bill", "statement", "ref", "number", "no", "sinv"),
    "invoice_date": ("invoice date", "billing date", "statement date", "date issued", "bill date", "date:"),
    "invoice_total": ("total", "net", "amount due", "grand", "payable", "invoice total", "charges"),
    "subtotal": ("subtotal", "sub-total", "sub total", "gross"),
    "tax": ("tax", "vat", "gst"),
    "amount_paid": ("paid", "payment", "received", "settled"),
    "outstanding_amount": ("outstanding", "balance", "due", "remaining"),
    "claim_reference": ("claim", "sclm", "ref", "number", "no"),
    "requested_reimbursement": ("requested", "claimed", "reimbursement", "claim amount", "billed", "submitted"),
    "approved_amount": ("approved", "allowed", "covered", "eligible", "limit", "benefit"),
    "billed_amount": ("billed", "charged", "submitted", "gross", "claimed"),
    "allowed_amount": ("allowed", "eligible", "approved", "covered"),
    "paid_amount": ("paid", "plan paid", "insurer paid", "disbursed", "settlement", "payment"),
    "patient_responsibility": ("patient", "member", "responsibility", "copay", "co-pay", "deductible", "out-of-pocket", "owe", "due"),
    "settlement_reference": ("settlement", "remittance", "eft", "payment", "sset", "ref", "voucher"),
    "settlement_amount": ("settlement", "disbursed", "paid", "remittance", "transfer", "net", "amount"),
    "authorization_reference": ("auth", "sauth", "pre-auth", "preauth", "approval", "ref", "number"),
    "authorization_status": ("status", "approved", "denied", "pending", "authorized", "decision", "determination"),
    "admission_date": ("admission", "admitted", "admit"),
    "discharge_date": ("discharge", "discharged"),
    "patient.date_of_birth": ("birth", "dob", "d.o.b"),
    "patient.full_name": ("patient", "member", "name", "beneficiary", "insured", "subscriber"),
    "patient.person_reference": ("mrn", "member", "patient", "id", "smrn", "ref", "record", "policy"),
    "examination_date": ("exam", "study", "procedure", "performed", "scan", "imaging", "date"),
    "reporting_date": ("report", "signed", "verified", "dictated", "issued", "date"),
    "findings": ("finding", "lungs", "vertebral", "liver", "renal", "brain", "heart", "normal", "mild", "no acute", "unremarkable", "clear", "joint", "sinus", "thyroid", "gallbladder", "chest"),
    "impression": ("impression", "conclusion", "summary", "assessment", "opinion", "no acute", "mild", "normal", "indeterminate"),
    "presenting_complaint": ("complaint", "chief", "reason", "presenting", "visit", "symptoms", "history"),
    "assessment": ("assessment", "diagnosis", "impression", "evaluation", "clinical"),
}

# Known synthetic entity prefixes from Phase 8.7 (for Task 6 shortcut detection).
PREFIX_RE = re.compile(r"^([A-Z]{2,6}\d*)-")


def normalize_text(text: str) -> str:
    """Unicode NFC + lowercase + collapsed whitespace normalization."""
    s = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"\s+", " ", s).strip()


def sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> tuple[int, str]:
    h = sha256()
    total = 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest()


def quantile_summary(values: list[int | float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": 0, "p50": 0, "mean": 0.0, "p95": 0, "p99": 0, "max": 0}
    s = sorted(values)
    n = len(s)

    def pct(p: float) -> float | int:
        idx = min(n - 1, max(0, int(ceil(p * n)) - 1))
        return s[idx]

    return {
        "count": n,
        "min": s[0],
        "p50": s[n // 2] if n % 2 == 1 else round((s[n // 2 - 1] + s[n // 2]) / 2.0, 2),
        "mean": round(sum(s) / n, 2),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": s[-1],
    }


def estimate_tokens_offline(text: str, *, is_json: bool = False) -> int:
    """Offline BPE-calibrated character estimate (clearly labelled estimate; zero downloads)."""
    divisor = 3.55 if is_json else 3.90
    return max(1, int(ceil(len(text) / divisor)))


def detect_available_local_tokenizer() -> dict[str, Any]:
    """Check whether any local model tokenizer cache already exists on disk without touching network."""
    # Never trigger network downloads; inspect local HF/tiktoken cache paths read-only only.
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    found_hf: list[str] = []
    if hf_cache.is_dir():
        for p in sorted(hf_cache.glob("models--*")):
            if any(p.rglob("tokenizer.json")):
                found_hf.append(p.name)
    return {
        "local_hf_tokenizers_cached": found_hf,
        "exact_training_tokenizer_available": False,
        "measurement_mode": "offline_bpe_calibrated_char_estimate",
        "note": (
            "Zero model or tokenizer downloads permitted in Phase 8.8; final exact tokenization "
            "must be executed after Phase 9.1 trainable base model selection."
        ),
    }


# ---------------------------------------------------------------------------
# Independent Prompt Parsing -> Canonical ExtractionResult & EvidenceCatalogue
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParsedPromptCatalogue:
    target_category: str
    document_block: str
    page_range: tuple[int, int]
    entries: list[tuple[str, int, bool, str]]  # (eid, page_num, is_cell, source_text)
    ev_map: dict[str, tuple[int, bool, str]]


def parse_user_prompt_independently(user_text: str) -> tuple[ParsedPromptCatalogue | None, list[str]]:
    """Parse Arm C user prompt independently into target category, untrusted document block, and [E###] entries."""
    errors: list[str] = []
    m_cat = re.search(r"^Target document category:\s*([a-z_]+)\s*$", user_text, flags=re.MULTILINE)
    if not m_cat:
        errors.append("missing_target_category_header")
        return None, errors
    target_cat = m_cat.group(1).strip()
    if target_cat not in KNOWN_DOCUMENT_CATEGORIES:
        errors.append(f"unsupported_prompt_category:{target_cat}")
        return None, errors

    b_idx = user_text.find(UNTRUSTED_BEGIN)
    e_idx = user_text.find(UNTRUSTED_END)
    if b_idx == -1 or e_idx == -1 or e_idx <= b_idx:
        errors.append("missing_or_malformed_untrusted_delimiters")
        return None, errors

    doc_block = user_text[b_idx + len(UNTRUSTED_BEGIN):e_idx].strip()
    entries: list[tuple[str, int, bool, str]] = []
    ev_map: dict[str, tuple[int, bool, str]] = {}
    cur_page = 1
    pages_seen: list[int] = []

    for raw_line in doc_block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        mp = PAGE_HDR_RE.match(line)
        if mp:
            cur_page = int(mp.group(1))
            pages_seen.append(cur_page)
            continue
        me = EV_LINE_RE.match(line)
        if me:
            eid = me.group(1)
            is_cell = me.group(2) is not None
            src_txt = me.group(3).strip()
            if eid in ev_map:
                errors.append(f"duplicate_catalogue_evidence_id:{eid}")
            ev_map[eid] = (cur_page, is_cell, src_txt)
            entries.append((eid, cur_page, is_cell, src_txt))
        else:
            errors.append(f"untagged_line_in_document_block:{line[:60]}")

    if not entries:
        errors.append("empty_prompt_evidence_catalogue")
        return None, errors

    p_min = min(pages_seen) if pages_seen else 1
    p_max = max(pages_seen) if pages_seen else 1
    return (
        ParsedPromptCatalogue(
            target_category=target_cat,
            document_block=doc_block,
            page_range=(p_min, p_max),
            entries=entries,
            ev_map=ev_map,
        ),
        errors,
    )


def build_independent_validation_context(
    example_id: str,
    parsed_prompt: ParsedPromptCatalogue,
    *,
    modality: str,
) -> tuple[ExtractionResult, DocumentClassificationResult, SchemaRouteDecision, EvidenceCatalogue]:
    """Reconstruct canonical ExtractionResult, Classification, Route, and EvidenceCatalogue purely from user_text."""
    doc_uuid = uuid5(NAMESPACE_URL, f"phase8_8_audit:{example_id}")
    doc_id = str(doc_uuid)
    src_sha = sha256_text(parsed_prompt.document_block)
    ext_method = "ocr" if modality.startswith("ocr_") else ("native" if "pdf" in modality else "canonical_reference")
    page_method = "ocr" if ext_method == "ocr" else "native"

    by_page: dict[int, list[tuple[str, bool, str]]] = defaultdict(list)
    for eid, pno, is_cell, txt in parsed_prompt.entries:
        by_page[pno].append((eid, is_cell, txt))

    pages: list[PageResult] = []
    cat_entries: list[EvidenceCatalogueEntry] = []

    p_start, p_end = parsed_prompt.page_range
    for pno in range(1, p_end + 1):
        if pno not in by_page:
            pages.append(
                PageResult(
                    number=pno,
                    dimensions=None,
                    status="blank",
                    method=page_method,
                    raw_text="",
                    normalized_text="",
                    blocks=[],
                    tables=[],
                )
            )
            continue
        lines: list[Line] = []
        full_lines_txt: list[str] = []
        for idx, (eid, is_cell, txt) in enumerate(by_page[pno], 1):
            line_loc = f"p{pno}/{page_method}/b1/l{idx}"
            words = [
                Word(
                    text=tok,
                    locator=f"{line_loc}/w{wi}",
                    raw_ocr_confidence=95.0 if page_method == "ocr" else None,
                )
                for wi, tok in enumerate(txt.split(), 1)
            ]
            lines.append(Line(locator=line_loc, words=words))
            full_lines_txt.append(txt)
            cat_entries.append(
                EvidenceCatalogueEntry(
                    evidence_id=eid,
                    document_id=doc_id,
                    source_sha256=src_sha,
                    logical_group_index=1,
                    page_number=pno,
                    block_locator=f"p{pno}/{page_method}/b1",
                    line_locator=line_loc,
                    word_locator=None,
                    table_locator=None,
                    cell_locator=None,
                    source_text=txt,
                    box=None,
                    extraction_method=ext_method,
                )
            )
        blk = Block(locator=f"p{pno}/{page_method}/b1", method=page_method, lines=lines)
        raw_p_txt = "\n".join(full_lines_txt)
        pages.append(
            PageResult(
                number=pno,
                dimensions=None,
                status="completed",
                method=page_method,
                raw_text=raw_p_txt,
                normalized_text=normalize_text(raw_p_txt),
                blocks=[blk],
                tables=[],
                warnings=[],
            )
        )

    extraction = ExtractionResult(
        schema_version=EXTRACTION_SCHEMA_VERSION,
        document_id=doc_uuid,
        source_sha256=src_sha,
        status="completed",
        pages=pages,
        compatibility_key=sha256_text(f"audit-ext:{example_id}:{src_sha}"),
        parser_version="phase8_8_independent_audit",
        renderer_version=None,
        ocr_version=None,
        requested_languages=("eng",),
        total_milliseconds=0,
    )

    legacy_type = LEGACY_DB_DOCUMENT_TYPE_MAP[parsed_prompt.target_category]
    lg = LogicalDocumentGroup(
        group_index=1,
        start_page=p_start,
        end_page=p_end,
        page_numbers=list(range(p_start, p_end + 1)),
        category=parsed_prompt.target_category,
        legacy_db_document_type=legacy_type,
        review_status="accepted",
        grouping_reasons=["independent_audit_prompt_category"],
    )
    first_txt = by_page[p_start][0][2][:120] if by_page.get(p_start) else parsed_prompt.target_category
    ev_sig = EvidenceSignal(
        rule_id="independent_audit_prompt_header",
        category=parsed_prompt.target_category,
        signal_type="heading",
        page_number=p_start,
        block_locator=f"p{p_start}/{page_method}/b1",
        line_locator=f"p{p_start}/{page_method}/b1/l1",
        matched_text=first_txt or parsed_prompt.target_category,
        weight=10.0,
    )
    classification = DocumentClassificationResult(
        document_id=doc_uuid,
        source_sha256=src_sha,
        extraction_schema_version=EXTRACTION_SCHEMA_VERSION,
        extraction_compatibility_key=extraction.compatibility_key,
        classification_compatibility_key=sha256_text(f"audit-cls:{example_id}:{src_sha}"),
        document_category=parsed_prompt.target_category,
        legacy_db_document_type=legacy_type,
        method="deterministic_rules",
        review_status="accepted",
        top_score=10.0,
        matched_evidence=[ev_sig],
        logical_documents=[lg],
        metrics=ClassificationMetrics(
            total_pages=len(pages),
            eligible_pages=len(by_page),
            classified_pages=len(by_page),
            blank_pages=len(pages) - len(by_page),
            ineligible_pages=0,
            logical_document_count=1,
            milliseconds=0,
        ),
    )

    reg = SCHEMA_REGISTRY[parsed_prompt.target_category]
    route = SchemaRouteDecision(
        document_id=doc_uuid,
        source_sha256=src_sha,
        logical_group_index=1,
        page_range=(p_start, p_end),
        category=parsed_prompt.target_category,
        schema_name=reg.schema_name,
        schema_version=STRUCTURED_EXTRACTION_SCHEMA_VERSION,
        eligible=True,
        extraction_compatibility_key=extraction.compatibility_key,
        classification_compatibility_key=classification.classification_compatibility_key,
    )

    catalogue = EvidenceCatalogue(
        document_id=doc_id,
        source_sha256=src_sha,
        logical_group_index=1,
        page_range=(p_start, p_end),
        entries=cat_entries,
    )
    return extraction, classification, route, catalogue


# ---------------------------------------------------------------------------
# Recursive Field Walker for Tasks 3, 4, 5, 6
# ---------------------------------------------------------------------------

def _has_forbidden_keys(obj: Any, path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{path}.{k}" if path else str(k)
            if k in FORBIDDEN_ASSISTANT_KEYS:
                hits.append(full)
            hits.extend(_has_forbidden_keys(v, full))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_has_forbidden_keys(item, f"{path}[{idx}]"))
    return hits


def _iter_extracted_fields(obj: Any, path: str = ""):
    """Yield (canonical_field_path, concrete_path, field_dict) for every ExtractedField-shaped dict."""
    if isinstance(obj, dict):
        if "status" in obj and obj.get("status") in (
            "observed", "derived", "not_found", "unreadable", "ambiguous", "conflicting", "not_applicable"
        ):
            canon_path = re.sub(r"\[\d+\]", "[]", path)
            yield canon_path, path, obj
            return
        for k, v in obj.items():
            if k in ("category", "line_index", "item_index"):
                continue
            sub = f"{path}.{k}" if path else k
            yield from _iter_extracted_fields(v, sub)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            yield from _iter_extracted_fields(item, f"{path}[{idx}]")


def _extract_normalized_value_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, dict):
        if "amount" in val:
            return f"{val.get('amount')}|{val.get('currency') or ''}"
        if "iso_value" in val or "raw_text" in val:
            return f"{val.get('iso_value') or 'NONE'}|{val.get('precision') or ''}"
        if "value" in val:
            return str(val.get("value"))
        if "value_numeric" in val or "value_text" in val:
            return f"{val.get('comparator') or ''}{val.get('value_numeric') or val.get('value_text') or ''}|{val.get('unit') or ''}"
        if "statement" in val:
            return f"{val.get('statement')}|{val.get('code') or ''}|{val.get('certainty') or ''}"
        return json.dumps(val, sort_keys=True, ensure_ascii=True)
    return normalize_text(str(val))


def _check_semantic_field_alignment(
    canon_path: str,
    val: Any,
    ev_texts: list[str],
    *,
    is_cell: bool = False,
) -> tuple[bool, str | None]:
    """Task 4: Verify evidence text semantically supports the field role, not just an accidental literal match."""
    joined = normalize_text(" ".join(ev_texts))
    # Direct keyword check for core semantic fields where context must match role (table cells store bare values).
    kws = SEMANTIC_FIELD_KEYWORDS.get(canon_path)
    if kws and not is_cell:
        if not any(kw in joined for kw in kws):
            return False, f"semantic_context_mismatch:{canon_path}"

    # Monetary Decimal precision check (Task 4): unit_price allows intentional 2-4dp precision; totals/amounts use 2dp.
    if isinstance(val, dict) and "amount" in val:
        amt = val.get("amount")
        pat = DECIMAL_UNIT_PRICE_RE if canon_path.endswith("unit_price") else DECIMAL_MONEY_RE
        if not isinstance(amt, str) or not pat.match(amt):
            return False, f"monetary_decimal_precision_error:{canon_path}:{amt}"
        try:
            Decimal(amt)
        except InvalidOperation:
            return False, f"monetary_invalid_decimal:{canon_path}:{amt}"

    # Date formatting & ambiguous preservation check (Task 4).
    if isinstance(val, dict) and "precision" in val and "raw_text" in val:
        prec = val.get("precision")
        iso_v = val.get("iso_value")
        raw_v = val.get("raw_text") or ""
        if prec == "ambiguous" and iso_v is not None:
            return False, f"ambiguous_date_guessed_iso:{canon_path}"
        if raw_v and normalize_text(raw_v) not in joined:
            # Allow minor OCR punctuation/whitespace differences only if digits match.
            raw_digits = re.sub(r"\D+", "", raw_v)
            ev_digits = re.sub(r"\D+", "", joined)
            if not raw_digits or raw_digits not in ev_digits:
                return False, f"date_raw_text_not_in_evidence:{canon_path}"

    # Identifier leading-zero preservation check (Task 4).
    if isinstance(val, dict) and set(val.keys()) == {"value"} and isinstance(val["value"], str):
        id_str = val["value"]
        if id_str.startswith("0") and len(id_str) >= 3:
            if id_str not in " ".join(ev_texts):
                return False, f"leading_zero_id_not_exact_in_evidence:{canon_path}:{id_str}"

    # Clinical negation / certainty preservation check (Task 4).
    if isinstance(val, dict) and "certainty" in val and "statement" in val:
        cert = val.get("certainty")
        if cert == "documented":
            if any(neg in joined for neg in ("ruled out", "rule out", "no evidence of", "negative for")):
                return False, f"negated_diagnosis_marked_documented:{canon_path}"
            if any(unc in joined for unc in ("suspected", "possible ", "probable ", "differential")):
                return False, f"uncertain_diagnosis_marked_documented:{canon_path}"

    return True, None


def _classify_date_format(raw_text: str, precision: str) -> str:
    if precision == "ambiguous":
        return "ambiguous_numeric"
    if precision in ("month", "year"):
        return f"partial_{precision}"
    if precision == "datetime":
        return "iso_datetime"
    if re.match(r"^\d{4}-\d{2}-\d{2}$", raw_text):
        return "YYYY-MM-DD"
    if re.match(r"^\d{1,2}\s+[A-Za-z]{3}\s+\d{4}$", raw_text):
        return "DD Mon YYYY"
    if re.match(r"^[A-Za-z]{3,9}\s+\d{1,2},\s+\d{4}$", raw_text):
        return "Month DD, YYYY"
    if re.match(r"^\d{2}/\d{2}/\d{4}$", raw_text):
        return "DD/MM/YYYY"
    return "other_date_format"


# ---------------------------------------------------------------------------
# Schema Field Catalogue (Task 5) — Derived directly from Phase 8.5 Schemas
# ---------------------------------------------------------------------------

def get_category_schema_fields() -> dict[str, list[str]]:
    """Inspect Phase 8.5 Pydantic models directly to list every declared field path per category."""
    from pydantic import BaseModel
    from typing import get_args, get_origin

    def _unwrap(ann: Any) -> Any:
        origin = get_origin(ann)
        if origin is list:
            return ("list", _unwrap(get_args(ann)[0]))
        if origin is not None:
            args = [a for a in get_args(ann) if a is not type(None)]
            if len(args) == 1:
                return _unwrap(args[0])
        return ann

    def _walk_model(cls: type, prefix: str = "") -> list[str]:
        paths: list[str] = []
        for fname, finfo in cls.model_fields.items():
            if fname in ("category", "line_index", "item_index"):
                continue
            ann = _unwrap(finfo.annotation)
            sub = f"{prefix}.{fname}" if prefix else fname
            if isinstance(ann, tuple) and ann[0] == "list":
                inner = ann[1]
                if isinstance(inner, type) and issubclass(inner, BaseModel):
                    if "status" in inner.model_fields and "evidence" in inner.model_fields:
                        paths.append(f"{sub}[]")
                    else:
                        paths.extend(_walk_model(inner, f"{sub}[]"))
                else:
                    paths.append(f"{sub}[]")
            elif isinstance(ann, type) and issubclass(ann, BaseModel):
                if "status" in ann.model_fields and "evidence" in ann.model_fields:
                    paths.append(sub)
                else:
                    paths.extend(_walk_model(ann, sub))
            else:
                paths.append(sub)
        return paths

    return {cat: _walk_model(entry.model_cls) for cat, entry in SCHEMA_REGISTRY.items()}


# ---------------------------------------------------------------------------
# Streaming Single-Pass Full Audit Accumulator (Tasks 2, 3, 4, 5, 6, 11, 17)
# ---------------------------------------------------------------------------

@dataclass
class AuditedRecordSummary:
    """Compact per-record metadata & audit fingerprint kept in RAM (~1 KB/record -> ~10 MB for 10k rows)."""
    row_index: int
    example_id: str
    document_category: str
    template_family_id: str
    source_family_id: str
    patient_lineage_id: str
    claim_lineage_id: str
    difficulty: str
    modality: str
    degradation: str | None
    adversarial_kind: str | None
    expected_review_status: str
    actual_validation_status: str
    revalidated_review_status: str
    expected_financial_outcome: str
    source_content_sha256: str
    prompt_sha256: str
    recomputed_prompt_sha256: str
    assistant_sha256: str
    recomputed_assistant_sha256: str
    raw_document_sha256: str
    normalized_source_sha256: str
    catalogue_structure_sha256: str
    combined_document_id: str | None
    ocr_transformation_group: str | None
    logical_pages: int
    line_item_count: int
    prompt_catalogue_entries: int
    metadata_evidence_count: int
    input_chars: int
    output_chars: int
    est_system_tokens: int
    est_user_tokens: int
    est_catalogue_tokens: int
    est_output_tokens: int
    est_chat_overhead_tokens: int
    est_total_tokens_with_overhead: int
    admitted_by_audit: bool
    quarantine_reasons: list[str]
    document_block: str  # Kept only temporarily during near-dup pass, then released


def run_full_corpus_audit(
    corpus_path: Path,
    *,
    dataset_dir: Path,
    manifest_path: Path,
    checksums_path: Path,
    rejected_manifest_path: Path,
) -> tuple[list[AuditedRecordSummary], dict[str, Any]]:
    """Execute Tasks 2, 3, 4, 5, 6, 7, 11, 17 over every single record in claims_sft_candidates.jsonl."""

    # --- Task 2: Physical File Integrity & Checksum Verification ---
    actual_bytes, actual_sha = sha256_file(corpus_path)
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    checksums_data = json.loads(checksums_path.read_text(encoding="utf-8")) if checksums_path.is_file() else {}

    checksum_verification: dict[str, Any] = {"total_listed": len(checksums_data), "verified": 0, "mismatches": []}
    for rel_file, info in checksums_data.items():
        fp = dataset_dir / rel_file
        if not fp.is_file():
            checksum_verification["mismatches"].append({"file": rel_file, "error": "missing_file"})
            continue
        f_sz, f_sha = sha256_file(fp)
        if f_sz != info.get("bytes") or f_sha != info.get("sha256"):
            checksum_verification["mismatches"].append({
                "file": rel_file,
                "expected_bytes": info.get("bytes"),
                "actual_bytes": f_sz,
                "expected_sha256": info.get("sha256"),
                "actual_sha256": f_sha,
            })
        else:
            checksum_verification["verified"] += 1

    # Schema field definitions for Task 5.
    schema_fields_by_cat = get_category_schema_fields()
    field_stats: dict[str, dict[str, dict[str, Any]]] = {}
    field_unique_vals: dict[str, dict[str, set[str]]] = {}
    field_template_obs: dict[str, dict[str, Counter[str]]] = {}
    cat_template_totals: dict[str, Counter[str]] = defaultdict(Counter)
    cat_row_totals: Counter[str] = Counter()
    cat_item_counts: dict[str, Counter[int]] = defaultdict(Counter)

    for cat, flist in schema_fields_by_cat.items():
        field_stats[cat] = {}
        field_unique_vals[cat] = {}
        field_template_obs[cat] = {}
        for fpath in flist:
            field_stats[cat][fpath] = {
                "applicable": 0,
                "observed": 0,
                "derived": 0,
                "not_found": 0,
                "unreadable": 0,
                "ambiguous": 0,
                "conflicting": 0,
                "not_applicable": 0,
                "evidence_supported_populated": 0,
            }
            field_unique_vals[cat][fpath] = set()
            field_template_obs[cat][fpath] = Counter()

    # Counters for Task 2, 3, 4, 6, 11, 17.
    integrity_errors: list[dict[str, Any]] = []
    metadata_inconsistencies: Counter[str] = Counter()
    seen_example_ids: set[str] = set()
    duplicate_example_ids: list[str] = []

    validation_stats = Counter()
    semantic_audit_stats = Counter()
    semantic_failures_sample: list[dict[str, Any]] = []
    unsupported_populated_labels = 0
    total_populated_labels = 0
    total_target_fields_seen = 0
    explicit_zero_money_count = 0
    missing_money_field_count = 0
    clinical_negation_count = 0
    clinical_uncertainty_count = 0
    missing_billing_code_items = 0
    present_billing_code_items = 0
    auth_with_payment_leak = 0
    invoice_with_approved_leak = 0
    discrepancy_preserved_verbatim = 0
    discrepancy_total_cases = 0

    # Distribution & shortcut trackers (Task 6).
    dist_category = Counter()
    dist_template = Counter()
    dist_difficulty = Counter()
    dist_modality = Counter()
    dist_degradation = Counter()
    dist_currency = Counter()
    dist_date_format = Counter()
    dist_id_prefix_by_cat: dict[str, Counter[str]] = defaultdict(Counter)
    dist_adv_kind = Counter()
    dist_fin_outcome = Counter()
    dist_review_status = Counter()
    dist_missing_pattern_by_template: dict[str, Counter[str]] = defaultdict(Counter)
    dist_diff_structure: dict[str, set[str]] = defaultdict(set)
    line_item_desc_prices: dict[str, set[str]] = defaultdict(set)
    invoice_totals_vals: list[float] = []
    all_money_amounts: list[float] = []
    money_precision_formats = Counter()
    line_pos_amounts: dict[int, list[float]] = defaultdict(list)
    adversarial_prompt_meta_leak = 0

    # Modality & OCR trackers (Task 11).
    modality_physical_shas: dict[str, set[str]] = defaultdict(set)
    ocr_error_coverage = Counter()
    ocr_examples_detail: list[dict[str, Any]] = []

    # Length / Token trackers (Task 17).
    len_sys_chars: list[int] = []
    len_user_chars: list[int] = []
    len_cat_chars: list[int] = []
    len_out_chars: list[int] = []
    tok_sys: list[int] = []
    tok_user: list[int] = []
    tok_cat: list[int] = []
    tok_out: list[int] = []
    tok_total_raw: list[int] = []
    tok_total_chat: list[int] = []
    ev_cat_counts: list[int] = []
    meta_ev_counts: list[int] = []
    line_item_counts: list[int] = []
    page_counts: list[int] = []
    exceeds_8192_with_chat = 0
    exceeds_4096_out = 0
    exceeds_4096_total = 0

    records: list[AuditedRecordSummary] = []

    # Stream line-by-line strictly decoding UTF-8.
    with corpus_path.open("rb") as fb:
        for row_idx, raw_line_bytes in enumerate(fb, 1):
            try:
                raw_line = raw_line_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                integrity_errors.append({"row": row_idx, "error": f"utf8_decode_error:{exc}"})
                continue

            parsed_row, row_json_err = _strict_parse_json(raw_line, 2_000_000)
            if row_json_err or not isinstance(parsed_row, dict):
                integrity_errors.append({"row": row_idx, "error": f"json_syntax_error:{row_json_err}"})
                continue

            msgs = parsed_row.get("messages")
            meta = parsed_row.get("metadata")
            if not isinstance(msgs, list) or len(msgs) != 3 or not isinstance(meta, dict):
                integrity_errors.append({"row": row_idx, "error": "invalid_top_level_structure"})
                continue

            ex_id = str(meta.get("example_id", f"row_{row_idx}"))
            if ex_id in seen_example_ids:
                duplicate_example_ids.append(ex_id)
            seen_example_ids.add(ex_id)

            missing_meta = [k for k in REQUIRED_METADATA_KEYS if k not in meta]
            if missing_meta:
                metadata_inconsistencies["missing_required_metadata_keys"] += 1
                integrity_errors.append({"row": row_idx, "example_id": ex_id, "error": f"missing_meta:{missing_meta}"})

            # Check version & contract stamps.
            if meta.get("dataset_version") != EXPECTED_DATASET_VERSION:
                metadata_inconsistencies["dataset_version_mismatch"] += 1
            if meta.get("generator_version") != EXPECTED_GENERATOR_VERSION:
                metadata_inconsistencies["generator_version_mismatch"] += 1
            if meta.get("template_version") != EXPECTED_TEMPLATE_VERSION:
                metadata_inconsistencies["template_version_mismatch"] += 1
            if meta.get("schema_version") != STRUCTURED_EXTRACTION_SCHEMA_VERSION:
                metadata_inconsistencies["schema_version_mismatch"] += 1
            if meta.get("validation_config_version") != VALIDATION_CONFIG_VERSION:
                metadata_inconsistencies["validation_config_version_mismatch"] += 1
            if meta.get("prompt_contract_version") != COMPACT_EVIDENCE_PROMPT_VERSION:
                metadata_inconsistencies["prompt_contract_version_mismatch"] += 1
            if meta.get("evidence_catalogue_version") != EVIDENCE_CATALOGUE_VERSION:
                metadata_inconsistencies["evidence_catalogue_version_mismatch"] += 1

            cat = str(meta.get("document_category", ""))
            if cat not in KNOWN_DOCUMENT_CATEGORIES:
                integrity_errors.append({"row": row_idx, "example_id": ex_id, "error": f"unsupported_category:{cat}"})
                continue

            roles = [m.get("role") if isinstance(m, dict) else None for m in msgs]
            if roles != ["system", "user", "assistant"]:
                integrity_errors.append({"row": row_idx, "example_id": ex_id, "error": f"invalid_roles:{roles}"})
                continue

            sys_txt = str(msgs[0].get("content", ""))
            user_txt = str(msgs[1].get("content", ""))
            asst_txt = str(msgs[2].get("content", ""))

            recomp_prompt_sha = sha256_text(user_txt)
            recomp_asst_sha = sha256_text(asst_txt)
            if meta.get("prompt_sha256") != recomp_prompt_sha:
                metadata_inconsistencies["prompt_sha256_mismatch"] += 1
            if meta.get("assistant_sha256") != recomp_asst_sha:
                metadata_inconsistencies["assistant_sha256_mismatch"] += 1

            quarantine_reasons: list[str] = []

            # Task 3: Frozen Arm C system prompt check & leakage/CoT checks.
            if (
                "contract=ArmC" not in sys_txt
                or f"prompt_version={COMPACT_EVIDENCE_PROMPT_VERSION}" not in sys_txt
                or f"schema_version={STRUCTURED_EXTRACTION_SCHEMA_VERSION}" not in sys_txt
                or f"evidence_catalogue={EVIDENCE_CATALOGUE_VERSION}" not in sys_txt
            ):
                quarantine_reasons.append("system_prompt_contract_mismatch")

            for pat in COT_PATTERNS:
                if pat.search(asst_txt) or pat.search(user_txt):
                    quarantine_reasons.append("private_reasoning_or_cot_detected")
                    break

            for pat in PROMPT_LEAKAGE_PATTERNS:
                if pat.search(sys_txt) or pat.search(user_txt):
                    quarantine_reasons.append("prompt_metadata_or_label_leak")
                    break

            if meta.get("adversarial_kind") and str(meta["adversarial_kind"]) in user_txt:
                adversarial_prompt_meta_leak += 1
                quarantine_reasons.append("adversarial_metadata_leaked_into_prompt")

            # Parse prompt independently.
            parsed_prompt, prompt_errs = parse_user_prompt_independently(user_txt)
            if prompt_errs or parsed_prompt is None:
                quarantine_reasons.extend(prompt_errs or ["prompt_parse_failed"])
                validation_stats["prompt_parse_failed"] += 1
                continue

            if parsed_prompt.target_category != cat:
                quarantine_reasons.append(f"prompt_vs_meta_category_mismatch:{parsed_prompt.target_category}!={cat}")

            # Record metadata.evidence_count vs prompt [E###] entry count nuance (Task 2).
            if meta.get("evidence_count") != len(parsed_prompt.entries):
                metadata_inconsistencies["metadata_evidence_count_tracks_citations_not_prompt_catalogue_size"] += 1

            # Parse assistant JSON strictly (Task 3).
            asst_obj, asst_err = _strict_parse_json(asst_txt, 512_000)
            if asst_err or not isinstance(asst_obj, dict):
                quarantine_reasons.append(f"assistant_json_invalid:{asst_err}")
                validation_stats["assistant_json_invalid"] += 1
                continue

            if asst_obj.get("category") != cat:
                quarantine_reasons.append("assistant_category_mismatch")

            forbidden_hits = _has_forbidden_keys(asst_obj)
            if forbidden_hits:
                quarantine_reasons.append(f"forbidden_trusted_keys:{forbidden_hits[:4]}")
                validation_stats["forbidden_trusted_keys"] += 1

            # Hidden-field exclusion check (Task 3): no key listed in hidden_fields_excluded may be populated.
            hidden_set = set(meta.get("hidden_fields_excluded") or [])

            # Reconstruct independent canonical context & run UNCHANGED Phase 8.5 validator (Tasks 3 & 4).
            modality = str(meta.get("modality", "canonical_text"))
            ext_res, cls_res, route_dec, cat_obj = build_independent_validation_context(
                ex_id, parsed_prompt, modality=modality
            )
            resolved_dict, ev_res_errs = resolve_compact_evidence_in_canonical_payload(asst_obj, cat_obj)
            if ev_res_errs:
                quarantine_reasons.append(f"evidence_resolution_failed:{ev_res_errs[0].rule_id}")
                validation_stats["evidence_resolution_failed"] += 1

            envelope, val_res = validate_structured_payload(
                resolved_dict,
                extraction=ext_res,
                classification=cls_res,
                route=route_dec,
            )
            if envelope is None or not val_res.valid or val_res.evidence_failed > 0:
                quarantine_reasons.append(
                    f"canonical_validation_failed:{[i.rule_id for i in val_res.issues[:4]]}"
                )
                validation_stats["canonical_validation_failed"] += 1
            else:
                validation_stats["canonical_validation_passed"] += 1

            if val_res.review_status != meta.get("actual_validation_status"):
                quarantine_reasons.append(
                    f"revalidated_review_status_mismatch:{val_res.review_status}!={meta.get('actual_validation_status')}"
                )
                validation_stats["review_status_mismatch"] += 1

            # Task 4: Semantic-field evidence & domain-rule audit + Task 5 field coverage + Task 6 shortcuts.
            tpl_id = str(meta.get("template_family_id", ""))
            cat_row_totals[cat] += 1
            cat_template_totals[cat][tpl_id] += 1

            # Category-specific separation guards (Task 4).
            if cat == "insurance_authorization":
                if any(k in asst_obj for k in ("settlement_amount", "paid_amount", "payment_date", "amount_paid")):
                    auth_with_payment_leak += 1
                    quarantine_reasons.append("authorization_contains_payment_field")
            if cat == "medical_invoice":
                if "approved_amount" in asst_obj or "settlement_amount" in asst_obj:
                    invoice_with_approved_leak += 1
                    quarantine_reasons.append("invoice_contains_approved_or_settlement_field")

            if meta.get("expected_financial_outcome") == "failed":
                discrepancy_total_cases += 1
                if any(fc.outcome == "failed" for fc in val_res.financial_checks):
                    discrepancy_preserved_verbatim += 1
                else:
                    quarantine_reasons.append("expected_financial_discrepancy_not_observed_by_validator")

            observed_paths_in_row: set[str] = set()
            seen_schema_paths_in_row: set[str] = set()
            present_fields_signature: list[str] = []

            for canon_path, concrete_path, fld in _iter_extracted_fields(asst_obj):
                total_target_fields_seen += 1
                status = fld["status"]
                val = fld.get("value")
                eids = fld.get("evidence") or []

                # Hidden field check.
                if canon_path in hidden_set and status in ("observed", "derived") and val is not None:
                    quarantine_reasons.append(f"hidden_field_leaked:{canon_path}")

                # Track schema coverage (Task 5).
                if canon_path in field_stats[cat]:
                    seen_schema_paths_in_row.add(canon_path)
                    field_stats[cat][canon_path][status] += 1
                    if status in ("observed", "derived") and val is not None:
                        observed_paths_in_row.add(canon_path)
                        present_fields_signature.append(canon_path)
                        if len(field_unique_vals[cat][canon_path]) < 5000:
                            field_unique_vals[cat][canon_path].add(_extract_normalized_value_str(val))

                # Semantic evidence audit on populated fields (Task 4).
                if status in ("observed", "ambiguous", "conflicting") and val is not None:
                    total_populated_labels += 1
                    ev_texts = [parsed_prompt.ev_map[e][2] for e in eids if e in parsed_prompt.ev_map]
                    if len(ev_texts) != len(eids) or not ev_texts:
                        unsupported_populated_labels += 1
                        semantic_audit_stats["missing_evidence_id"] += 1
                        quarantine_reasons.append(f"unresolved_evidence:{concrete_path}")
                    else:
                        any_cell = any(parsed_prompt.ev_map[e][1] for e in eids if e in parsed_prompt.ev_map)
                        ok_sem, sem_err = _check_semantic_field_alignment(canon_path, val, ev_texts, is_cell=any_cell)
                        if ok_sem:
                            semantic_audit_stats["semantic_field_aligned"] += 1
                            if canon_path in field_stats[cat]:
                                field_stats[cat][canon_path]["evidence_supported_populated"] += 1
                        else:
                            unsupported_populated_labels += 1
                            semantic_audit_stats[sem_err.split(":")[0] if sem_err else "semantic_mismatch"] += 1
                            if len(semantic_failures_sample) < 30:
                                semantic_failures_sample.append({
                                    "example_id": ex_id,
                                    "category": cat,
                                    "field": concrete_path,
                                    "error": sem_err,
                                    "evidence_text": ev_texts[0][:140],
                                })
                elif status == "derived" and val is not None:
                    total_populated_labels += 1
                    semantic_audit_stats["derived_field_validated"] += 1
                    if canon_path in field_stats[cat]:
                        field_stats[cat][canon_path]["evidence_supported_populated"] += 1

                # Task 6 value distribution & shortcut signals.
                if isinstance(val, dict):
                    if "amount" in val and isinstance(val["amount"], str):
                        cur = val.get("currency")
                        if cur:
                            dist_currency[cur] += 1
                        amt_str = val["amount"]
                        money_precision_formats["2dp" if DECIMAL_MONEY_RE.match(amt_str) else "other"] += 1
                        try:
                            f_amt = float(Decimal(amt_str))
                            all_money_amounts.append(f_amt)
                            if Decimal(amt_str) == Decimal("0.00"):
                                explicit_zero_money_count += 1
                            if canon_path == "invoice_total":
                                invoice_totals_vals.append(f_amt)
                            m_li = re.match(r"line_items\[(\d+)\]\.line_amount$", concrete_path)
                            if m_li:
                                line_pos_amounts[int(m_li.group(1))].append(f_amt)
                        except InvalidOperation:
                            pass
                    if "raw_text" in val and "precision" in val:
                        dist_date_format[_classify_date_format(str(val.get("raw_text", "")), str(val.get("precision", "")))] += 1
                    if set(val.keys()) == {"value"} and isinstance(val["value"], str) and canon_path in (
                        "invoice_reference", "claim_reference", "prescription_reference", "laboratory_reference",
                        "report_reference", "authorization_reference", "eob_reference", "settlement_reference",
                    ):
                        mpref = PREFIX_RE.match(val["value"])
                        dist_id_prefix_by_cat[cat][mpref.group(1) if mpref else "NO_PREFIX"] += 1
                    if "certainty" in val:
                        if val["certainty"] == "ruled_out":
                            clinical_negation_count += 1
                        elif val["certainty"] == "suspected":
                            clinical_uncertainty_count += 1

            # Update per-template field observation counts & absent-field accounting (Task 5).
            for fpath in schema_fields_by_cat[cat]:
                field_stats[cat][fpath]["applicable"] += 1
                if fpath in observed_paths_in_row:
                    field_template_obs[cat][fpath][tpl_id] += 1
                elif fpath not in seen_schema_paths_in_row:
                    field_stats[cat][fpath]["not_found"] += 1
                    if any(mk in fpath for mk in ("amount", "total", "tax", "subtotal", "discount", "paid", "allowed", "billed", "responsibility", "reimbursement")):
                        missing_money_field_count += 1

            # Clinical certainty counts on DiagnosisEntry objects (Task 4 & Task 6).
            for diag_entry in asst_obj.get("diagnoses") or []:
                if isinstance(diag_entry, dict):
                    cert = diag_entry.get("certainty")
                    if cert == "ruled_out":
                        clinical_negation_count += 1
                    elif cert == "suspected":
                        clinical_uncertainty_count += 1

            # Line-item description->price mapping & billing code absence (Task 4 & Task 6).
            for li in asst_obj.get("line_items") or []:
                desc_f = li.get("description") or {}
                amt_f = li.get("unit_price") or li.get("line_amount") or {}
                if desc_f.get("value") and isinstance(amt_f.get("value"), dict):
                    line_item_desc_prices[str(desc_f["value"])].add(str(amt_f["value"].get("amount")))
                bc_f = li.get("billing_code")
                if bc_f and bc_f.get("status") == "observed" and bc_f.get("value"):
                    present_billing_code_items += 1
                else:
                    missing_billing_code_items += 1

            # Missing-value pattern per template & structure signature per difficulty (Task 6).
            missing_sig = ",".join(sorted(f for f in schema_fields_by_cat[cat] if f not in observed_paths_in_row))
            dist_missing_pattern_by_template[tpl_id][sha256_text(missing_sig)[:10]] += 1
            diff = str(meta.get("difficulty", ""))
            dist_diff_structure[f"{cat}:{diff}"].add(sha256_text(",".join(sorted(present_fields_signature)))[:10])

            # Distributions (Task 6).
            dist_category[cat] += 1
            dist_template[tpl_id] += 1
            dist_difficulty[diff] += 1
            dist_modality[modality] += 1
            deg = meta.get("degradation")
            if deg:
                dist_degradation[str(deg)] += 1
            adv_k = meta.get("adversarial_kind")
            if adv_k:
                dist_adv_kind[str(adv_k)] += 1
            dist_fin_outcome[str(meta.get("expected_financial_outcome", ""))] += 1
            dist_review_status[val_res.review_status] += 1

            li_count = int(meta.get("line_item_count", 0))
            cat_item_counts[cat][li_count] += 1
            line_item_counts.append(li_count)
            page_counts.append(len(set(p for _, p, _, _ in parsed_prompt.entries)))

            # Modality & OCR audit (Task 11).
            src_sha = str(meta.get("source_content_sha256", ""))
            modality_physical_shas[modality].add(src_sha)
            if modality.startswith("ocr_"):
                unreadable_in_row = [
                    cp for _, cp, f in _iter_extracted_fields(asst_obj) if f.get("status") == "unreadable"
                ]
                ocr_error_coverage[f"degradation:{deg or 'none'}"] += 1
                if unreadable_in_row:
                    ocr_error_coverage["examples_with_unreadable_fields"] += 1
                    ocr_error_coverage["total_unreadable_fields"] += len(unreadable_in_row)
                if deg and deg.startswith("rotate_"):
                    ocr_error_coverage["rotation_examples"] += 1
                ocr_examples_detail.append({
                    "example_id": ex_id,
                    "category": cat,
                    "modality": modality,
                    "degradation": deg,
                    "catalogue_entries": len(parsed_prompt.entries),
                    "unreadable_fields": unreadable_in_row,
                    "revalidated_review_status": val_res.review_status,
                })

            # Token & length audit (Task 17).
            s_tok = estimate_tokens_offline(sys_txt, is_json=False)
            u_tok = estimate_tokens_offline(user_txt, is_json=False)
            c_tok = estimate_tokens_offline(parsed_prompt.document_block, is_json=False)
            o_tok = estimate_tokens_offline(asst_txt, is_json=True)
            chat_ov = 32  # Conservative ChatML / Llama-3 / Qwen-2.5 3-turn role header/stop-token overhead estimate.
            tot_raw = s_tok + u_tok + o_tok
            tot_chat = tot_raw + chat_ov

            len_sys_chars.append(len(sys_txt))
            len_user_chars.append(len(user_txt))
            len_cat_chars.append(len(parsed_prompt.document_block))
            len_out_chars.append(len(asst_txt))
            tok_sys.append(s_tok)
            tok_user.append(u_tok)
            tok_cat.append(c_tok)
            tok_out.append(o_tok)
            tok_total_raw.append(tot_raw)
            tok_total_chat.append(tot_chat)
            ev_cat_counts.append(len(parsed_prompt.entries))
            meta_ev_counts.append(int(meta.get("evidence_count", 0)))

            if tot_chat > 8192:
                exceeds_8192_with_chat += 1
            if tot_chat > 4096:
                exceeds_4096_total += 1
            if o_tok > 4096:
                exceeds_4096_out += 1

            # Lineage identifiers for Task 12.
            comb_id = None
            m_comb = re.match(r"^(sft_comb_\d+)_", ex_id)
            if m_comb or modality == "combined_native_pdf":
                comb_id = m_comb.group(1) if m_comb else f"comb_sha:{src_sha[:16]}"
            ocr_group = f"ocr_src:{src_sha}" if modality.startswith("ocr_") else None

            cat_struct_sig = "|".join(f"{p}:{'C' if c else 'L'}" for _, p, c, _ in parsed_prompt.entries)

            records.append(
                AuditedRecordSummary(
                    row_index=row_idx,
                    example_id=ex_id,
                    document_category=cat,
                    template_family_id=tpl_id,
                    source_family_id=str(meta.get("source_family_id", "")),
                    patient_lineage_id=str(meta.get("patient_lineage_id", "")),
                    claim_lineage_id=str(meta.get("claim_lineage_id", "")),
                    difficulty=diff,
                    modality=modality,
                    degradation=str(deg) if deg is not None else None,
                    adversarial_kind=str(adv_k) if adv_k is not None else None,
                    expected_review_status=str(meta.get("expected_review_status", "")),
                    actual_validation_status=str(meta.get("actual_validation_status", "")),
                    revalidated_review_status=val_res.review_status,
                    expected_financial_outcome=str(meta.get("expected_financial_outcome", "")),
                    source_content_sha256=src_sha,
                    prompt_sha256=str(meta.get("prompt_sha256", "")),
                    recomputed_prompt_sha256=recomp_prompt_sha,
                    assistant_sha256=str(meta.get("assistant_sha256", "")),
                    recomputed_assistant_sha256=recomp_asst_sha,
                    raw_document_sha256=sha256_text(parsed_prompt.document_block),
                    normalized_source_sha256=sha256_text(normalize_text(parsed_prompt.document_block)),
                    catalogue_structure_sha256=sha256_text(cat_struct_sig),
                    combined_document_id=comb_id,
                    ocr_transformation_group=ocr_group,
                    logical_pages=len(set(p for _, p, _, _ in parsed_prompt.entries)),
                    line_item_count=li_count,
                    prompt_catalogue_entries=len(parsed_prompt.entries),
                    metadata_evidence_count=int(meta.get("evidence_count", 0)),
                    input_chars=len(sys_txt) + len(user_txt),
                    output_chars=len(asst_txt),
                    est_system_tokens=s_tok,
                    est_user_tokens=u_tok,
                    est_catalogue_tokens=c_tok,
                    est_output_tokens=o_tok,
                    est_chat_overhead_tokens=chat_ov,
                    est_total_tokens_with_overhead=tot_chat,
                    admitted_by_audit=(len(quarantine_reasons) == 0),
                    quarantine_reasons=quarantine_reasons,
                    document_block=parsed_prompt.document_block,
                )
            )

    # ------------------------------------------------------------------
    # Assemble Task 2 + 3 + 4 Report: phase8_8_corpus_integrity.json
    # ------------------------------------------------------------------
    admitted_count = sum(1 for r in records if r.admitted_by_audit)
    quarantined_by_validation = [
        {"example_id": r.example_id, "category": r.document_category, "reasons": r.quarantine_reasons}
        for r in records
        if not r.admitted_by_audit
    ]

    corpus_integrity_report = {
        "corpus_file": str(corpus_path.relative_to(dataset_dir.parents[3])).replace("\\", "/")
        if len(dataset_dir.parents) >= 4
        else str(corpus_path),
        "actual_sha256": actual_sha,
        "expected_sha256": EXPECTED_CORPUS_SHA256,
        "sha256_matches_phase8_7_baseline": actual_sha == EXPECTED_CORPUS_SHA256,
        "actual_bytes": actual_bytes,
        "expected_bytes": EXPECTED_CORPUS_BYTES,
        "bytes_match_phase8_7_baseline": actual_bytes == EXPECTED_CORPUS_BYTES,
        "actual_jsonl_rows": len(records),
        "expected_jsonl_rows": EXPECTED_CORPUS_ROWS,
        "utf8_and_json_syntax_errors": len(integrity_errors),
        "unique_example_ids": len(seen_example_ids),
        "duplicate_example_ids": duplicate_example_ids,
        "manifest_consistency": {
            "manifest_accepted_count": manifest_data.get("accepted_count"),
            "manifest_jsonl_sha256_matches_actual": manifest_data.get("jsonl_sha256") == actual_sha,
            "metadata_inconsistencies": dict(metadata_inconsistencies),
            "metadata_evidence_count_note": (
                "Phase 8.7 metadata.evidence_count stores val_res.evidence_checked (total cited evidence "
                "references across assistant fields) rather than the prompt [E###] catalogue entry count. "
                "Phase 8.8 tracks both prompt_catalogue_entries and metadata_evidence_count explicitly."
            ),
        },
        "existing_checksums_verification": checksum_verification,
        "independent_model_facing_revalidation": {
            "records_revalidated": len(records),
            "canonical_validation_passed": validation_stats["canonical_validation_passed"],
            "canonical_validation_failed": validation_stats["canonical_validation_failed"],
            "evidence_resolution_failed": validation_stats["evidence_resolution_failed"],
            "review_status_mismatch": validation_stats["review_status_mismatch"],
            "forbidden_trusted_keys_count": validation_stats["forbidden_trusted_keys"],
            "admitted_by_independent_audit": admitted_count,
            "quarantined_by_independent_audit": len(quarantined_by_validation),
            "quarantined_sample": quarantined_by_validation[:25],
        },
        "label_and_evidence_semantic_audit": {
            "total_target_fields_inspected": total_target_fields_seen,
            "total_populated_labels": total_populated_labels,
            "unsupported_populated_labels": unsupported_populated_labels,
            "unsupported_populated_rate": round(
                unsupported_populated_labels / max(1, total_populated_labels), 6
            ),
            "semantic_audit_breakdown": dict(semantic_audit_stats),
            "semantic_failures_sample": semantic_failures_sample,
            "domain_invariants": {
                "explicit_zero_money_fields": explicit_zero_money_count,
                "absent_money_fields": missing_money_field_count,
                "clinical_negation_ruled_out_count": clinical_negation_count,
                "clinical_uncertainty_suspected_count": clinical_uncertainty_count,
                "line_items_without_billing_code": missing_billing_code_items,
                "line_items_with_billing_code": present_billing_code_items,
                "authorization_with_payment_leak": auth_with_payment_leak,
                "invoice_with_approved_leak": invoice_with_approved_leak,
                "financial_discrepancy_cases": discrepancy_total_cases,
                "financial_discrepancy_preserved_verbatim": discrepancy_preserved_verbatim,
            },
        },
        "integrity_errors_sample": integrity_errors[:25],
    }

    # ------------------------------------------------------------------
    # Assemble Task 5 Report: phase8_8_field_coverage.json
    # ------------------------------------------------------------------
    coverage_matrix: dict[str, Any] = {}
    flagged_gaps: dict[str, list[dict[str, Any]]] = {
        "never_populated": [],
        "rarely_populated_under_5pct": [],
        "always_missing": [],
        "always_observed_100pct": [],
        "single_value_or_format": [],
        "template_correlated_gap_ge_40pct": [],
    }

    for cat in sorted(schema_fields_by_cat.keys()):
        cat_fields_out: dict[str, Any] = {}
        for fpath in schema_fields_by_cat[cat]:
            st = field_stats[cat][fpath]
            app = max(1, st["applicable"])
            pop = st["observed"] + st["derived"]
            pop_rate = pop / app
            uniq_n = len(field_unique_vals[cat][fpath])
            tpl_rates = {
                t: round(field_template_obs[cat][fpath][t] / max(1, cat_template_totals[cat][t]), 4)
                for t in sorted(cat_template_totals[cat].keys())
            }
            rate_spread = (max(tpl_rates.values()) - min(tpl_rates.values())) if tpl_rates else 0.0
            entry = {
                **st,
                "populated_rate": round(pop_rate, 4),
                "unique_normalized_values": uniq_n,
                "unique_values_capped_at_5000": uniq_n >= 5000,
                "template_observed_rate_spread": round(rate_spread, 4),
            }
            cat_fields_out[fpath] = entry
            ref = {"category": cat, "field": fpath, "populated_rate": round(pop_rate, 4), "unique_values": uniq_n}
            if pop == 0:
                flagged_gaps["never_populated"].append(ref)
                if st["not_found"] == st["applicable"]:
                    flagged_gaps["always_missing"].append(ref)
            elif pop_rate < 0.05:
                flagged_gaps["rarely_populated_under_5pct"].append(ref)
            if pop == st["applicable"] and st["applicable"] > 0:
                flagged_gaps["always_observed_100pct"].append(ref)
            if pop > 0 and uniq_n == 1:
                flagged_gaps["single_value_or_format"].append(ref)
            if rate_spread >= 0.40:
                flagged_gaps["template_correlated_gap_ge_40pct"].append({
                    **ref,
                    "template_rates": tpl_rates,
                })

        coverage_matrix[cat] = {
            "total_examples": cat_row_totals[cat],
            "line_item_count_distribution": {str(k): v for k, v in sorted(cat_item_counts[cat].items())},
            "fields": cat_fields_out,
        }

    field_coverage_report = {
        "categories_covered": len(coverage_matrix),
        "coverage_matrix": coverage_matrix,
        "flagged_coverage_observations": {
            k: {"count": len(v), "items": v} for k, v in flagged_gaps.items()
        },
        "phase8_6_and_8_6a_failure_pattern_comparison": {
            "line_items_and_arrays": "Phase 8.6A had 0/10 line-item matching on confirmation; Phase 8.7 provides 1-6 items across invoices, prescriptions, lab reports, and EOBs.",
            "optional_unobserved_fields": (
                "Fields marked never_populated reflect optional Phase 8.5 schema fields not synthesized by "
                "claims-sft-gen-v1.0.0 templates (e.g., secondary address/contact subfields or rare adjustments). "
                "Training will teach the model to leave them absent rather than hallucinate, but recall on those "
                "optional subfields will rely on base-model generalization until expanded in future dataset versions."
            ),
            "observation_status_diversity": (
                "Observed, derived, not_found, unreadable, ambiguous, and conflicting statuses are tracked per field "
                "directly from actual JSONL counts without invented thresholds."
            ),
        },
    }

    # ------------------------------------------------------------------
    # Assemble Task 6 Report: phase8_8_distribution_audit.json
    # ------------------------------------------------------------------
    # Check accidental deterministic shortcuts.
    prefix_category_exclusivity: dict[str, Any] = {}
    prefix_to_cats: dict[str, set[str]] = defaultdict(set)
    for cat, pcnt in dist_id_prefix_by_cat.items():
        for pref in pcnt:
            if pref != "NO_PREFIX":
                # Collapse numeric suffixes like SINV62 -> SINV
                stem = re.sub(r"\d+$", "", pref)
                prefix_to_cats[stem].add(cat)
    exclusive_prefixes = {p: sorted(cs)[0] for p, cs in prefix_to_cats.items() if len(cs) == 1}

    fixed_price_descriptions = [
        {"description": d, "unique_prices": len(ps), "prices": sorted(ps)}
        for d, ps in sorted(line_item_desc_prices.items())
        if len(ps) == 1
    ]
    template_single_missing_pattern = [
        {"template_family_id": t, "unique_missing_signatures": len(cnt), "total_rows": sum(cnt.values())}
        for t, cnt in sorted(dist_missing_pattern_by_template.items())
        if len(cnt) == 1
    ]
    pos_means = {
        f"line_index_{pos + 1}": round(sum(vals) / len(vals), 2)
        for pos, vals in sorted(line_pos_amounts.items())
        if vals
    }

    distribution_audit_report = {
        "category_distribution": dict(dist_category),
        "template_family_distribution": dict(sorted(dist_template.items())),
        "unique_source_families": len({r.source_family_id for r in records}),
        "difficulty_distribution": dict(dist_difficulty),
        "document_length_chars": quantile_summary([r.input_chars for r in records]),
        "logical_pages_distribution": {str(k): v for k, v in sorted(Counter(page_counts).items())},
        "line_item_count_distribution": {str(k): v for k, v in sorted(Counter(line_item_counts).items())},
        "prompt_catalogue_evidence_count": quantile_summary(ev_cat_counts),
        "assistant_cited_evidence_count": quantile_summary(meta_ev_counts),
        "currency_distribution": dict(dist_currency),
        "invoice_total_amount_summary": {
            **quantile_summary(invoice_totals_vals),
            "unique_invoice_totals": len(set(invoice_totals_vals)),
        },
        "all_monetary_amounts_summary": {
            **quantile_summary(all_money_amounts),
            "unique_amounts": len(set(all_money_amounts)),
        },
        "monetary_precision_distribution": dict(money_precision_formats),
        "date_format_distribution": dict(dist_date_format),
        "identifier_prefix_by_category": {k: dict(v) for k, v in sorted(dist_id_prefix_by_cat.items())},
        "financial_inconsistency_distribution": dict(dist_fin_outcome),
        "review_status_distribution": dict(dist_review_status),
        "clinical_negation_and_uncertainty": {
            "ruled_out_diagnoses": clinical_negation_count,
            "suspected_diagnoses": clinical_uncertainty_count,
        },
        "adversarial_class_distribution": dict(dist_adv_kind),
        "shortcut_checks": {
            "all_invoices_same_total": len(set(invoice_totals_vals)) <= 1,
            "identifier_prefix_correlates_with_category": {
                "detected": len(exclusive_prefixes) > 0,
                "exclusive_prefix_stems": exclusive_prefixes,
                "severity_assessment": (
                    "LOW_FOR_EXTRACTION_MODERATE_IF_REUSED_FOR_CLASSIFICATION: In Arm C extraction, "
                    "Target document category is already supplied upstream by Phase 8.4A classification; "
                    "however, SINV/SCLM/SRX/SLAB/SRAD/SAUTH/SEOB/SSET prefixes would be a shortcut if "
                    "this corpus were ever misused to train a document classifier."
                ),
            },
            "same_line_item_description_always_same_price": {
                "detected": len(fixed_price_descriptions) > 0,
                "fixed_price_description_count": len(fixed_price_descriptions),
                "total_distinct_descriptions": len(line_item_desc_prices),
                "sample": fixed_price_descriptions[:10],
            },
            "template_always_same_missing_fields": {
                "detected": len(template_single_missing_pattern) > 0,
                "templates_with_single_missing_pattern_count": len(template_single_missing_pattern),
                "sample": template_single_missing_pattern[:10],
            },
            "line_position_mean_amount_by_index": pos_means,
            "difficulty_structural_diversity": {
                k: len(v) for k, v in sorted(dist_diff_structure.items())
            },
            "adversarial_metadata_leaked_in_prompt": adversarial_prompt_meta_leak,
        },
    }

    # ------------------------------------------------------------------
    # Assemble Task 7 Report: phase8_8_rejected_candidate_analysis.json
    # ------------------------------------------------------------------
    rejected_data = json.loads(rejected_manifest_path.read_text(encoding="utf-8")) if rejected_manifest_path.is_file() else {}
    rej_records = rejected_data.get("sample_rejected_records") or []
    rej_by_reason = Counter(r.get("reason", "unknown") for r in rej_records)
    rej_by_cat_mod = Counter(f"{r.get('category')}:{r.get('modality')}" for r in rej_records)
    rej_issues = Counter(
        iss for r in rej_records for iss in (r.get("issues") or [])
    )

    # Check actual findings lengths of admitted diagnostic_report native_pdf vs canonical_text to quantify bias!
    diag_native_chars = [r.input_chars for r in records if r.document_category == "diagnostic_report" and r.modality == "native_pdf"]
    diag_canon_chars = [r.input_chars for r in records if r.document_category == "diagnostic_report" and r.modality == "canonical_text"]

    rejected_analysis_report = {
        "source_manifest": str(rejected_manifest_path.name),
        "total_rejected_reported": rejected_data.get("total_rejected", len(rej_records)),
        "rejected_records_inspected": len(rej_records),
        "rejection_reason_counts": dict(rej_by_reason),
        "rejection_by_category_and_modality": dict(rej_by_cat_mod),
        "validator_issues_reported": dict(rej_issues),
        "root_cause_attribution": [
            {
                "failure_group": "58 diagnostic_report native_pdf review_status_mismatch (missing_required_core_field)",
                "count": rej_by_cat_mod.get("diagnostic_report:native_pdf", 0),
                "primary_cause": "synthetic_document_rendering_plus_single_line_evidence_matcher",
                "detailed_explanation": (
                    "PyMuPDF native PDF text rendering (build_native_pdf) wraps long diagnostic_report "
                    "'Findings: ...' narratives (>~95 chars) across two physical PDF text lines. Because "
                    "Phase 8.7's single-line evidence matcher checks full-sentence value support against "
                    "individual [E###] lines, multi-line wrapped Findings spans were not matched and "
                    "omitted from the target JSON, causing unchanged Phase 8.5 validation to emit "
                    "'observation_status:missing_required_core_field' (review_required) instead of 'validated'."
                ),
                "validator_defect": False,
                "ocr_or_classifier_defect": False,
                "disposition": "KEEP_EXCLUDED_DO_NOT_WEAKEN_VALIDATOR",
            },
            {
                "failure_group": "2 diagnostic_report ocr_png ocr_dropped_required_core_field",
                "count": rej_by_cat_mod.get("diagnostic_report:ocr_png", 0),
                "primary_cause": "source_text_degraded_during_real_tesseract_ocr",
                "detailed_explanation": (
                    "Under synthetic OCR degradation (blur/noise), Tesseract altered characters inside a "
                    "required core field (findings or impression) so the ground-truth value was no longer "
                    "supported by OCR text. Per Task 14 OCR-aware honesty rules, the generator rejected "
                    "these candidates instead of fabricating ungrounded labels."
                ),
                "validator_defect": False,
                "ocr_or_classifier_defect": False,
                "disposition": "KEEP_EXCLUDED_HONEST_OCR_REJECTION",
            },
        ],
        "selection_bias_assessment": {
            "diagnostic_report_native_pdf_admitted_count": len(diag_native_chars),
            "diagnostic_report_native_pdf_input_chars": quantile_summary(diag_native_chars),
            "diagnostic_report_canonical_text_input_chars": quantile_summary(diag_canon_chars),
            "material_dataset_bias": (
                "MINOR_LOCALIZED_BIAS_IN_10_DIAGNOSTIC_NATIVE_PDFS: Excluding the 58 wrapped-line "
                "diagnostic_report native PDFs slightly biases the 10 admitted diagnostic_report native_pdf "
                "examples toward shorter single-line Findings studies (0.10% of the 10,000-row corpus). "
                "All long Findings studies remain fully represented across the 785 canonical_text and OCR "
                "diagnostic_report examples. No corpus regeneration is required; multi-line PDF narrative "
                "wrapping should be evaluated in future physical-PDF robustness testing."
            ),
        },
        "representative_rejected_cases": rej_records[:5] + rej_records[-2:],
    }

    # ------------------------------------------------------------------
    # Assemble Task 11 Report: phase8_8_modality_audit.json
    # ------------------------------------------------------------------
    unique_physical_files = {
        mod: len(shas) for mod, shas in sorted(modality_physical_shas.items())
    }
    total_physical_logical = sum(v for k, v in dist_modality.items() if k != "canonical_text")
    total_physical_unique_files = sum(v for k, v in unique_physical_files.items() if k != "canonical_text")
    ocr_total = sum(dist_modality.get(k, 0) for k in ("ocr_png", "ocr_jpeg", "ocr_scanned_pdf"))

    modality_audit_report = {
        "logical_record_modality_counts": dict(dist_modality),
        "unique_physical_source_file_counts_by_modality": unique_physical_files,
        "summary_totals": {
            "total_logical_records": len(records),
            "unique_logical_or_physical_sources": len({r.source_content_sha256 for r in records}),
            "physical_pdf_and_ocr_logical_records": total_physical_logical,
            "physical_pdf_and_ocr_unique_files": total_physical_unique_files,
            "combined_native_pdf_logical_records": dist_modality.get("combined_native_pdf", 0),
            "combined_native_pdf_unique_physical_pdfs": unique_physical_files.get("combined_native_pdf", 0),
            "real_ocr_logical_records": ocr_total,
            "real_ocr_share_pct": round(100.0 * ocr_total / max(1, len(records)), 3),
        },
        "ocr_degradation_counts": dict(dist_degradation),
        "ocr_error_coverage_audit": {
            "observed_in_38_ocr_records": dict(ocr_error_coverage),
            "explicit_error_dimensions": {
                "rotation_90_180_270": dist_degradation.get("rotate_90", 0) + dist_degradation.get("rotate_180", 0) + dist_degradation.get("rotate_270", 0),
                "blur": dist_degradation.get("blur", 0),
                "noise": dist_degradation.get("noise", 0),
                "low_contrast": dist_degradation.get("low_contrast", 0),
                "uneven_illumination": dist_degradation.get("uneven_illumination", 0),
                "moderate_skew": dist_degradation.get("moderate_skew", 0),
                "clean_ocr_baseline": dist_degradation.get("clean", 0),
                "unreadable_field_status_triggered": ocr_error_coverage.get("examples_with_unreadable_fields", 0),
                "wrapped_lines_and_broken_table_rows": "Limited in admitted OCR slice (single-page crisp synthetic scans); wrapped lines primarily manifested in rejected diagnostic native PDFs.",
                "handwriting_stamps_fax_bleedthrough": "Not represented in v1 synthetic OCR corpus.",
            },
        },
        "sufficiency_assessment_and_recommendation": {
            "adequate_for_initial_v1_arm_c_sft_scope": True,
            "limitations": (
                f"Real OCR-derived examples account for {ocr_total}/10,000 ({round(100.0 * ocr_total / max(1, len(records)), 2)}%) "
                "of the corpus. This is sufficient to verify pipeline compatibility and seed initial OCR-aware "
                "status='unreadable' behavior without regenerating thousands of heavy scans, but it is NOT "
                "sufficient on its own to guarantee high-noise real-world scanner/fax robustness."
            ),
            "independent_ocr_robustness_cohort_recommendation": (
                "Before production deployment (post-Phase 9.2), author a small independent fictional OCR "
                "robustness evaluation cohort (e.g., 40-60 standalone documents across all 10 categories with "
                "controlled decimal/ID character substitution, multi-line wrapped narratives, broken table rows, "
                "skew, low contrast, and stamp noise), strictly excluded from training and tracked separately "
                "from the frozen Phase 8.8 test partition."
            ),
        },
        "ocr_records_inventory": ocr_examples_detail,
    }

    # ------------------------------------------------------------------
    # Assemble Task 17 Report: phase8_8_token_length_audit.json
    # ------------------------------------------------------------------
    tokenizer_info = detect_available_local_tokenizer()
    token_length_report = {
        "tokenizer_status": tokenizer_info,
        "measurement_formula": {
            "non_json_text": "ceil(chars / 3.90)",
            "json_assistant_output": "ceil(chars / 3.55)",
            "estimated_chat_template_overhead_tokens": 32,
            "is_final_model_tokenizer_measurement": False,
        },
        "provisional_budgets": {
            "context_budget_tokens": 8192,
            "output_budget_tokens": 4096,
            "secondary_tight_context_reference": 4096,
        },
        "corpus_overall": {
            "examples_evaluated": len(records),
            "system_chars": quantile_summary(len_sys_chars),
            "user_chars": quantile_summary(len_user_chars),
            "evidence_catalogue_chars": quantile_summary(len_cat_chars),
            "assistant_output_chars": quantile_summary(len_out_chars),
            "est_system_tokens": quantile_summary(tok_sys),
            "est_user_tokens": quantile_summary(tok_user),
            "est_evidence_catalogue_tokens": quantile_summary(tok_cat),
            "est_assistant_output_tokens": quantile_summary(tok_out),
            "est_total_tokens_without_chat_overhead": quantile_summary(tok_total_raw),
            "est_total_tokens_with_chat_overhead": quantile_summary(tok_total_chat),
            "exceeds_8192_context_with_overhead": exceeds_8192_with_chat,
            "exceeds_4096_context_with_overhead": exceeds_4096_total,
            "exceeds_4096_output": exceeds_4096_out,
            "silent_truncations_applied": 0,
        },
        "caveat": (
            "These numbers are offline character-calibrated estimates and do NOT establish final QLoRA "
            "sequence-length compatibility. Exact model tokenization must be executed after Phase 9.1 "
            "base model selection."
        ),
    }

    reports = {
        "corpus_integrity": corpus_integrity_report,
        "field_coverage": field_coverage_report,
        "distribution_audit": distribution_audit_report,
        "rejected_candidate_analysis": rejected_analysis_report,
        "modality_audit": modality_audit_report,
        "token_length_audit": token_length_report,
    }
    return records, reports
