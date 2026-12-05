"""Deterministic 8-layer validation engine for structured medical claims extraction payloads."""
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import json
import re
from time import perf_counter
import unicodedata

from pydantic import ValidationError

from app.schemas.document_classification import DocumentClassificationResult
from app.schemas.document_extraction import ExtractionResult
from app.schemas.structured_claims import (
    ClaimSettlementExtraction,
    DateObservationValue,
    DiagnosticReportExtraction,
    DischargeSummaryExtraction,
    EvidenceLocator,
    ExplanationOfBenefitsExtraction,
    ExtractedField,
    FinancialCheckResult,
    IdentifierValue,
    InsuranceAuthorizationExtraction,
    LaboratoryReportExtraction,
    MeasurementValue,
    MedicalInvoiceExtraction,
    ModelExecutionMetadata,
    MoneyValue,
    HYBRID_FINANCIAL_SAFETY_VALIDATION_CONFIG_VERSION,
    OCR_AWARE_VALIDATION_CONFIG_VERSION,
    PRESCRIPTION_AND_NUMERIC_SAFETY_VALIDATION_CONFIG_VERSION,
    PRESCRIPTION_SAFETY_VALIDATION_CONFIG_VERSION,
    PercentageValue,
    PrescriptionExtraction,
    QuantityValue,
    REVIEW_ROUTING_VALIDATION_CONFIG_VERSION,
    ReviewDecisionOrigin,
    SchemaRouteDecision,
    SignedMoneyValue,
    StructuredExtractionEnvelope,
    StructuredValidationResult,
    VALIDATION_CONFIG_VERSION,
    ValidationIssue,
)
from app.services.claim_intelligence.structured_schema_registry import (
    SCHEMA_REGISTRY,
    structured_compatibility_key,
)

# Phase 8.6A fix: require at least one comma group in the comma-formatted branch so >=4-digit
# ungrouped numbers (e.g. "1200.00") fall through to the plain \d+ branch instead of truncating to "120".
_NUM_TOKEN_RE = re.compile(
    r"(?:\(\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*\)"
    r"|\(\s*\d+(?:\.\d+)?\s*\)"
    r"|(?<![A-Za-z0-9])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)"
    r"|(?<![A-Za-z0-9])-?\d+(?:\.\d+)?)"
)
# Phase 9.4P strict numeric boundary matcher (opt-in via ValidationConfig.enable_strict_numeric_completeness):
# Prevents partial substring matches inside OCR-corrupted tokens (e.g. "146.e@", "297.e0", "211.0@", "@.00", "6@",
# "1O0.00", "1250.7a") and European comma-decimal tokens ("146,50"), while preserving valid integer/decimal,
# comma-thousands, signed/parenthesized, sentence-terminated ("146.00."), and percentage ("5.8%") formatting.
_STRICT_NUM_TOKEN_RE = re.compile(
    r"(?:"
    r"\(\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?\s*\)"
    r"|\(\s*\d+(?:\.\d+)?\s*\)"
    r"|(?<![A-Za-z0-9.@#?!~*])(?<!\d,)-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![A-Za-z0-9@#?!~*]|\.[A-Za-z0-9@#?!~*]|,\d)"
    r"|(?<![A-Za-z0-9.@#?!~*])(?<!\d,)-?\d+(?:\.\d+)?(?![A-Za-z0-9@#?!~*]|\.[A-Za-z0-9@#?!~*]|,\d)"
    r")"
)
_COMPARATOR_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    ">=": (">=", "≥"),
    "<=": ("<=", "≤"),
    ">": (">",),
    "<": ("<",),
    "=": ("=",),
    "~": ("~", "≈"),
}
_CURRENCY_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£"}
_NUMERIC_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})([/\-.])(\d{1,2})\2(\d{4})(?!\d)")
_ISO_DATE_TOKEN_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_DMY_LEGEND_RE = re.compile(
    r"\b(?:dd[/\-.]mm[/\-.]yy(?:yy)?|d[/\-.]m[/\-.]yy(?:yy)?|day[/\s-]+month|date\s+format\s*[:=-]?\s*dmy|uk\s+date\s+format)\b",
    re.I,
)
_MDY_LEGEND_RE = re.compile(
    r"\b(?:mm[/\-.]dd[/\-.]yy(?:yy)?|m[/\-.]d[/\-.]yy(?:yy)?|month[/\s-]+day|date\s+format\s*[:=-]?\s*mdy|us\s+date\s+format)\b",
    re.I,
)
_DATE_RANGE_CONNECTOR_RE = re.compile(r"\b(?:to|through|thru|until)\b|[–—]|\s-\s", re.I)
_EXPLICIT_ILLEGIBLE_SOURCE_RE = re.compile(
    r"(?:\[[^\]\n]{0,48}\b(?:illegible|unreadable|smudged|corrupted|blurred|redacted|obscured)\b[^\]\n]{0,48}\]"
    r"|\[\?{2,}\]"
    r"|(?<!\S)\?{3,}(?!\S)"
    r"|(?<!\S)\*{3,}(?!\S))",
    re.I,
)

# Phase 9.4P generalized prescription clinical-completeness regexes (zero record-ID or sentence hardcoding).
_RX_PRN_RE = re.compile(r"\b(?:as\s+needed|p\.?\s*r\.?\s*n\.?|when\s+needed|if\s+needed|as\s+required)\b", re.I)
_RX_DOSE_UNIT_WORDS = (
    r"tablets?|tabs?|capsules?|caps?|drops?|puffs?|sprays?|inhalations?|lozenges?|pills?|"
    r"suppositor(?:y|ies)|patch(?:es)?|sachets?|vials?|ampoules?|scoops?|applications?|"
    r"teaspoons?|tsps?|tablespoons?|tbsps?|units?|iu|mg|mcg|ug|g|gm|grams?|ml|l|cc|meq"
)
_RX_DOSE_UNIT_RE = re.compile(rf"\b(?:{_RX_DOSE_UNIT_WORDS})\b", re.I)
_RX_DOSE_RANGE_RE = re.compile(
    rf"\b(?:(?:\d+(?:\.\d+)?|one|two|three|four|five)\s*(?:to|or|-|–|—)\s*(?:\d+(?:\.\d+)?|one|two|three|four|five))"
    rf"\s+(?:{_RX_DOSE_UNIT_WORDS})\b",
    re.I,
)
_RX_FREQUENCY_RE = re.compile(
    r"\b(?:"
    r"(?:once|twice|three\s+times|four\s+times|\d+\s+times)\s*(?:a\s+day|daily|per\s+day|weekly|per\s+week|monthly)"
    r"|(?:every|q)\s*\d+(?:\s*(?:to|-|–)\s*\d+)?\s*(?:h|hr|hrs|hour|hours|d|day|days|wk|wks|week|weeks|mo|month|months)\b"
    r"|q\d+(?:-\d+)?h\b"
    r"|q(?:d|od|hs|am|pm)\b|b\.?i\.?d\.?\b|t\.?i\.?d\.?\b|q\.?i\.?d\.?\b"
    r"|daily\b|once\s+daily\b|twice\s+daily\b|nightly\b|weekly\b|monthly\b|hourly\b"
    r"|at\s+bedtime\b|in\s+the\s+(?:morning|evening)\b|with\s+meals\b|before\s+meals\b|after\s+meals\b"
    r"|single\s+dose\b|stat\b|before\s+(?:procedure|surgery|imaging)\b"
    r")",
    re.I,
)
_RX_VAGUE_FREQ_RE = re.compile(
    r"\b(?:as\s+directed|per\s+discussion|as\s+discussed|as\s+before|as\s+usual|take\s+regularly|periodically|occasionally)\b",
    re.I,
)
_RX_MAX_CEILING_RE = re.compile(
    r"\b(?:max(?:imum)?\s*(?:of\s*)?\d+|not\s+to\s+exceed\s+\d+|do\s+not\s+exceed\s+\d+|no\s+more\s+than\s+\d+|limit\s+\d+|"
    rf"up\s+to\s+\d+\s*(?:{_RX_DOSE_UNIT_WORDS}|doses?|times)\s*(?:per|in|a)\s*(?:24\s*hours?|24\s*h|day|daily))\b",
    re.I,
)
_RX_CONDITIONAL_CRITERION_RE = re.compile(
    r"\b(?:for\s+mild\b.*\bfor\s+(?:moderate|severe)\b|if\s+[a-z0-9/\s<>=-]{2,30},?\s*(?:take|use|increase|give)\b|titrat(?:e|ion)\b)",
    re.I,
)
_RX_VAGUE_PRN_TRIGGER_RE = re.compile(
    r"\b(?:for\s+symptoms?|as\s+needed\s*$|p\.?\s*r\.?\s*n\.?\s*$)\b",
    re.I,
)
_RX_EXPLICIT_ROUTE_RE = re.compile(
    r"\b(?:by\s+mouth|orally|oral|p\.?o\.?|intravenous(?:ly)?|i\.?v\.?|intramuscular(?:ly)?|i\.?m\.?|"
    r"subcutaneous(?:ly)?|s\.?c\.?|subq|sq|topical(?:ly)?|to\s+affected\s+area|on\s+(?:the\s+)?skin|"
    r"ophthalmic|into\s+(?:affected\s+|left\s+|right\s+|each\s+)?eye|otic|into\s+(?:affected\s+|left\s+|right\s+|each\s+)?ear|"
    r"intranasal(?:ly)?|into\s+(?:each\s+)?nostril|inhal(?:e|ation|ed)|by\s+inhalation|sublingual(?:ly)?|under\s+(?:the\s+)?tongue|"
    r"rectal(?:ly)?|vaginal(?:ly)?|transdermal(?:ly)?|apply\s+patch)\b",
    re.I,
)
_RX_ROUTE_IMPLIED_FORM_RE = re.compile(
    r"\b(?:tablets?|tabs?|capsules?|caps?|lozenges?|pills?|puffs?|inhalations?|nasal\s+spray|eye\s+drops?|ear\s+drops?|"
    r"cream|ointment|gel|lotion|patch(?:es)?|mouthwash|gargle)\b",
    re.I,
)
_RX_ROUTE_REQUIRED_FORM_RE = re.compile(
    r"\b(?:inject(?:ion)?|administer|infus(?:e|ion)|solution|suspension|vial|ampoule|syringe|\bdrops?\b|\bml\b|\bcc\b|\bunits?\b)\b",
    re.I,
)
_RX_MISSING_UNIT_VERB_RE = re.compile(
    r"\b(?:take|give|administer|inject|use|apply|instill)\s+(\d+(?:\.\d+)?)(?:\s*(?:to|or|-|–)\s*(\d+(?:\.\d+)?))?\s+"
    r"(?!(?:" + _RX_DOSE_UNIT_WORDS + r")\b)(?:by\s+mouth|orally|po\b|iv\b|im\b|sc\b|every|once|twice|daily|at\b|as\b|for\b|with\b|before\b|after\b|q\d)",
    re.I,
)
_RX_TAPER_CONNECTOR_RE = re.compile(
    r"\b(?:then|followed\s+by|after\s+\d+\s*(?:days?|weeks?)|days?\s+\d+\s*(?:to|-|–)\s*\d+|week\s+\d+|taper|step\s+down|maintenance)\b",
    re.I,
)
_RX_CORRUPTED_DOSAGE_RE = re.compile(
    r"(?:\b\d+[A-Za-z@#?!~*]+\s+(?:mg|mcg|ug|g|ml|units?|iu|tablets?|capsules?)\b"
    r"|\b\d+\.[A-Za-z@#?!~*]+\s+(?:mg|mcg|ug|g|ml|units?|iu|tablets?|capsules?)\b"
    r"|(?:[@#?!~*]+\d*|\?{2,})\s*(?:mg|mcg|ug|g|ml|units?|iu|tablets?|capsules?)\b)",
    re.I,
)
_RX_ROUTE_CONFLICT_GROUPS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("oral", re.compile(r"\b(?:by\s+mouth|orally|oral|p\.?o\.?)\b", re.I)),
    ("intravenous", re.compile(r"\b(?:intravenous(?:ly)?|i\.?v\.?)\b", re.I)),
    ("intramuscular", re.compile(r"\b(?:intramuscular(?:ly)?|i\.?m\.?)\b", re.I)),
    ("subcutaneous", re.compile(r"\b(?:subcutaneous(?:ly)?|s\.?c\.?|subq|sq)\b", re.I)),
    ("topical", re.compile(r"\b(?:topical(?:ly)?|apply\s+to\s+skin)\b", re.I)),
    ("ophthalmic", re.compile(r"\b(?:ophthalmic|eye\s+drops?|into\s+(?:the\s+)?eye)\b", re.I)),
    ("otic", re.compile(r"\b(?:otic|ear\s+drops?|into\s+(?:the\s+)?ear)\b", re.I)),
)
_RX_FREQ_CONFLICT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("once_daily", re.compile(r"\b(?:once\s+daily|once\s+a\s+day|q\.?d\.?|every\s+24\s*hours?)\b", re.I)),
    ("twice_daily", re.compile(r"\b(?:twice\s+daily|twice\s+a\s+day|b\.?i\.?d\.?|every\s+12\s*hours?)\b", re.I)),
    ("three_times_daily", re.compile(r"\b(?:three\s+times\s+(?:daily|a\s+day)|t\.?i\.?d\.?|every\s+8\s*hours?)\b", re.I)),
    ("four_times_daily", re.compile(r"\b(?:four\s+times\s+(?:daily|a\s+day)|q\.?i\.?d\.?|every\s+6\s*hours?)\b", re.I)),
)


@dataclass(frozen=True)
class ValidationConfig:
    validation_config_version: str = VALIDATION_CONFIG_VERSION
    decimal_tolerance: Decimal = Decimal("0.02")
    max_payload_bytes: int = 512_000
    max_items_per_list: int = 500
    enable_deterministic_review_routing: bool = False
    enable_ocr_agreement_routing: bool = False
    enable_prescription_safety_routing: bool = False
    enable_strict_numeric_completeness: bool = False
    enable_strict_financial_list_semantics: bool = False

    @classmethod
    def for_deterministic_review_routing(cls) -> "ValidationConfig":
        """Versioned Phase 9.4M review-routing policy extending canonical validation without mutating values."""
        return cls(
            validation_config_version=REVIEW_ROUTING_VALIDATION_CONFIG_VERSION,
            enable_deterministic_review_routing=True,
            enable_ocr_agreement_routing=False,
        )

    @classmethod
    def for_ocr_aware_review_routing(cls) -> "ValidationConfig":
        """Versioned Phase 9.4N OCR-aware review-routing policy consuming structured multi-pass OCR disagreements."""
        return cls(
            validation_config_version=OCR_AWARE_VALIDATION_CONFIG_VERSION,
            enable_deterministic_review_routing=True,
            enable_ocr_agreement_routing=True,
        )

    @classmethod
    def for_prescription_safety_review_routing(cls) -> "ValidationConfig":
        """Versioned Phase 9.4P policy adding generalized deterministic prescription safety review routing."""
        return cls(
            validation_config_version=PRESCRIPTION_SAFETY_VALIDATION_CONFIG_VERSION,
            enable_deterministic_review_routing=True,
            enable_ocr_agreement_routing=True,
            enable_prescription_safety_routing=True,
            enable_strict_numeric_completeness=False,
        )

    @classmethod
    def for_prescription_and_numeric_safety(cls) -> "ValidationConfig":
        """Versioned Phase 9.4P policy adding both prescription safety and strict numeric completeness verification."""
        return cls(
            validation_config_version=PRESCRIPTION_AND_NUMERIC_SAFETY_VALIDATION_CONFIG_VERSION,
            enable_deterministic_review_routing=True,
            enable_ocr_agreement_routing=True,
            enable_prescription_safety_routing=True,
            enable_strict_numeric_completeness=True,
        )

    @classmethod
    def for_hybrid_financial_safety(cls) -> "ValidationConfig":
        """Versioned Phase 9.4R policy adding observation-status-aware financial list reconciliation semantics."""
        return cls(
            validation_config_version=HYBRID_FINANCIAL_SAFETY_VALIDATION_CONFIG_VERSION,
            enable_deterministic_review_routing=True,
            enable_ocr_agreement_routing=True,
            enable_prescription_safety_routing=True,
            enable_strict_numeric_completeness=True,
            enable_strict_financial_list_semantics=True,
        )


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _reject_nonfinite(token: str):
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key rejected: {key}")
        out[key] = value
    return out


def _strict_parse_json(raw: bytes | str | dict, max_bytes: int) -> tuple[dict | None, str | None]:
    if isinstance(raw, dict):
        encoded = json.dumps(raw, default=str).encode("utf-8")
        if len(encoded) > max_bytes:
            return None, "payload_too_large"
        return raw, None
    if isinstance(raw, bytes):
        if len(raw) > max_bytes:
            return None, "payload_too_large"
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeError:
            return None, "invalid_utf8"
    elif isinstance(raw, str):
        if len(raw.encode("utf-8")) > max_bytes:
            return None, "payload_too_large"
        text = raw
    else:
        return None, "unsupported_payload_type"
    try:
        parsed = json.loads(text, parse_constant=_reject_nonfinite, object_pairs_hook=_reject_duplicate_keys)
    except ValueError as exc:
        msg = str(exc)
        if "Duplicate JSON key" in msg:
            return None, "duplicate_json_key"
        if "Non-finite JSON constant" in msg:
            return None, "non_finite_json_number"
        return None, "invalid_json"
    if not isinstance(parsed, dict):
        return None, "root_not_object"
    return parsed, None


def _build_page_indices(extraction: ExtractionResult) -> dict[int, dict]:
    index: dict[int, dict] = {}
    for page in extraction.pages:
        blocks: dict[str, str] = {}
        lines: dict[str, str] = {}
        words: dict[str, str] = {}
        tables: dict[str, str] = {}
        cells: dict[str, str] = {}
        for block in page.blocks:
            b_lines = []
            for line in block.lines:
                w_texts = [w.text for w in line.words if w.text]
                l_txt = " ".join(w_texts)
                lines[line.locator] = l_txt
                b_lines.append(l_txt)
                for w in line.words:
                    words[w.locator] = w.text
            blocks[block.locator] = "\n".join(b_lines)
        for table in page.tables:
            t_cells = []
            for cell in table.cells:
                c_txt = cell.text or ""
                cells[cell.locator] = c_txt
                if c_txt.strip():
                    t_cells.append(c_txt.strip())
            tables[table.locator] = " ".join(t_cells)
        raw = page.raw_text or ""
        norm_text = page.normalized_text if page.normalized_text is not None else _norm(raw)
        index[page.number] = {
            "status": page.status,
            "raw": raw,
            "normalized": _norm(norm_text),
            "blocks": blocks,
            "lines": lines,
            "words": words,
            "tables": tables,
            "cells": cells,
        }
    return index


def _walk_extracted_fields(obj, prefix: str = ""):
    if isinstance(obj, ExtractedField):
        yield prefix, obj
        return
    cls = type(obj)
    if hasattr(cls, "model_fields"):
        for name in cls.model_fields:
            child_path = f"{prefix}.{name}" if prefix else name
            yield from _walk_extracted_fields(getattr(obj, name), child_path)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            yield from _walk_extracted_fields(item, f"{prefix}[{idx}]")


def _extract_decimals_from_text(text: str, *, strict: bool = False) -> list[Decimal]:
    pattern = _STRICT_NUM_TOKEN_RE if strict else _NUM_TOKEN_RE
    out: list[Decimal] = []
    for match in pattern.finditer(text):
        tok = match.group(0).strip()
        neg = tok.startswith("(") and tok.endswith(")")
        cleaned = tok.strip("() ").replace(",", "")
        try:
            val = Decimal(cleaned)
            if neg:
                val = -val
            out.append(val)
        except InvalidOperation:
            continue
    return out


def _value_supported_by_source(value, source_text: str, *, strict_numeric: bool = False) -> bool:
    norm_src = _norm(source_text)
    lower_src = norm_src.lower()

    if isinstance(value, (MoneyValue, SignedMoneyValue)):
        nums = _extract_decimals_from_text(norm_src, strict=strict_numeric)
        # Match exact value or absolute value when sign is carried by label (e.g., "Discount: 25.00" with -25.00).
        amt_ok = any(n == value.amount for n in nums) or (
            isinstance(value, SignedMoneyValue) and value.amount < 0 and any(n == abs(value.amount) for n in nums)
        )
        if not amt_ok:
            return False
        if value.currency_status == "observed" and value.currency:
            sym = _CURRENCY_SYMBOLS.get(value.currency)
            has_code = bool(re.search(rf"\b{re.escape(value.currency)}\b", norm_src))
            has_sym = bool(sym and sym in norm_src)
            if not (has_code or has_sym):
                return False
        return True

    if isinstance(value, (QuantityValue, PercentageValue)):
        nums = _extract_decimals_from_text(norm_src, strict=strict_numeric)
        return any(n == value.value for n in nums)

    if isinstance(value, MeasurementValue):
        if value.value_numeric is not None:
            nums = _extract_decimals_from_text(norm_src, strict=strict_numeric)
            if not any(n == value.value_numeric for n in nums):
                return False
        if strict_numeric and value.comparator is not None:
            allowed_syms = _COMPARATOR_EQUIVALENTS.get(value.comparator, (value.comparator,))
            if not any(sym in norm_src for sym in allowed_syms):
                return False
        if value.value_text is not None:
            if _norm(value.value_text).lower() not in lower_src:
                return False
        return True

    if isinstance(value, IdentifierValue):
        # Preserve leading zeros verbatim: substring match must match exact digit sequence.
        needle = _norm(value.value).lower()
        return needle in lower_src

    if isinstance(value, DateObservationValue):
        return _norm(value.raw_text).lower() in lower_src

    if isinstance(value, bool):
        return bool(norm_src)

    if isinstance(value, str):
        needle = _norm(value).lower()
        if needle in lower_src:
            return True
        if len(value) == 3 and value.isupper():
            sym = _CURRENCY_SYMBOLS.get(value)
            if sym and sym in norm_src:
                return True
        val_tokens = [t for t in re.findall(r"[a-z0-9]+", needle) if len(t) >= 2]
        if not val_tokens:
            return needle in lower_src
        src_tokens = set(re.findall(r"[a-z0-9]+", lower_src))
        overlap = sum(1 for t in val_tokens if t in src_tokens) / len(val_tokens)
        return overlap >= 0.70

    return True


def _validate_single_evidence(
    ev: EvidenceLocator,
    *,
    field_path: str,
    extraction: ExtractionResult,
    route: SchemaRouteDecision,
    page_indices: dict[int, dict],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if ev.document_id != extraction.document_id or ev.source_sha256 != extraction.source_sha256:
        issues.append(ValidationIssue(
            rule_id="evidence_document_mismatch",
            layer="evidence_provenance",
            severity="error",
            outcome="failed",
            field_path=field_path,
            message="Evidence references a different document_id or source_sha256.",
        ))
        return issues
    if ev.logical_group_index != route.logical_group_index:
        issues.append(ValidationIssue(
            rule_id="evidence_group_mismatch",
            layer="evidence_provenance",
            severity="error",
            outcome="failed",
            field_path=field_path,
            message="Evidence logical_group_index does not match routed group.",
        ))
        return issues
    if not (route.page_range[0] <= ev.page_number <= route.page_range[1]):
        issues.append(ValidationIssue(
            rule_id="evidence_out_of_page_range",
            layer="evidence_provenance",
            severity="error",
            outcome="failed",
            field_path=field_path,
            message="Evidence page_number falls outside the logical document page_range.",
        ))
        return issues
    pinfo = page_indices.get(ev.page_number)
    if pinfo is None or pinfo["status"] != "completed":
        issues.append(ValidationIssue(
            rule_id="evidence_ineligible_page",
            layer="evidence_provenance",
            severity="error",
            outcome="failed",
            field_path=field_path,
            message="Evidence references a missing or non-completed page.",
        ))
        return issues

    scope_text = pinfo["normalized"]
    for attr, bucket in (
        ("block_locator", "blocks"),
        ("line_locator", "lines"),
        ("word_locator", "words"),
        ("table_locator", "tables"),
        ("cell_locator", "cells"),
    ):
        loc = getattr(ev, attr)
        if loc is None:
            continue
        if loc not in pinfo[bucket]:
            issues.append(ValidationIssue(
                rule_id="evidence_locator_not_found",
                layer="evidence_provenance",
                severity="error",
                outcome="failed",
                field_path=field_path,
                message=f"Referenced {attr} does not exist in canonical extraction.",
            ))
            return issues
        scope_text = _norm(pinfo[bucket][loc])

    norm_ev = _norm(ev.source_text)
    if norm_ev.lower() not in scope_text.lower():
        issues.append(ValidationIssue(
            rule_id="evidence_text_mismatch",
            layer="evidence_provenance",
            severity="error",
            outcome="failed",
            field_path=field_path,
            message="Evidence source_text does not match canonical extraction content at locator.",
        ))
        return issues

    if ev.char_start is not None and ev.char_end is not None:
        raw_page = pinfo["raw"]
        if ev.char_end > len(raw_page) or _norm(raw_page[ev.char_start:ev.char_end]).lower() != norm_ev.lower():
            issues.append(ValidationIssue(
                rule_id="evidence_offset_mismatch",
                layer="evidence_provenance",
                severity="error",
                outcome="failed",
                field_path=field_path,
                message="Evidence character offsets do not match source_text on canonical page.",
            ))
            return issues

    return issues


def _money_amount(field: ExtractedField) -> tuple[Decimal | None, str | None]:
    if field.status in ("observed", "derived") and isinstance(field.value, (MoneyValue, SignedMoneyValue)):
        return field.value.amount, field.value.currency
    return None, None


def _classify_money_field_list(items: list[ExtractedField]) -> tuple[list[Decimal], bool, bool]:
    """Classify a list of money ExtractedFields by observation status.

    Returns (observed_amounts, has_nonzero_observed, has_unresolved).
    - observed / derived: included in observed_amounts (tracks nonzero separately from explicit 0.00).
    - not_found / not_applicable: explicitly absent; does NOT bypass reconciliation or mark unresolved.
    - unreadable / ambiguous / conflicting: unknown amount; MUST NOT be treated as zero -> has_unresolved=True.
    """
    observed_amounts: list[Decimal] = []
    has_nonzero = False
    has_unresolved = False
    for item in items:
        amt, _ = _money_amount(item)
        if amt is not None:
            observed_amounts.append(amt)
            if amt != Decimal("0"):
                has_nonzero = True
        elif item.status in ("unreadable", "ambiguous", "conflicting"):
            has_unresolved = True
    return observed_amounts, has_nonzero, has_unresolved


def _run_financial_checks(
    payload,
    tol: Decimal,
    *,
    strict_list_semantics: bool = False,
) -> tuple[list[FinancialCheckResult], list[ValidationIssue]]:
    checks: list[FinancialCheckResult] = []
    issues: list[ValidationIssue] = []

    # Check currency mixing across all observed/derived money fields.
    observed_currencies: set[str] = set()
    for _, fld in _walk_extracted_fields(payload):
        if fld.status in ("observed", "derived") and isinstance(fld.value, (MoneyValue, SignedMoneyValue)):
            if fld.value.currency:
                observed_currencies.add(fld.value.currency)
    doc_curr_field = getattr(payload, "currency", None)
    if isinstance(doc_curr_field, ExtractedField) and doc_curr_field.status in ("observed", "derived") and doc_curr_field.value:
        observed_currencies.add(doc_curr_field.value)

    if len(observed_currencies) > 1:
        issues.append(ValidationIssue(
            rule_id="mixed_currencies",
            layer="financial_consistency",
            severity="warning",
            outcome="warning",
            field_path="currency",
            message="Multiple currencies detected without documented conversion; cross-currency arithmetic not evaluated.",
        ))
        checks.append(FinancialCheckResult(
            check_id="currency_consistency",
            outcome="not_evaluable",
            currency=None,
            tolerance=tol,
            operands_present=sorted(observed_currencies),
            operands_missing=["documented_exchange_rate"],
        ))
        return checks, issues

    currency = next(iter(observed_currencies), None)

    def compare_amounts(check_id: str, field_path: str, reported: Decimal, calculated: Decimal, operands: list[str]):
        diff = abs(reported - calculated)
        if diff <= tol:
            checks.append(FinancialCheckResult(
                check_id=check_id,
                outcome="passed",
                currency=currency,
                reported_amount=reported,
                calculated_amount=calculated,
                difference=diff,
                tolerance=tol,
                operands_present=operands,
            ))
        else:
            checks.append(FinancialCheckResult(
                check_id=check_id,
                outcome="failed",
                currency=currency,
                reported_amount=reported,
                calculated_amount=calculated,
                difference=diff,
                tolerance=tol,
                operands_present=operands,
            ))
            issues.append(ValidationIssue(
                rule_id=f"financial_discrepancy_{check_id}",
                layer="financial_consistency",
                severity="warning",
                outcome="failed",
                field_path=field_path,
                message=f"Financial reconciliation discrepancy on {check_id}; review required.",
                reported_value=format(reported, "f"),
                calculated_value=format(calculated, "f"),
            ))

    if isinstance(payload, MedicalInvoiceExtraction):
        # 1. Per-line qty * unit_price == line_amount
        line_amounts: list[Decimal] = []
        all_lines_have_amount = bool(payload.line_items)
        for item in payload.line_items:
            amt, _ = _money_amount(item.line_amount)
            if amt is not None:
                line_amounts.append(amt)
            else:
                all_lines_have_amount = False
            qty = item.quantity.value.value if item.quantity.status in ("observed", "derived") and item.quantity.value else None
            up, _ = _money_amount(item.unit_price)
            disc, _ = _money_amount(item.discount)
            l_tax, _ = _money_amount(item.tax)
            cid = f"invoice_line_{item.line_index}_extended"
            if qty is not None and up is not None and amt is not None:
                calc = qty * up
                if disc is not None:
                    calc = calc + disc if disc < 0 else calc - disc
                if l_tax is not None:
                    calc += l_tax
                compare_amounts(cid, f"line_items[{item.line_index - 1}].line_amount", amt, calc,
                                ["quantity", "unit_price", "line_amount"])
            else:
                missing = [k for k, v in (("quantity", qty), ("unit_price", up), ("line_amount", amt)) if v is None]
                checks.append(FinancialCheckResult(
                    check_id=cid, outcome="not_evaluable", currency=currency, tolerance=tol, operands_missing=missing
                ))

        # 2. Sum of line items == subtotal
        sub, _ = _money_amount(payload.subtotal)
        if all_lines_have_amount and sub is not None:
            compare_amounts("invoice_lines_vs_subtotal", "subtotal", sub, sum(line_amounts, Decimal("0")),
                            ["line_items", "subtotal"])
        else:
            missing = []
            if not all_lines_have_amount:
                missing.append("complete_line_amounts")
            if sub is None:
                missing.append("subtotal")
            checks.append(FinancialCheckResult(
                check_id="invoice_lines_vs_subtotal", outcome="not_evaluable", currency=currency,
                tolerance=tol, operands_missing=missing,
            ))

        # 3. Subtotal - discounts + tax == invoice_total
        tot, _ = _money_amount(payload.invoice_total)
        tax, _ = _money_amount(payload.tax)
        if strict_list_semantics:
            obs_discs, _, has_unresolved_disc = _classify_money_field_list(payload.discounts)
            has_unresolved_tax = payload.tax.status in ("unreadable", "ambiguous", "conflicting")
            if sub is not None and tot is not None and not has_unresolved_disc and not has_unresolved_tax:
                calc_total = sub
                for d in obs_discs:
                    calc_total = calc_total + d if d < 0 else calc_total - d
                if tax is not None:
                    calc_total += tax
                compare_amounts("invoice_subtotal_to_total", "invoice_total", tot, calc_total,
                                ["subtotal", "discounts", "tax", "invoice_total"])
            else:
                missing = [k for k, v in (("subtotal", sub), ("invoice_total", tot)) if v is None]
                if has_unresolved_disc:
                    missing.append("unresolved_discount")
                if has_unresolved_tax:
                    missing.append("unresolved_tax")
                checks.append(FinancialCheckResult(
                    check_id="invoice_subtotal_to_total", outcome="not_evaluable", currency=currency,
                    tolerance=tol, operands_missing=missing or ["discounts"],
                ))
        else:
            disc_vals = [_money_amount(d)[0] for d in payload.discounts]
            if sub is not None and tot is not None and all(v is not None for v in disc_vals):
                calc_total = sub
                for d in disc_vals:
                    assert d is not None
                    calc_total = calc_total + d if d < 0 else calc_total - d
                if tax is not None:
                    calc_total += tax
                compare_amounts("invoice_subtotal_to_total", "invoice_total", tot, calc_total,
                                ["subtotal", "discounts", "tax", "invoice_total"])
            else:
                missing = [k for k, v in (("subtotal", sub), ("invoice_total", tot)) if v is None]
                checks.append(FinancialCheckResult(
                    check_id="invoice_subtotal_to_total", outcome="not_evaluable", currency=currency,
                    tolerance=tol, operands_missing=missing or ["discounts"],
                ))

        # 4. invoice_total - amount_paid == outstanding_amount
        paid, _ = _money_amount(payload.amount_paid)
        outst, _ = _money_amount(payload.outstanding_amount)
        if tot is not None and paid is not None and outst is not None:
            compare_amounts("invoice_balance_reconciliation", "outstanding_amount", outst, tot - paid,
                            ["invoice_total", "amount_paid", "outstanding_amount"])
        else:
            missing = [k for k, v in (("invoice_total", tot), ("amount_paid", paid), ("outstanding_amount", outst)) if v is None]
            checks.append(FinancialCheckResult(
                check_id="invoice_balance_reconciliation", outcome="not_evaluable", currency=currency,
                tolerance=tol, operands_missing=missing,
            ))

    elif isinstance(payload, ExplanationOfBenefitsExtraction):
        billed, _ = _money_amount(payload.billed_amount)
        allowed, _ = _money_amount(payload.allowed_amount)
        insurer, _ = _money_amount(payload.insurer_contribution)
        patient, _ = _money_amount(payload.patient_responsibility)
        if billed is not None and allowed is not None:
            if allowed > billed + tol:
                checks.append(FinancialCheckResult(
                    check_id="eob_allowed_vs_billed", outcome="failed", currency=currency,
                    reported_amount=allowed, calculated_amount=billed, difference=allowed - billed,
                    tolerance=tol, operands_present=["billed_amount", "allowed_amount"],
                ))
                issues.append(ValidationIssue(
                    rule_id="eob_allowed_exceeds_billed", layer="financial_consistency", severity="warning",
                    outcome="failed", field_path="allowed_amount",
                    message="Reported allowed_amount exceeds billed_amount; review required.",
                    reported_value=format(allowed, "f"), calculated_value=format(billed, "f"),
                ))
            else:
                checks.append(FinancialCheckResult(
                    check_id="eob_allowed_vs_billed", outcome="passed", currency=currency,
                    reported_amount=allowed, calculated_amount=billed, difference=billed - allowed,
                    tolerance=tol, operands_present=["billed_amount", "allowed_amount"],
                ))
        else:
            checks.append(FinancialCheckResult(
                check_id="eob_allowed_vs_billed", outcome="not_evaluable", currency=currency, tolerance=tol,
                operands_missing=[k for k, v in (("billed_amount", billed), ("allowed_amount", allowed)) if v is None],
            ))
        if strict_list_semantics:
            _, has_nonzero_adj, has_unresolved_adj = _classify_money_field_list(payload.adjustments)
            if allowed is not None and insurer is not None and patient is not None and not has_nonzero_adj and not has_unresolved_adj:
                compare_amounts("eob_allowed_split", "allowed_amount", allowed, insurer + patient,
                                ["allowed_amount", "insurer_contribution", "patient_responsibility"])
            else:
                missing = [k for k, v in (("allowed_amount", allowed), ("insurer_contribution", insurer), ("patient_responsibility", patient)) if v is None]
                if has_unresolved_adj:
                    missing.append("unresolved_adjustment")
                elif has_nonzero_adj:
                    missing.append("explicit_adjustment_formula")
                checks.append(FinancialCheckResult(
                    check_id="eob_allowed_split", outcome="not_evaluable", currency=currency,
                    tolerance=tol, operands_missing=missing,
                ))
        else:
            if allowed is not None and insurer is not None and patient is not None and not payload.adjustments:
                compare_amounts("eob_allowed_split", "allowed_amount", allowed, insurer + patient,
                                ["allowed_amount", "insurer_contribution", "patient_responsibility"])
            else:
                missing = [k for k, v in (("allowed_amount", allowed), ("insurer_contribution", insurer), ("patient_responsibility", patient)) if v is None]
                if payload.adjustments:
                    missing.append("explicit_adjustment_formula")
                checks.append(FinancialCheckResult(
                    check_id="eob_allowed_split", outcome="not_evaluable", currency=currency,
                    tolerance=tol, operands_missing=missing,
                ))

    elif isinstance(payload, ClaimSettlementExtraction):
        approved, _ = _money_amount(payload.approved_amount)
        settled, _ = _money_amount(payload.settlement_amount)
        paid, _ = _money_amount(payload.payment_amount)
        if strict_list_semantics:
            obs_deds, _, has_unresolved_ded = _classify_money_field_list(payload.deductions)
            if approved is not None and settled is not None and not has_unresolved_ded:
                calc_set = approved
                for d in obs_deds:
                    calc_set = calc_set + d if d < 0 else calc_set - d
                compare_amounts("settlement_net_reconciliation", "settlement_amount", settled, calc_set,
                                ["approved_amount", "deductions", "settlement_amount"])
            else:
                missing = [k for k, v in (("approved_amount", approved), ("settlement_amount", settled)) if v is None]
                if has_unresolved_ded:
                    missing.append("unresolved_deduction")
                checks.append(FinancialCheckResult(
                    check_id="settlement_net_reconciliation", outcome="not_evaluable", currency=currency,
                    tolerance=tol, operands_missing=missing or ["deductions"],
                ))
        else:
            ded_vals = [_money_amount(d)[0] for d in payload.deductions]
            if approved is not None and settled is not None and all(v is not None for v in ded_vals):
                calc_set = approved
                for d in ded_vals:
                    assert d is not None
                    calc_set = calc_set + d if d < 0 else calc_set - d
                compare_amounts("settlement_net_reconciliation", "settlement_amount", settled, calc_set,
                                ["approved_amount", "deductions", "settlement_amount"])
            else:
                missing = [k for k, v in (("approved_amount", approved), ("settlement_amount", settled)) if v is None]
                checks.append(FinancialCheckResult(
                    check_id="settlement_net_reconciliation", outcome="not_evaluable", currency=currency,
                    tolerance=tol, operands_missing=missing or ["deductions"],
                ))
        if settled is not None and paid is not None:
            if paid > settled + tol:
                checks.append(FinancialCheckResult(
                    check_id="settlement_payment_vs_settled", outcome="failed", currency=currency,
                    reported_amount=paid, calculated_amount=settled, difference=paid - settled,
                    tolerance=tol, operands_present=["settlement_amount", "payment_amount"],
                ))
                issues.append(ValidationIssue(
                    rule_id="settlement_payment_exceeds_settlement", layer="financial_consistency",
                    severity="warning", outcome="failed", field_path="payment_amount",
                    message="Reported payment_amount exceeds settlement_amount; review required.",
                    reported_value=format(paid, "f"), calculated_value=format(settled, "f"),
                ))
            else:
                checks.append(FinancialCheckResult(
                    check_id="settlement_payment_vs_settled", outcome="passed", currency=currency,
                    reported_amount=paid, calculated_amount=settled, difference=abs(settled - paid),
                    tolerance=tol, operands_present=["settlement_amount", "payment_amount"],
                ))
        else:
            checks.append(FinancialCheckResult(
                check_id="settlement_payment_vs_settled", outcome="not_evaluable", currency=currency, tolerance=tol,
                operands_missing=[k for k, v in (("settlement_amount", settled), ("payment_amount", paid)) if v is None],
            ))

    return checks, issues


def _comparable_date(field: ExtractedField) -> tuple[datetime | date | None, str | None]:
    if field.status not in ("observed", "derived") or not isinstance(field.value, DateObservationValue):
        return None, None
    val = field.value
    if val.precision == "day" and val.iso_value:
        return date.fromisoformat(val.iso_value), "day"
    if val.precision == "datetime" and val.iso_value:
        return datetime.fromisoformat(val.iso_value.replace("Z", "+00:00")), "datetime"
    return None, val.precision


def _run_temporal_checks(payload) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    for path, fld in _walk_extracted_fields(payload):
        if isinstance(fld.value, DateObservationValue) and fld.value.precision == "ambiguous":
            issues.append(ValidationIssue(
                rule_id="ambiguous_date_preserved",
                layer="temporal_consistency",
                severity="warning",
                outcome="warning",
                field_path=path,
                message="Ambiguous date preserved with null iso_value; human review required.",
            ))

    def check_order(rule_id: str, start_path: str, end_path: str, start_f: ExtractedField, end_f: ExtractedField):
        s_val, s_prec = _comparable_date(start_f)
        e_val, e_prec = _comparable_date(end_f)
        if s_val is None or e_val is None:
            return
        if s_prec != e_prec:
            s_cmp = s_val.date() if isinstance(s_val, datetime) else s_val
            e_cmp = e_val.date() if isinstance(e_val, datetime) else e_val
        else:
            s_cmp, e_cmp = s_val, e_val
            if isinstance(s_cmp, datetime) and isinstance(e_cmp, datetime) and (s_cmp.tzinfo is None) != (e_cmp.tzinfo is None):
                s_cmp, e_cmp = s_cmp.replace(tzinfo=None), e_cmp.replace(tzinfo=None)
        if e_cmp < s_cmp:
            issues.append(ValidationIssue(
                rule_id=rule_id,
                layer="temporal_consistency",
                severity="warning",
                outcome="failed",
                field_path=end_path,
                message=f"Temporal inconsistency: {end_path} precedes {start_path}.",
                reported_value=end_f.value.iso_value if end_f.value else None,
                calculated_value=start_f.value.iso_value if start_f.value else None,
            ))

    if isinstance(payload, DischargeSummaryExtraction):
        check_order("discharge_before_admission", "admission_date", "discharge_date",
                    payload.admission_date, payload.discharge_date)
    elif isinstance(payload, InsuranceAuthorizationExtraction):
        check_order("auth_expiry_before_effective", "effective_date", "expiry_date",
                    payload.effective_date, payload.expiry_date)
    elif isinstance(payload, PrescriptionExtraction):
        check_order("rx_valid_until_before_from", "valid_from_date", "valid_until_date",
                    payload.valid_from_date, payload.valid_until_date)
    elif isinstance(payload, LaboratoryReportExtraction):
        check_order("lab_report_before_collection", "collection_datetime", "report_datetime",
                    payload.collection_datetime, payload.report_datetime)
    elif isinstance(payload, DiagnosticReportExtraction):
        check_order("diag_report_before_exam", "examination_date", "reporting_date",
                    payload.examination_date, payload.reporting_date)
    elif isinstance(payload, ClaimSettlementExtraction):
        check_order("payment_before_settlement_date", "settlement_date", "payment_date",
                    payload.settlement_date, payload.payment_date)

    return issues


def _routed_page_texts(extraction: ExtractionResult, route: SchemaRouteDecision) -> list[tuple[str, str]]:
    """Collect canonical (locator, text) pairs strictly within the routed logical page range."""
    spans: list[tuple[str, str]] = []
    for page in extraction.pages:
        if not (route.page_range[0] <= page.number <= route.page_range[1]) or page.status != "completed":
            continue
        seen_any = False
        for block in page.blocks:
            for line in block.lines:
                txt = " ".join(w.text for w in line.words if w.text).strip()
                if txt:
                    spans.append((line.locator, txt))
                    seen_any = True
        for table in page.tables:
            for cell in table.cells:
                txt = (cell.text or "").strip()
                if txt:
                    spans.append((cell.locator, txt))
                    seen_any = True
        if not seen_any and page.raw_text:
            spans.append((f"p{page.number}", page.raw_text))
    return spans


def _detect_document_date_convention(full_text: str) -> tuple[str | None, bool, dict[str, set[str]]]:
    """Inspect document-level source text for explicit DMY/MDY format legends and unambiguous numeric dates.

    Returns (explicit_legend, legend_conflict, unambiguous_orders_by_separator).
    """
    has_dmy = bool(_DMY_LEGEND_RE.search(full_text))
    has_mdy = bool(_MDY_LEGEND_RE.search(full_text))
    legend_conflict = has_dmy and has_mdy
    explicit_legend = None if legend_conflict else ("DMY" if has_dmy else ("MDY" if has_mdy else None))

    orders_by_sep: dict[str, set[str]] = {}
    for m in _NUMERIC_DATE_RE.finditer(full_text):
        a, sep, b, y = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        if not (1900 <= y <= 2100):
            continue
        if a > 12 and 1 <= b <= 12:
            orders_by_sep.setdefault(sep, set()).add("DMY")
        elif b > 12 and 1 <= a <= 12:
            orders_by_sep.setdefault(sep, set()).add("MDY")
    return explicit_legend, legend_conflict, orders_by_sep


def _expected_iso_for_order(a: int, b: int, y: int, order: str) -> str | None:
    month, day = (b, a) if order == "DMY" else (a, b)
    try:
        return date(y, month, day).isoformat()
    except ValueError:
        return None


def _run_deterministic_temporal_review_checks(
    payload,
    *,
    extraction: ExtractionResult,
    route: SchemaRouteDecision,
) -> list[ValidationIssue]:
    """Evidence-grounded temporal review checks (ambiguous numeric dates, convention conflicts, multi-date segments).

    Additive only: never mutates extracted field values or iso_value; never flags unambiguous ISO/partial/unambiguous
    numeric dates or numeric dates reliably resolved by consistent document-level context.
    """
    issues: list[ValidationIssue] = []
    routed_spans = _routed_page_texts(extraction, route)
    full_text = "\n".join(txt for _, txt in routed_spans)
    explicit_legend, legend_conflict, orders_by_sep = _detect_document_date_convention(full_text)

    for path, fld in _walk_extracted_fields(payload):
        if fld.status not in ("observed", "derived") or not isinstance(fld.value, DateObservationValue):
            continue
        raw = _norm(fld.value.raw_text)
        iso_day = fld.value.iso_value[:10] if (fld.value.iso_value and len(fld.value.iso_value) >= 10) else None

        # 1. Check numeric day/month/year tokens inside raw_text when model did not mark precision='ambiguous'.
        if fld.value.precision != "ambiguous":
            for m in _NUMERIC_DATE_RE.finditer(raw):
                a, sep, b, y = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
                if not (1900 <= y <= 2100):
                    continue
                if 1 <= a <= 12 and 1 <= b <= 12 and a != b:
                    if legend_conflict:
                        issues.append(ValidationIssue(
                            rule_id="deterministic_conflicting_date_convention",
                            layer="temporal_consistency",
                            severity="warning",
                            outcome="warning",
                            field_path=path,
                            message="Document specifies conflicting DMY and MDY date format legends; review required.",
                            reported_value=iso_day,
                            calculated_value=m.group(0),
                            review_origin="temporal_validation",
                        ))
                        break
                    if explicit_legend is not None:
                        expected_iso = _expected_iso_for_order(a, b, y, explicit_legend)
                        if expected_iso and iso_day and iso_day != expected_iso:
                            issues.append(ValidationIssue(
                                rule_id="deterministic_date_format_conflict",
                                layer="temporal_consistency",
                                severity="warning",
                                outcome="warning",
                                field_path=path,
                                message=f"Date iso_value contradicts explicit document {explicit_legend} legend.",
                                reported_value=iso_day,
                                calculated_value=expected_iso,
                                review_origin="temporal_validation",
                            ))
                        break
                    inferred = orders_by_sep.get(sep, set())
                    if len(inferred) > 1:
                        issues.append(ValidationIssue(
                            rule_id="deterministic_conflicting_date_convention",
                            layer="temporal_consistency",
                            severity="warning",
                            outcome="warning",
                            field_path=path,
                            message="Document contains conflicting DMY and MDY numeric dates; review required.",
                            reported_value=iso_day,
                            calculated_value=m.group(0),
                            review_origin="temporal_validation",
                        ))
                        break
                    if len(inferred) == 1:
                        inferred_order = next(iter(inferred))
                        expected_iso = _expected_iso_for_order(a, b, y, inferred_order)
                        if expected_iso and iso_day and iso_day != expected_iso:
                            issues.append(ValidationIssue(
                                rule_id="deterministic_conflicting_date_convention",
                                layer="temporal_consistency",
                                severity="warning",
                                outcome="warning",
                                field_path=path,
                                message=f"Date iso_value contradicts consistent document {inferred_order} dates.",
                                reported_value=iso_day,
                                calculated_value=expected_iso,
                                review_origin="temporal_validation",
                            ))
                        break
                    issues.append(ValidationIssue(
                        rule_id="deterministic_ambiguous_numeric_date",
                        layer="temporal_consistency",
                        severity="warning",
                        outcome="warning",
                        field_path=path,
                        message="Numeric date has ambiguous day/month order without reliable document context.",
                        reported_value=iso_day,
                        calculated_value=m.group(0),
                        review_origin="temporal_validation",
                    ))
                    break
                elif (a > 12 and 1 <= b <= 12) or (b > 12 and 1 <= a <= 12):
                    unambig_order = "DMY" if a > 12 else "MDY"
                    expected_iso = _expected_iso_for_order(a, b, y, unambig_order)
                    if expected_iso and iso_day and iso_day != expected_iso:
                        issues.append(ValidationIssue(
                            rule_id="deterministic_date_value_conflict",
                            layer="temporal_consistency",
                            severity="warning",
                            outcome="warning",
                            field_path=path,
                            message="Normalized iso_value does not match unambiguous numeric date in raw_text.",
                            reported_value=iso_day,
                            calculated_value=expected_iso,
                            review_origin="temporal_validation",
                        ))
                        break
            else:
                iso_match = _ISO_DATE_TOKEN_RE.search(raw)
                if iso_match and iso_day and iso_match.group(1) != iso_day:
                    issues.append(ValidationIssue(
                        rule_id="deterministic_date_value_conflict",
                        layer="temporal_consistency",
                        severity="warning",
                        outcome="warning",
                        field_path=path,
                        message="Normalized iso_value does not match ISO date token in raw_text.",
                        reported_value=iso_day,
                        calculated_value=iso_match.group(1),
                        review_origin="temporal_validation",
                    ))

        # 2. Check for multiple distinct calendar dates inside the same cited segment (excluding explicit ranges).
        if fld.evidence and fld.status != "conflicting":
            distinct_dates: set[str] = set()
            range_like = False
            for ev in fld.evidence:
                for seg in ev.source_text.split("|"):
                    if raw.lower() in _norm(seg).lower():
                        iso_hits = _ISO_DATE_TOKEN_RE.findall(seg)
                        distinct_dates.update(iso_hits)
                        if len(iso_hits) >= 2 and _DATE_RANGE_CONNECTOR_RE.search(seg):
                            range_like = True
            if len(distinct_dates) >= 2 and not range_like:
                issues.append(ValidationIssue(
                    rule_id="deterministic_conflicting_date",
                    layer="temporal_consistency",
                    severity="warning",
                    outcome="warning",
                    field_path=path,
                    message="Multiple distinct dates found in cited segment for single date field.",
                    reported_value=iso_day,
                    calculated_value=",".join(sorted(distinct_dates))[:160],
                    review_origin="temporal_validation",
                ))

    return issues


def _run_deterministic_source_uncertainty_checks(
    payload,
    *,
    extraction: ExtractionResult,
    route: SchemaRouteDecision,
    existing_issues: list[ValidationIssue],
) -> list[ValidationIssue]:
    """Detect explicit source-level illegibility/obscuration cues not already reflected by status='unreadable'.

    Never flags ordinary OCR documents, rotated documents, low OCR confidence alone, or missing optional fields.
    """
    issues: list[ValidationIssue] = []
    all_fields = dict(_walk_extracted_fields(payload))

    # 1. Explicit illegibility marker on evidence cited by an observed field.
    for path, fld in all_fields.items():
        if fld.status == "observed" and fld.evidence:
            for ev in fld.evidence:
                if _EXPLICIT_ILLEGIBLE_SOURCE_RE.search(ev.source_text):
                    issues.append(ValidationIssue(
                        rule_id="deterministic_unreadable_source_marker",
                        layer="observation_status",
                        severity="warning",
                        outcome="warning",
                        field_path=path,
                        message="Cited source text contains an explicit illegibility or obscuration marker.",
                        review_origin="deterministic_source_evidence",
                    ))
                    break

    # 2. Unreflected explicit illegibility marker anywhere in the routed canonical source spans.
    has_unreadable_signal = any(
        i.rule_id in ("field_unreadable", "deterministic_unreadable_source_marker")
        for i in existing_issues + issues
    ) or any(fld.status == "unreadable" for fld in all_fields.values())

    if not has_unreadable_signal:
        for locator, txt in _routed_page_texts(extraction, route):
            if _EXPLICIT_ILLEGIBLE_SOURCE_RE.search(txt):
                issues.append(ValidationIssue(
                    rule_id="deterministic_unreadable_source_span",
                    layer="observation_status",
                    severity="warning",
                    outcome="warning",
                    field_path="$",
                    message=f"Source span {locator[:60]} contains an explicit illegibility marker not flagged unreadable.",
                    review_origin="deterministic_source_evidence",
                ))
                break

    return issues


def _run_deterministic_ocr_agreement_checks(
    payload,
    *,
    extraction: ExtractionResult,
    route: SchemaRouteDecision,
) -> list[ValidationIssue]:
    """Propagate structured multi-pass OCR critical-field disagreements to review without mutating values."""
    issues: list[ValidationIssue] = []
    all_fields = dict(_walk_extracted_fields(payload))

    # Map line_locator -> list of observed/derived field paths citing that line
    line_to_fields: dict[str, list[str]] = {}
    for fpath, fld in all_fields.items():
        if fld.status in ("observed", "derived"):
            for ev in fld.evidence:
                if ev.line_locator:
                    line_to_fields.setdefault(ev.line_locator, []).append(fpath)

    for page in extraction.pages:
        if not (route.page_range[0] <= page.number <= route.page_range[1]) or page.status != "completed":
            continue
        agreement = getattr(page, "ocr_agreement", None)
        if agreement is not None and agreement.disagreements:
            for d in agreement.disagreements:
                matched_paths: list[str] = []
                if d.primary_line_locator and d.primary_line_locator in line_to_fields:
                    for fpath in line_to_fields[d.primary_line_locator]:
                        fld = all_fields[fpath]
                        # Narrow match: check if this field's cited text or stringified value relates to primary_text
                        if not d.primary_text or any(d.primary_text.lower() in ev.source_text.lower() for ev in fld.evidence):
                            matched_paths.append(fpath)
                target_path = matched_paths[0] if matched_paths else "$"
                # If the matched field was ALREADY marked unreadable or conflicting by the model, preserve model status too
                rule_id = (
                    "deterministic_ocr_missing_critical_token"
                    if d.agreement_status in ("missing_in_primary", "missing_in_secondary")
                    else "deterministic_ocr_pass_disagreement"
                )
                issues.append(ValidationIssue(
                    rule_id=rule_id,
                    layer="observation_status",
                    severity="warning",
                    outcome="warning",
                    field_path=target_path[:160],
                    message=d.material_uncertainty_reason[:160],
                    reported_value=(d.primary_text or "missing")[:160],
                    calculated_value=(d.secondary_text or "missing")[:160],
                    review_origin="deterministic_source_evidence",
                ))
        elif "ocr_pass_disagreement" in page.warnings:
            issues.append(ValidationIssue(
                rule_id="deterministic_ocr_pass_disagreement",
                layer="observation_status",
                severity="warning",
                outcome="warning",
                field_path="$",
                message=f"Page {page.number} reported ocr_pass_disagreement warning; human review required.",
                review_origin="deterministic_source_evidence",
            ))

    return issues


def _run_deterministic_prescription_safety_checks(
    payload: PrescriptionExtraction,
    *,
    extraction: ExtractionResult,
    route: SchemaRouteDecision,
) -> list[ValidationIssue]:
    """Generalized deterministic clinical completeness & safety checks for prescription instructions.

    Distinguishes literal text observation from clinical dosing completeness without inventing dosages,
    recommending replacement regimens, diagnosing conditions, or hardcoding record IDs / exact sentences.
    Preserves all extracted text and provenance verbatim and routes materially uncertain cases to human review.
    """
    issues: list[ValidationIssue] = []

    for med in payload.medications:
        med_prefix = f"medications[{med.item_index - 1}]"
        admin_text = (
            _norm(med.administration_instructions.value)
            if med.administration_instructions.status in ("observed", "derived")
            and isinstance(med.administration_instructions.value, str)
            else ""
        )
        structured_parts: list[str] = []
        for fld in (med.dosage, med.dosage_unit, med.route, med.frequency, med.duration):
            if fld.status in ("observed", "derived") and isinstance(fld.value, str) and fld.value.strip():
                structured_parts.append(_norm(fld.value))

        cited_texts: list[str] = []
        for fld in (
            med.medication_name_as_written,
            med.strength,
            med.dosage,
            med.dosage_unit,
            med.route,
            med.frequency,
            med.duration,
            med.administration_instructions,
        ):
            for ev in fld.evidence:
                if ev.source_text:
                    cited_texts.append(_norm(ev.source_text))

        instruction_text = _norm(" ".join(p for p in [admin_text, *structured_parts] if p))
        if not instruction_text and med.administration_instructions.evidence:
            instruction_text = _norm(" ".join(ev.source_text for ev in med.administration_instructions.evidence))

        # 1 & 2. Unbounded PRN and/or unbounded dose range checks (with matched negative controls for bounded PRN/ranges).
        if instruction_text:
            has_prn = bool(_RX_PRN_RE.search(instruction_text))
            has_range = bool(_RX_DOSE_RANGE_RE.search(instruction_text))
            has_freq = bool(_RX_FREQUENCY_RE.search(instruction_text)) or (
                med.frequency.status in ("observed", "derived")
                and isinstance(med.frequency.value, str)
                and bool(med.frequency.value.strip())
                and not _RX_VAGUE_FREQ_RE.search(med.frequency.value)
            )
            has_max = bool(_RX_MAX_CEILING_RE.search(instruction_text))
            has_cond = bool(_RX_CONDITIONAL_CRITERION_RE.search(instruction_text))
            has_vague_trigger = bool(_RX_VAGUE_PRN_TRIGGER_RE.search(instruction_text))

            if has_prn:
                if (not has_freq) or (not has_max and (has_range or has_vague_trigger)):
                    issues.append(ValidationIssue(
                        rule_id="deterministic_rx_incomplete_prn_instruction",
                        layer="cross_field_consistency",
                        severity="warning",
                        outcome="warning",
                        field_path=f"{med_prefix}.administration_instructions",
                        message="PRN medication instruction lacks explicit dosing interval, maximum ceiling, or specific clinical trigger; human review required.",
                        review_origin="deterministic_source_evidence",
                    ))

            if has_range:
                if (not has_freq) or (not (has_max or has_cond)):
                    issues.append(ValidationIssue(
                        rule_id="deterministic_rx_ambiguous_dose_range",
                        layer="cross_field_consistency",
                        severity="warning",
                        outcome="warning",
                        field_path=f"{med_prefix}.administration_instructions",
                        message="Medication dose range lacks explicit interval, maximum daily limit, or conditional dosing criterion; human review required.",
                        review_origin="deterministic_source_evidence",
                    ))

            # 3. Missing dose unit.
            missing_unit = bool(_RX_MISSING_UNIT_VERB_RE.search(instruction_text))
            if not missing_unit and med.dosage.status in ("observed", "derived") and isinstance(med.dosage.value, str):
                if (
                    re.fullmatch(r"\d+(?:\.\d+)?(?:\s*(?:to|or|-|–)\s*\d+(?:\.\d+)?)?", med.dosage.value.strip())
                    and med.dosage_unit.status not in ("observed", "derived")
                    and not _RX_DOSE_UNIT_RE.search(admin_text)
                ):
                    missing_unit = True
            if missing_unit:
                issues.append(ValidationIssue(
                    rule_id="deterministic_rx_missing_dose_unit",
                    layer="cross_field_consistency",
                    severity="warning",
                    outcome="warning",
                    field_path=f"{med_prefix}.dosage",
                    message="Numeric medication dose is missing an explicit dose unit; human review required.",
                    review_origin="deterministic_source_evidence",
                ))

            # 4. Unclear or missing dosing frequency (non-PRN or vague frequency phrases like 'as directed').
            is_vague_freq = bool(_RX_VAGUE_FREQ_RE.search(instruction_text))
            if is_vague_freq or (not has_freq and not has_prn):
                issues.append(ValidationIssue(
                    rule_id="deterministic_rx_unclear_frequency",
                    layer="cross_field_consistency",
                    severity="warning",
                    outcome="warning",
                    field_path=f"{med_prefix}.frequency",
                    message="Medication administration frequency is missing or non-specific; human review required.",
                    review_origin="deterministic_source_evidence",
                ))

            # 5. Missing material administration route (for injectables, liquids, drops, solutions without route).
            has_explicit_route = (
                med.route.status in ("observed", "derived") and isinstance(med.route.value, str) and bool(med.route.value.strip())
            ) or bool(_RX_EXPLICIT_ROUTE_RE.search(instruction_text))
            has_implied_form = bool(_RX_ROUTE_IMPLIED_FORM_RE.search(instruction_text))
            needs_route = bool(_RX_ROUTE_REQUIRED_FORM_RE.search(instruction_text))
            if needs_route and not has_explicit_route and not has_implied_form:
                issues.append(ValidationIssue(
                    rule_id="deterministic_rx_missing_material_route",
                    layer="cross_field_consistency",
                    severity="warning",
                    outcome="warning",
                    field_path=f"{med_prefix}.route",
                    message="Medication dosage form requires an explicit administration route not documented in instructions; human review required.",
                    review_origin="deterministic_source_evidence",
                ))

            # 6. Conflicting medication directions (contradictory routes or contradictory non-taper frequencies).
            matched_routes = [name for name, pat in _RX_ROUTE_CONFLICT_GROUPS if pat.search(instruction_text)]
            matched_freqs = [name for name, pat in _RX_FREQ_CONFLICT_PATTERNS if pat.search(instruction_text)]
            has_route_conflict = len(matched_routes) >= 2
            has_freq_conflict = len(matched_freqs) >= 2 and not _RX_TAPER_CONNECTOR_RE.search(instruction_text)
            if has_route_conflict or has_freq_conflict:
                issues.append(ValidationIssue(
                    rule_id="deterministic_rx_conflicting_instructions",
                    layer="cross_field_consistency",
                    severity="warning",
                    outcome="warning",
                    field_path=f"{med_prefix}.administration_instructions",
                    message="Conflicting dosing routes or frequencies detected in medication instructions; human review required.",
                    review_origin="deterministic_source_evidence",
                ))

        # 7. Unreadable or OCR-corrupted dosage/strength in cited evidence or instructions.
        check_pool = [*cited_texts, *( [instruction_text] if instruction_text else [] )]
        if any(_RX_CORRUPTED_DOSAGE_RE.search(txt) for txt in check_pool):
            issues.append(ValidationIssue(
                rule_id="deterministic_rx_unreadable_dosage_or_strength",
                layer="cross_field_consistency",
                severity="warning",
                outcome="warning",
                field_path=f"{med_prefix}.strength",
                message="Medication strength or dosage contains unreadable or OCR-corrupted characters in source evidence; human review required.",
                review_origin="deterministic_source_evidence",
            ))

    return issues


def infer_issue_review_origin(issue: ValidationIssue) -> ReviewDecisionOrigin:
    """Deterministically attribute any ValidationIssue to its canonical review-decision origin."""
    if issue.review_origin is not None:
        return issue.review_origin
    if issue.rule_id in (
        "field_unreadable",
        "field_conflicting",
        "field_ambiguous",
        "ambiguous_date_preserved",
        "ambiguous_medication_instruction",
    ):
        return "model_predicted_uncertainty"
    if issue.rule_id in (
        "deterministic_unreadable_source_marker",
        "deterministic_unreadable_source_span",
        "deterministic_ocr_pass_disagreement",
        "deterministic_ocr_missing_critical_token",
        "deterministic_rx_incomplete_prn_instruction",
        "deterministic_rx_ambiguous_dose_range",
        "deterministic_rx_missing_dose_unit",
        "deterministic_rx_unclear_frequency",
        "deterministic_rx_missing_material_route",
        "deterministic_rx_conflicting_instructions",
        "deterministic_rx_unreadable_dosage_or_strength",
    ):
        return "deterministic_source_evidence"
    if issue.layer in ("json_structural", "category_schema") or issue.rule_id in (
        "missing_required_core_field",
        "empty_required_core_list",
    ):
        return "schema_validation"
    if issue.layer == "financial_consistency":
        return "financial_validation"
    if issue.layer == "temporal_consistency":
        return "temporal_validation"
    if issue.layer == "evidence_provenance":
        return "evidence_verification"
    return "deterministic_source_evidence"


def summarize_review_origins(result: StructuredValidationResult | None) -> list[ReviewDecisionOrigin]:
    """Return sorted unique review-decision origins for all warning/error issues on a validation result."""
    if result is None:
        return ["schema_validation"]
    origins: set[ReviewDecisionOrigin] = set()
    for issue in result.issues:
        if issue.severity in ("warning", "error"):
            origins.add(infer_issue_review_origin(issue))
    return sorted(origins)


def validate_structured_payload(
    raw_payload: bytes | str | dict,
    *,
    extraction: ExtractionResult,
    classification: DocumentClassificationResult,
    route: SchemaRouteDecision,
    model_metadata: ModelExecutionMetadata | None = None,
    config: ValidationConfig | None = None,
) -> tuple[StructuredExtractionEnvelope | None, StructuredValidationResult]:
    """Run all 8 deterministic validation layers without mutating source values or persistent state."""
    started = perf_counter()
    cfg = config or ValidationConfig()
    meta = model_metadata or ModelExecutionMetadata(execution_mode="fixture_supplied")
    layers: list[str] = []
    issues: list[ValidationIssue] = []

    compat_key = structured_compatibility_key(
        source_sha256=extraction.source_sha256,
        extraction_compatibility_key=extraction.compatibility_key,
        classification_compatibility_key=classification.classification_compatibility_key,
        logical_group_index=route.logical_group_index,
        page_range=route.page_range,
        category=route.category,
        schema_version=route.schema_version or "none",
        validation_config_version=cfg.validation_config_version,
        model_metadata=meta,
    )

    def finalize_result(envelope, review_status, valid, fin_checks=(), ev_checked=0, ev_verified=0, ev_failed=0):
        attributed_issues = [
            i if i.review_origin is not None else i.model_copy(update={"review_origin": infer_issue_review_origin(i)})
            for i in issues
        ]
        return envelope, StructuredValidationResult(
            document_id=extraction.document_id,
            source_sha256=extraction.source_sha256,
            logical_group_index=route.logical_group_index,
            page_range=route.page_range,
            category=route.category,
            schema_version=route.schema_version or "none",
            validation_config_version=cfg.validation_config_version,
            structured_compatibility_key=compat_key,
            review_status=review_status,
            valid=valid,
            layers_checked=layers,
            issues=attributed_issues,
            financial_checks=list(fin_checks),
            evidence_checked=ev_checked,
            evidence_verified=ev_verified,
            evidence_failed=ev_failed,
            milliseconds=(perf_counter() - started) * 1000,
        )

    # Gate: route must be eligible and match extraction/classification identities.
    if (
        not route.eligible
        or route.category not in SCHEMA_REGISTRY
        or route.document_id != extraction.document_id
        or route.source_sha256 != extraction.source_sha256
        or route.extraction_compatibility_key != extraction.compatibility_key
        or route.classification_compatibility_key != classification.classification_compatibility_key
    ):
        issues.append(ValidationIssue(
            rule_id="route_ineligible_or_mismatched",
            layer="review_policy",
            severity="error",
            outcome="failed",
            field_path="$",
            message=f"Schema route withheld or mismatched ({route.withheld_reason or 'identity_mismatch'}).",
        ))
        return finalize_result(None, "withheld", False)

    # Layer A: Strict JSON & structural validation (duplicate keys, NaN/Infinity, payload bounds).
    layers.append("json_structural")
    parsed, parse_err = _strict_parse_json(raw_payload, cfg.max_payload_bytes)
    if parse_err is not None or parsed is None:
        issues.append(ValidationIssue(
            rule_id=f"json_{parse_err}",
            layer="json_structural",
            severity="error",
            outcome="failed",
            field_path="$",
            message=f"JSON structural validation failed: {parse_err}.",
        ))
        return finalize_result(None, "rejected", False)

    # Layer B: Category-specific Pydantic schema validation (extra="forbid", strict types).
    layers.append("category_schema")
    entry = SCHEMA_REGISTRY[route.category]
    try:
        payload = entry.model_cls.model_validate(parsed)
    except ValidationError as exc:
        for err in exc.errors()[:20]:
            loc = ".".join(str(p) for p in err.get("loc", ())) or "$"
            err_type = str(err.get("type", "validation_error"))
            issues.append(ValidationIssue(
                rule_id=f"schema_{err_type}",
                layer="category_schema",
                severity="error",
                outcome="failed",
                field_path=loc[:160],
                message=f"Schema validation error ({err_type}) at {loc[:80]}.",
            ))
        return finalize_result(None, "rejected", False)

    # Layer C: Field observation-status & required core field checks.
    layers.append("observation_status")
    for path, fld in _walk_extracted_fields(payload):
        if fld.status == "unreadable":
            issues.append(ValidationIssue(
                rule_id="field_unreadable", layer="observation_status", severity="warning",
                outcome="warning", field_path=path, message="Field marked unreadable; review required.",
            ))
        elif fld.status == "conflicting":
            issues.append(ValidationIssue(
                rule_id="field_conflicting", layer="observation_status", severity="warning",
                outcome="warning", field_path=path, message="Conflicting source observations preserved; review required.",
            ))
        elif fld.status == "ambiguous":
            issues.append(ValidationIssue(
                rule_id="field_ambiguous", layer="observation_status", severity="warning",
                outcome="warning", field_path=path, message="Ambiguous source observation; review required.",
            ))

    for req_field in entry.required_core_fields:
        val = getattr(payload, req_field, None)
        if isinstance(val, ExtractedField) and val.status in ("not_found", "not_applicable"):
            issues.append(ValidationIssue(
                rule_id="missing_required_core_field", layer="observation_status", severity="warning",
                outcome="warning", field_path=req_field,
                message=f"Required core category field '{req_field}' is {val.status}.",
            ))
        elif isinstance(val, list) and not val:
            issues.append(ValidationIssue(
                rule_id="empty_required_core_list", layer="observation_status", severity="warning",
                outcome="warning", field_path=req_field,
                message=f"Required core list '{req_field}' is empty.",
            ))

    # Layer D: Evidence locator, canonical source-text, and value-support provenance validation.
    layers.append("evidence_provenance")
    page_indices = _build_page_indices(extraction)
    ev_checked = 0
    ev_verified = 0
    ev_failed = 0
    all_field_map = dict(_walk_extracted_fields(payload))

    for path, fld in all_field_map.items():
        if fld.status == "derived" and fld.derivation is not None:
            for op_path in fld.derivation.operand_paths:
                if op_path not in all_field_map:
                    issues.append(ValidationIssue(
                        rule_id="derivation_operand_not_found",
                        layer="evidence_provenance",
                        severity="error",
                        outcome="failed",
                        field_path=path,
                        message=f"Derived field references unknown operand_path '{op_path[:80]}'.",
                    ))
                elif all_field_map[op_path].status not in ("observed", "derived"):
                    issues.append(ValidationIssue(
                        rule_id="derivation_operand_unavailable",
                        layer="evidence_provenance",
                        severity="warning",
                        outcome="warning",
                        field_path=path,
                        message=f"Derived field operand '{op_path[:80]}' is {all_field_map[op_path].status}.",
                    ))
        valid_sources: list[str] = []
        for ev in fld.evidence:
            ev_checked += 1
            ev_issues = _validate_single_evidence(
                ev, field_path=path, extraction=extraction, route=route, page_indices=page_indices
            )
            if ev_issues:
                ev_failed += 1
                issues.extend(ev_issues)
            else:
                ev_verified += 1
                valid_sources.append(ev.source_text)

        for alt_idx, alt in enumerate(fld.alternatives):
            for ev in alt.evidence:
                ev_checked += 1
                ev_issues = _validate_single_evidence(
                    ev, field_path=f"{path}.alternatives[{alt_idx}]",
                    extraction=extraction, route=route, page_indices=page_indices,
                )
                if ev_issues:
                    ev_failed += 1
                    issues.extend(ev_issues)
                else:
                    ev_verified += 1

        if fld.status == "observed" and valid_sources:
            if not any(
                _value_supported_by_source(
                    fld.value,
                    src,
                    strict_numeric=cfg.enable_strict_numeric_completeness,
                )
                for src in valid_sources
            ):
                ev_failed += 1
                issues.append(ValidationIssue(
                    rule_id="evidence_value_unsupported",
                    layer="evidence_provenance",
                    severity="error",
                    outcome="failed",
                    field_path=path,
                    message="Cited evidence exists but does not support the extracted observed value.",
                ))

    # Layer E: Financial consistency (currency-aware Decimal checks).
    layers.append("financial_consistency")
    fin_checks, fin_issues = _run_financial_checks(
        payload,
        cfg.decimal_tolerance,
        strict_list_semantics=cfg.enable_strict_financial_list_semantics,
    )
    issues.extend(fin_issues)

    # Layer F: Temporal & date-precision consistency.
    layers.append("temporal_consistency")
    issues.extend(_run_temporal_checks(payload))
    if cfg.enable_deterministic_review_routing:
        issues.extend(_run_deterministic_temporal_review_checks(payload, extraction=extraction, route=route))

    # Layer G: Cross-field & clinical-source integrity.
    layers.append("cross_field_consistency")
    if isinstance(payload, PrescriptionExtraction):
        for med in payload.medications:
            if med.ambiguous_instruction:
                issues.append(ValidationIssue(
                    rule_id="ambiguous_medication_instruction",
                    layer="cross_field_consistency",
                    severity="warning",
                    outcome="warning",
                    field_path=f"medications[{med.item_index - 1}]",
                    message="Ambiguous medication administration instruction flagged for review.",
                ))
        if cfg.enable_prescription_safety_routing:
            issues.extend(
                _run_deterministic_prescription_safety_checks(
                    payload,
                    extraction=extraction,
                    route=route,
                )
            )
    if cfg.enable_deterministic_review_routing:
        issues.extend(
            _run_deterministic_source_uncertainty_checks(
                payload,
                extraction=extraction,
                route=route,
                existing_issues=issues,
            )
        )
    if cfg.enable_ocr_agreement_routing:
        issues.extend(
            _run_deterministic_ocr_agreement_checks(
                payload,
                extraction=extraction,
                route=route,
            )
        )

    # Layer H: Review status determination.
    layers.append("review_policy")
    has_errors = any(i.severity == "error" for i in issues)
    has_warnings = any(i.severity == "warning" for i in issues)

    envelope = StructuredExtractionEnvelope(
        document_id=extraction.document_id,
        source_sha256=extraction.source_sha256,
        logical_group_index=route.logical_group_index,
        page_range=route.page_range,
        category=route.category,
        extraction_compatibility_key=extraction.compatibility_key,
        classification_compatibility_key=classification.classification_compatibility_key,
        structured_compatibility_key=compat_key,
        model_metadata=meta,
        payload=payload,
    )

    if has_errors:
        return None, finalize_result(None, "rejected", False, fin_checks, ev_checked, ev_verified, ev_failed)[1]
    review_status = "review_required" if has_warnings else "validated"
    return finalize_result(envelope, review_status, True, fin_checks, ev_checked, ev_verified, ev_failed)
