"""Bounded multi-pass OCR critical-token alignment and disagreement signaling (Phase 9.4N).

Reuses the existing Block/Line/Word/Box contracts from app.schemas.document_extraction.
Never hardcodes document IDs, entity names, or gold annotations, and never silently replaces
primary OCR output with secondary OCR output.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from typing import Literal

from app.schemas.document_extraction import (
    Block,
    Box,
    OcrFieldDisagreement,
    Word,
)

TokenClass = Literal["identifier", "monetary", "date", "lab_measurement", "critical_numeric"]

_BENIGN_OUTER_PUNCT = ",;:()[]{}'\""
_CURRENCY_CODES = frozenset({"USD", "EUR", "GBP", "AED", "SAR", "CAD", "AUD", "INR", "CHF", "JPY"})
_LAB_UNIT_RE = re.compile(r"^(?:%|mg/dl|g/dl|mmol/l|meq/l|u/l|iu/l|ng/ml|pg/ml|ml/min(?:/1\.73m2)?|kpa|mmhg|mg|ml|mcg)$", re.I)
_COMPARATOR_TOKENS = frozenset({"<", "<=", ">", ">=", "~"})

_ISO_DATE_RE = re.compile(r"^\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?$")
_NUM_DATE_RE = re.compile(r"^\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}$")
_MONEY_RE = re.compile(r"^[+-]?[$€£]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,4})$")
_SIGNED_OR_CURRENCY_NUM_RE = re.compile(r"^(?:[$€£][+-]?|[+-][$€£]?)\d+(?:,\d{3})*(?:\.\d{1,4})?$")
_PLAIN_NUM_RE = re.compile(r"^[+-]?\d+(?:,\d{3})*(?:\.\d{1,4})?%?$")
_IDENTIFIER_RE = re.compile(
    r"^(?:[A-Za-z0-9]{2,8}(?:[-/][A-Za-z0-9]{1,10})+|\#?\d{5,}|[A-Za-z]{2,6}\d{3,}[A-Za-z0-9-]*)$"
)

_CONFUSABLE_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("O", "0"), ("0", "O"),
    ("I", "1"), ("1", "I"),
    ("L", "1"), ("1", "L"),
    ("S", "5"), ("5", "S"),
    ("B", "8"), ("8", "B"),
    ("Z", "2"), ("2", "Z"),
    ("G", "6"), ("6", "G"),
    ("Q", "0"), ("0", "Q"),
    ("E", "0"), ("0", "E"),
    ("@", "0"), ("0", "@"),
})


def _strip_outer(text: str) -> str:
    return text.strip().strip(_BENIGN_OUTER_PUNCT)


def classify_critical_token(
    text: str,
    *,
    prev_text: str | None = None,
    next_text: str | None = None,
) -> TokenClass | None:
    """Classify a token as a financially/clinically critical value, or None for ordinary prose."""
    core = _strip_outer(text)
    if not core or not any(ch.isdigit() for ch in core):
        return None
    if _ISO_DATE_RE.fullmatch(core) or _NUM_DATE_RE.fullmatch(core):
        return "date"
    if _MONEY_RE.fullmatch(core) or _SIGNED_OR_CURRENCY_NUM_RE.fullmatch(core):
        return "monetary"
    if prev_text and _strip_outer(prev_text).upper() in _CURRENCY_CODES and _PLAIN_NUM_RE.fullmatch(core):
        return "monetary"
    if prev_text and _strip_outer(prev_text) in _COMPARATOR_TOKENS and _PLAIN_NUM_RE.fullmatch(core):
        return "lab_measurement"
    if next_text and _LAB_UNIT_RE.fullmatch(_strip_outer(next_text)) and _PLAIN_NUM_RE.fullmatch(core):
        return "lab_measurement"
    if core.endswith("%") and _PLAIN_NUM_RE.fullmatch(core):
        return "lab_measurement"
    if _IDENTIFIER_RE.fullmatch(core) and any(ch.isdigit() for ch in core):
        # Avoid matching ordinary 1-4 digit counts or years without prefix/separator.
        if "-" in core or "/" in core or any(ch.isalpha() for ch in core) or len(core.lstrip("#")) >= 5:
            return "identifier"
    # Catch OCR-corrupted numeric/decimal tokens containing embedded symbols (e.g. "-40.e0", "6@", "2026-@5-19")
    if re.search(r"\d", core) and re.search(r"[@$€£.]|-", core) and len(core) >= 2:
        if "-" in core and len(core) >= 8 and core[:4].isdigit():
            return "date"
        return "critical_numeric"
    return None


def has_low_confidence_critical_token(blocks: list[Block], *, threshold: float = 85.0) -> bool:
    """Return True if any critical token in primary OCR blocks has raw confidence below threshold."""
    for block in blocks:
        for line in block.lines:
            words = line.words
            for idx, word in enumerate(words):
                prev_t = words[idx - 1].text if idx > 0 else None
                next_t = words[idx + 1].text if idx + 1 < len(words) else None
                if classify_critical_token(word.text, prev_text=prev_t, next_text=next_t) is not None:
                    if word.raw_ocr_confidence is not None and word.raw_ocr_confidence < threshold:
                        return True
    return False


def _parse_decimal_opt(text: str) -> Decimal | None:
    cleaned = _strip_outer(text).lstrip("$€£").replace(",", "").rstrip("%").strip()
    if not cleaned or not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", cleaned):
        return None
    try:
        d = Decimal(cleaned)
        return d if d.is_finite() else None
    except InvalidOperation:
        return None


def _is_plausible_token(text: str, token_class: TokenClass) -> bool:
    """Return True if token is syntactically plausible for its class (no OCR garble chars or impossible dates)."""
    core = _strip_outer(text)
    if not core or any(ch in "@#?~^*|\\{}" for ch in core):
        return False
    if token_class == "date":
        m_iso = re.fullmatch(r"(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?", core)
        if m_iso:
            y, mo = int(m_iso.group(1)), int(m_iso.group(2))
            dy = int(m_iso.group(3)) if m_iso.group(3) else 1
            return 1900 <= y <= 2100 and 1 <= mo <= 12 and 1 <= dy <= 31
        m_num = re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})", core)
        if m_num:
            a, b = int(m_num.group(1)), int(m_num.group(2))
            return (1 <= a <= 31 and 1 <= b <= 12) or (1 <= a <= 12 and 1 <= b <= 31)
        return False
    if token_class in ("monetary", "lab_measurement"):
        return _parse_decimal_opt(core) is not None
    if token_class == "identifier":
        return bool(re.fullmatch(r"[A-Za-z0-9#][A-Za-z0-9/\-]*", core)) and any(ch.isdigit() for ch in core)
    return _parse_decimal_opt(core) is not None


def _normalize_for_agreement(text: str, token_class: TokenClass) -> str:
    cleaned = _strip_outer(text)
    if token_class in ("monetary", "lab_measurement", "critical_numeric"):
        # Normalize currency symbol spacing and commas while strictly preserving signs, digits, and decimals.
        cleaned = re.sub(r"\s+", "", cleaned).replace(",", "")
        return cleaned.upper()
    # Case-insensitive comparison preserves all digits, letters, hyphens, slashes, and catches O/0, I/1, 9/0, etc.
    return re.sub(r"\s+", "", cleaned).upper()


def _union_boxes(boxes: list[Box]) -> Box | None:
    if not boxes:
        return None
    return Box(
        x0=min(b.x0 for b in boxes),
        y0=min(b.y0 for b in boxes),
        x1=max(b.x1 for b in boxes),
        y1=max(b.y1 for b in boxes),
    )


def _vertically_aligned(a: Box, b: Box) -> bool:
    overlap_y = min(a.y1, b.y1) - max(a.y0, b.y0)
    min_h = max(1.0, min(a.y1 - a.y0, b.y1 - b.y0))
    if overlap_y / min_h >= 0.30:
        return True
    cy_a = 0.5 * (a.y0 + a.y1)
    cy_b = 0.5 * (b.y0 + b.y1)
    return abs(cy_a - cy_b) <= max(12.0, 0.65 * max(a.y1 - a.y0, b.y1 - b.y0))


def _horizontally_aligned(a: Box, b: Box) -> bool:
    overlap_x = min(a.x1, b.x1) - max(a.x0, b.x0)
    if overlap_x > 0:
        return True
    # Allow tiny sub-pixel / affine-rounding gap (<= 6px) only when center is close
    gap = max(a.x0 - b.x1, b.x0 - a.x1)
    return gap <= 6.0


def _horizontal_overlap_ratio(a: Box, b: Box) -> float:
    overlap_x = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    min_w = max(1.0, min(a.x1 - a.x0, b.x1 - b.x0))
    return overlap_x / min_w


def _classify_disagreement_kinds(norm_a: str, norm_b: str) -> tuple[list[str], list[str]]:
    kinds: list[str] = []
    diffs: list[str] = []

    # Sign conflict
    sign_a = norm_a.startswith("-")
    sign_b = norm_b.startswith("-")
    if sign_a != sign_b:
        kinds.append("sign_conflict")
        diffs.append(f"sign:'{'-' if sign_a else '+'}'->'{'-' if sign_b else '+'}'")

    # Decimal change
    if ("." in norm_a) != ("." in norm_b):
        kinds.append("decimal_change")
        diffs.append("decimal_separator_mismatch")
    elif "." in norm_a and "." in norm_b:
        if len(norm_a.split(".", 1)[1]) != len(norm_b.split(".", 1)[1]):
            kinds.append("decimal_change")
            diffs.append("decimal_scale_mismatch")

    digits_a = [ch for ch in norm_a if ch.isdigit()]
    digits_b = [ch for ch in norm_b if ch.isdigit()]
    if len(digits_a) != len(digits_b):
        kinds.append("missing_digit")
        diffs.append(f"digit_count:{len(digits_a)}->{len(digits_b)}")

    if len(norm_a) == len(norm_b):
        mismatches = [(idx, ca, cb) for idx, (ca, cb) in enumerate(zip(norm_a, norm_b)) if ca != cb]
        for idx, ca, cb in mismatches[:6]:
            diffs.append(f"pos{idx}:'{ca}'->'{cb}'")
            if (ca, cb) in _CONFUSABLE_PAIRS and "confusable_char_substitution" not in kinds:
                kinds.append("confusable_char_substitution")
        if len(mismatches) == 1 and mismatches[0][1].isdigit() and mismatches[0][2].isdigit():
            kinds.append("single_digit_substitution")
    else:
        diffs.append(f"len:{len(norm_a)}->{len(norm_b)}")

    if not kinds:
        kinds.append("critical_value_conflict")
    return sorted(set(kinds)), diffs


def _extract_critical_entries(blocks: list[Block]) -> list[dict]:
    entries: list[dict] = []
    for block in blocks:
        for line in block.lines:
            words = line.words
            idx = 0
            while idx < len(words):
                w = words[idx]
                prev_t = words[idx - 1].text if idx > 0 else None
                next_t = words[idx + 1].text if idx + 1 < len(words) else None
                # Merge isolated leading '-' with immediately adjacent numeric token on same line
                if w.text.strip() == "-" and next_t is not None and _PLAIN_NUM_RE.fullmatch(_strip_outer(next_t)):
                    w_next = words[idx + 1]
                    if w.box and w_next.box and (w_next.box.x0 - w.box.x1) <= 14.0:
                        combined_text = f"-{w_next.text}"
                        tclass = classify_critical_token(
                            combined_text,
                            prev_text=prev_t,
                            next_text=words[idx + 2].text if idx + 2 < len(words) else None,
                        )
                        if tclass is not None:
                            confs = [c for c in (w.raw_ocr_confidence, w_next.raw_ocr_confidence) if c is not None]
                            entries.append({
                                "line_locator": line.locator,
                                "word_locator": w_next.locator,
                                "text": combined_text,
                                "token_class": tclass,
                                "box": _union_boxes([w.box, w_next.box]),
                                "confidence": min(confs) if confs else None,
                            })
                            idx += 2
                            continue
                tclass = classify_critical_token(w.text, prev_text=prev_t, next_text=next_t)
                if tclass is not None:
                    entries.append({
                        "line_locator": line.locator,
                        "word_locator": w.locator,
                        "text": w.text,
                        "token_class": tclass,
                        "box": w.box,
                        "confidence": w.raw_ocr_confidence,
                    })
                idx += 1
    return entries


def compare_ocr_passes(
    primary_blocks: list[Block],
    secondary_blocks: list[Block],
) -> tuple[int, int, list[OcrFieldDisagreement]]:
    """Compare critical tokens between primary and secondary OCR passes strictly on aligned regions.

    Returns (aligned_regions_compared, agreed_critical_tokens, disagreements).
    Never compares unrelated rows/columns; preserves both candidate readings on disagreement.
    """
    primary_entries = _extract_critical_entries(primary_blocks)
    sec_words: list[tuple[str, Word]] = [
        (line.locator, w)
        for block in secondary_blocks
        for line in block.lines
        for w in line.words
        if w.box is not None and w.text.strip() != "|"
    ]

    compared = 0
    agreed = 0
    disagreements: list[OcrFieldDisagreement] = []
    matched_sec_locators: set[str] = set()

    for p in primary_entries:
        pbox: Box | None = p["box"]
        if pbox is None:
            continue
        # Find secondary words aligned to this exact source bounding box (never crossing pipe separators or rows).
        overlapping = [
            w for _, w in sec_words
            if w.box is not None
            and _vertically_aligned(pbox, w.box)
            and _horizontally_aligned(pbox, w.box)
            and (
                _horizontal_overlap_ratio(pbox, w.box) >= 0.25
                or (w.text.strip() in ("-", ".", "$", "€", "£") and _horizontally_aligned(pbox, w.box))
            )
        ]
        if not overlapping:
            # Check if secondary pass emitted nothing at all in this aligned region.
            compared += 1
            norm_p = _normalize_for_agreement(p["text"], p["token_class"])
            disagreements.append(
                OcrFieldDisagreement(
                    agreement_status="missing_in_secondary",
                    token_class=p["token_class"],
                    primary_line_locator=p["line_locator"],
                    primary_word_locator=p["word_locator"],
                    primary_text=p["text"],
                    secondary_text=None,
                    primary_confidence=p["confidence"],
                    secondary_confidence=None,
                    normalized_primary=norm_p,
                    normalized_secondary=None,
                    source_box=pbox,
                    disagreement_kinds=["missing_in_secondary_pass"],
                    char_diffs=[],
                    material_uncertainty_reason=(
                        f"Primary OCR emitted critical {p['token_class']} '{p['text']}' with no aligned secondary token."
                    ),
                )
            )
            continue

        overlapping.sort(key=lambda w: w.box.x0 if w.box else 0.0)
        # Keep only secondary tokens whose text contributes to the aligned critical span (avoid pulling adjacent label words).
        aligned_sec = [
            w for w in overlapping
            if any(ch.isdigit() for ch in w.text) or w.text.strip() in ("-", ".", "$", "€", "£")
        ] or overlapping
        for w in aligned_sec:
            matched_sec_locators.add(w.locator)

        sec_text = "".join(w.text for w in aligned_sec) if len(aligned_sec) > 1 and all(
            len(w.text) <= 2 or any(ch.isdigit() for ch in w.text) for w in aligned_sec
        ) else " ".join(w.text for w in aligned_sec)
        sec_confs = [w.raw_ocr_confidence for w in aligned_sec if w.raw_ocr_confidence is not None]
        sec_conf = min(sec_confs) if sec_confs else None

        norm_p = _normalize_for_agreement(p["text"], p["token_class"])
        norm_s = _normalize_for_agreement(sec_text, p["token_class"])
        compared += 1
        if norm_p == norm_s:
            agreed += 1
            continue

        # Numerically equal monetary/lab quantities (e.g., "50.0" vs "50.00") are not value conflicts.
        if p["token_class"] in ("monetary", "lab_measurement"):
            dp, ds = _parse_decimal_opt(p["text"]), _parse_decimal_opt(sec_text)
            if dp is not None and ds is not None and dp == ds:
                agreed += 1
                continue

        # If primary is syntactically plausible and secondary is garbled/implausible (e.g., "170.00" vs "170.0e"
        # or "2026-03-19" vs "2026-93-19"), treat as secondary-pass artifact rather than a plausible conflict.
        prim_plausible = _is_plausible_token(p["text"], p["token_class"])
        sec_plausible = _is_plausible_token(sec_text, p["token_class"])
        if prim_plausible and not sec_plausible:
            agreed += 1
            continue

        kinds, diffs = _classify_disagreement_kinds(norm_p, norm_s)
        disagreements.append(
            OcrFieldDisagreement(
                agreement_status="conflicting",
                token_class=p["token_class"],
                primary_line_locator=p["line_locator"],
                primary_word_locator=p["word_locator"],
                primary_text=p["text"],
                secondary_text=sec_text,
                primary_confidence=p["confidence"],
                secondary_confidence=sec_conf,
                normalized_primary=norm_p,
                normalized_secondary=norm_s,
                source_box=pbox,
                disagreement_kinds=kinds,
                char_diffs=diffs,
                material_uncertainty_reason=(
                    f"Multi-pass OCR disagreement on {p['token_class']}: primary='{p['text']}' vs secondary='{sec_text}' "
                    f"({', '.join(kinds)})."
                ),
            )
        )

    # Check if secondary pass found a critical token in a region completely missed by primary pass.
    secondary_entries = _extract_critical_entries(secondary_blocks)
    prim_boxes = [
        w.box for block in primary_blocks for line in block.lines for w in line.words if w.box is not None
    ]
    for s in secondary_entries:
        if s["word_locator"] in matched_sec_locators or s["box"] is None:
            continue
        sbox: Box = s["box"]
        has_any_prim = any(
            _vertically_aligned(sbox, pb) and _horizontal_overlap_ratio(sbox, pb) >= 0.25
            for pb in prim_boxes
        )
        if not has_any_prim:
            compared += 1
            norm_s = _normalize_for_agreement(s["text"], s["token_class"])
            disagreements.append(
                OcrFieldDisagreement(
                    agreement_status="missing_in_primary",
                    token_class=s["token_class"],
                    primary_line_locator=None,
                    primary_word_locator=None,
                    primary_text="",
                    secondary_text=s["text"],
                    primary_confidence=None,
                    secondary_confidence=s["confidence"],
                    normalized_primary="",
                    normalized_secondary=norm_s,
                    source_box=sbox,
                    disagreement_kinds=["missing_in_primary_pass"],
                    char_diffs=[],
                    material_uncertainty_reason=(
                        f"Secondary OCR pass detected critical {s['token_class']} '{s['text']}' absent from primary OCR."
                    ),
                )
            )

    return compared, agreed, disagreements
