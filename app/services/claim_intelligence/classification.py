"""Deterministic-first English medical document classification over canonical extraction results."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import re
from time import perf_counter
import unicodedata

from app.schemas.document_classification import (
    CLASSIFICATION_SCHEMA_VERSION,
    CLASSIFIER_VERSION,
    CategoryScore,
    ClassificationMetrics,
    ClassificationRequest,
    ClassifierMetadata,
    DocumentClassificationResult,
    EvidenceSignal,
    KNOWN_DOCUMENT_CATEGORIES,
    LEGACY_DB_DOCUMENT_TYPE_MAP,
    LogicalDocumentGroup,
    PageClassificationResult,
)
from app.schemas.document_extraction import ExtractionResult, PageResult, SCHEMA_VERSION
from app.services.claim_intelligence.classification_rules import (
    CONTINUATION_PATTERNS,
    ClassificationConfig,
    DEFAULT_RULE_SETS,
    DOCUMENT_REFERENCE_PATTERNS,
    PAGE_MARKER_PATTERNS,
    PROMPT_INJECTION_PATTERNS,
)
from app.services.claim_intelligence.extraction_process import ExtractionError
from app.services.claim_intelligence.extraction_source import AssignedExtraction, authorize_worker, extract_assigned

_WITHHELD_OCR_WARNINGS = frozenset({"ocr_unusable", "ocr_no_text", "ocr_ambiguous"})
_CORRUPT_WARNINGS = frozenset({"bad_unicode"})


class ClassificationError(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class _Segment:
    text: str
    sanitized: str
    block_locator: str | None
    line_locator: str | None
    table_locator: str | None
    is_top: bool


@dataclass
class _PageAnalysis:
    result: PageClassificationResult
    has_strong_heading: bool
    strong_heading_categories: frozenset[str]
    has_continuation_marker: bool
    ref_map: dict[str, set[str]]
    raw_scores_by_cat: dict[str, float]


def classification_compatibility_key(extraction: ExtractionResult, config: ClassificationConfig | None = None) -> str:
    cfg = config or ClassificationConfig()
    payload = (
        extraction.source_sha256,
        extraction.compatibility_key,
        extraction.schema_version,
        CLASSIFICATION_SCHEMA_VERSION,
        CLASSIFIER_VERSION,
        cfg.rule_config_version,
        asdict(cfg),
    )
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def classification_compatible(
    extraction: ExtractionResult,
    expected_key: str,
    result: DocumentClassificationResult,
) -> bool:
    return (
        result.review_status == "accepted"
        and result.document_id == extraction.document_id
        and result.source_sha256 == extraction.source_sha256
        and result.extraction_compatibility_key == extraction.compatibility_key
        and result.extraction_schema_version == extraction.schema_version
        and result.classification_compatibility_key == expected_key
        and result.metadata.classification_schema_version == CLASSIFICATION_SCHEMA_VERSION
    )


def _conservative_normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _sanitize_untrusted(text: str) -> tuple[str, bool]:
    """Neutralize prompt-injection override phrases so untrusted instructions never alter classification."""
    sanitized = text
    triggered = False
    for pattern in PROMPT_INJECTION_PATTERNS:
        updated, count = pattern.subn(" ", sanitized)
        if count:
            triggered = True
            sanitized = updated
    return sanitized, triggered


def _script_profile(text: str) -> tuple[int, int]:
    latin = 0
    non_latin = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if ch.isascii():
            latin += 1
        else:
            name = unicodedata.name(ch, "")
            if "LATIN" in name:
                latin += 1
            else:
                non_latin += 1
    return latin, non_latin


def _extract_segments(page: PageResult, config: ClassificationConfig) -> tuple[list[_Segment], bool, bool]:
    segments: list[_Segment] = []
    truncated = False
    injection_seen = False
    budget = config.max_chars_per_page
    used = 0
    height = page.dimensions.height if page.dimensions else None
    line_index = 0

    def add_seg(raw_text: str, block_loc, line_loc, table_loc, box):
        nonlocal used, truncated, injection_seen, line_index
        norm = _conservative_normalize(raw_text)
        if not norm:
            return
        if used >= budget:
            truncated = True
            return
        if used + len(norm) > budget:
            norm = norm[: max(0, budget - used)]
            truncated = True
        used += len(norm)
        sanitized, injected = _sanitize_untrusted(norm)
        if injected:
            injection_seen = True
        is_top = line_index < 3
        if box is not None and height and height > 0:
            is_top = is_top or (box.y0 / height <= 0.24)
        line_index += 1
        segments.append(_Segment(norm, sanitized, block_loc, line_loc, table_loc, is_top))

    if page.blocks:
        for block in page.blocks:
            for line in block.lines:
                line_text = " ".join(w.text for w in line.words if w.text)
                box = line.box or (line.words[0].box if line.words and line.words[0].box else None)
                add_seg(line_text, block.locator, line.locator, None, box)
    else:
        source_text = page.normalized_text if page.normalized_text is not None else (page.raw_text or "")
        for raw_line in source_text.splitlines():
            add_seg(raw_line, None, None, None, None)

    for table in page.tables:
        by_row: dict[int, list[tuple[int, str]]] = {}
        for cell in table.cells:
            if cell.text and cell.text.strip():
                by_row.setdefault(cell.row, []).append((cell.column, cell.text.strip()))
        for row_idx in sorted(by_row):
            ordered = [txt for _, txt in sorted(by_row[row_idx])]
            add_seg(" | ".join(ordered), None, None, table.locator, table.box if row_idx == 0 else None)

    return segments, truncated, injection_seen


def _detect_page_marker(text: str) -> tuple[int, int] | None:
    for pattern in PAGE_MARKER_PATTERNS:
        match = pattern.search(text)
        if match:
            cur, total = int(match[1]), int(match[2])
            if 1 <= cur <= total <= 200:
                return (cur, total)
    return None


def _detect_references(text: str) -> tuple[list[str], dict[str, set[str]]]:
    refs: list[str] = []
    by_kind: dict[str, set[str]] = {}
    seen: set[str] = set()
    for kind, pattern in DOCUMENT_REFERENCE_PATTERNS:
        for match in pattern.finditer(text):
            token = match[1].upper().strip(".,;:-")
            if len(token) < 3 or not any(ch.isdigit() for ch in token):
                continue
            key = f"{kind}:{token}"
            if key not in seen:
                seen.add(key)
                refs.append(key)
            by_kind.setdefault(kind, set()).add(token)
    return refs, by_kind


def _clip_match(text: str, limit: int = 120) -> str:
    cleaned = _conservative_normalize(text)
    return cleaned[:limit] if len(cleaned) > limit else cleaned


def _rank_scores(scores: list[CategoryScore]) -> tuple[CategoryScore | None, CategoryScore | None, float | None]:
    ranked = sorted(
        scores,
        key=lambda s: (s.raw_score, s.positive_score, s.distinct_signal_types, s.evidence_count),
        reverse=True,
    )
    top = ranked[0] if ranked else None
    runner = ranked[1] if len(ranked) > 1 else None
    margin = (top.raw_score - runner.raw_score) if (top is not None and runner is not None) else (top.raw_score if top else None)
    return top, runner, margin


def _decide_category(
    scores: list[CategoryScore],
    *,
    min_score: float,
    config: ClassificationConfig,
) -> tuple[str, str, list[str], float, str | None, float | None, float | None]:
    top, runner, margin = _rank_scores(scores)
    if top is None or top.raw_score <= 0:
        return "unknown", "unknown", ["insufficient_evidence"], 0.0, None, None, None
    runner_cat = runner.category if runner and runner.raw_score > 0 else None
    runner_score = runner.raw_score if runner and runner.raw_score > 0 else 0.0
    eff_margin = top.raw_score - runner_score
    warnings: list[str] = []
    if top.penalty_score > 0 and top.raw_score < min_score:
        warnings.append("conflicting_signals")
    if top.raw_score < min_score or top.evidence_count < config.min_distinct_signals:
        warnings.append("insufficient_evidence")
        return "unknown", "unknown", warnings, top.raw_score, runner_cat, runner_score, eff_margin
    if runner_score > 0:
        rel_margin = eff_margin / top.raw_score
        if eff_margin < config.min_category_margin or rel_margin < config.min_relative_margin:
            warnings.append("ambiguous_category_margin")
            if top.penalty_score > 0:
                warnings.append("conflicting_signals")
            return "unknown", "review_required", warnings, top.raw_score, runner_cat, runner_score, eff_margin
    if (
        top.penalty_score > 0
        and runner is not None
        and runner.positive_score >= min_score
        and runner.evidence_count >= config.min_distinct_signals
    ):
        warnings.append("conflicting_signals")
        return "unknown", "review_required", warnings, top.raw_score, runner_cat, runner_score, eff_margin
    return top.category, "accepted", warnings, top.raw_score, runner_cat, runner_score, eff_margin


def _classify_page(page: PageResult, config: ClassificationConfig) -> _PageAnalysis:
    started = perf_counter()
    page_num = page.number

    def make_ineligible(review_status: str, method: str, warnings: list[str]) -> _PageAnalysis:
        res = PageClassificationResult(
            page_number=page_num,
            extraction_status=page.status,
            eligible=False,
            category="unknown",
            legacy_db_document_type="unknown",
            method=method,
            review_status=review_status,
            top_score=0.0,
            warnings=warnings,
            milliseconds=(perf_counter() - started) * 1000,
        )
        return _PageAnalysis(res, False, frozenset(), False, {}, {})

    if page.status == "blank":
        return make_ineligible("unknown", "abstained", ["blank_page"])
    if page.status == "failed":
        return make_ineligible("ineligible", "ineligible", ["extraction_failed"])
    if page.status == "review_required":
        warn = ["unusable_ocr"] if _WITHHELD_OCR_WARNINGS.intersection(page.warnings) else ["extraction_review_required"]
        return make_ineligible("ineligible", "ineligible", warn)

    # Completed page: verify text integrity and English-only scope.
    raw = page.normalized_text if page.normalized_text is not None else (page.raw_text or "")
    if not raw.strip():
        return make_ineligible("unknown", "abstained", ["blank_page"])

    if (
        "\ufffd" in raw
        or (page.quality.replacement_count or 0) > 0
        or (page.quality.control_count or 0) > 0
        or (page.quality.printable_fraction is not None and page.quality.printable_fraction < 0.90)
        or _CORRUPT_WARNINGS.intersection(page.warnings)
    ):
        return make_ineligible("ineligible", "ineligible", ["corrupted_text"])

    latin_count, non_latin_count = _script_profile(raw)
    total_alpha = latin_count + non_latin_count
    if total_alpha > 0 and (
        non_latin_count >= config.max_non_latin_alpha_count
        or (non_latin_count / total_alpha) >= config.max_non_latin_alpha_fraction
    ):
        warns = ["unsupported_language"]
        if latin_count / total_alpha >= 0.15:
            warns.append("mixed_language_suspected")
        return make_ineligible("unsupported", "ineligible", warns)

    segments, truncated, injection_seen = _extract_segments(page, config)
    sanitized_full = "\n".join(seg.sanitized for seg in segments)
    alnum_count = sum(ch.isascii() and ch.isalnum() for ch in sanitized_full)
    page_warnings: list[str] = []
    if truncated:
        page_warnings.append("text_truncated_for_classification")
    if injection_seen:
        page_warnings.append("prompt_injection_pattern_ignored")
    if alnum_count < config.min_non_sparse_chars:
        page_warnings.append("sparse_content")

    page_marker = _detect_page_marker(sanitized_full)
    detected_refs, ref_map = _detect_references(sanitized_full)
    has_continuation = any(pat.search(sanitized_full) for pat in CONTINUATION_PATTERNS)

    evidence: list[EvidenceSignal] = []
    category_scores: list[CategoryScore] = []
    strong_heading_cats: set[str] = set()
    repeated_capped = False

    for rule_set in DEFAULT_RULE_SETS:
        cat_evidence: list[EvidenceSignal] = []
        pos_total = 0.0
        neg_total = 0.0
        pos_types: set[str] = set()

        for rule in rule_set.patterns:
            matched_segments: list[tuple[_Segment, str]] = []
            for seg in segments:
                match = rule.pattern.search(seg.sanitized)
                if match:
                    matched_segments.append((seg, match.group(0)))
            if not matched_segments:
                continue
            first_seg, first_text = matched_segments[0]
            obs = len(matched_segments)
            if obs > 1 and rule.signal_type in ("heading", "section_heading", "identifier"):
                repeated_capped = True
            weight = rule.weight
            if not rule.is_exclusion and rule.top_position_boost and any(s.is_top for s, _ in matched_segments):
                weight += rule.top_position_boost
            if rule.strong_heading and any(s.is_top for s, _ in matched_segments):
                strong_heading_cats.add(rule_set.category)
            sig = EvidenceSignal(
                rule_id=rule.rule_id,
                category=rule_set.category,
                signal_type=rule.signal_type,
                page_number=page_num,
                block_locator=first_seg.block_locator,
                line_locator=first_seg.line_locator,
                table_locator=first_seg.table_locator,
                matched_text=_clip_match(first_text),
                weight=round(weight, 4),
                occurrences_observed=obs,
                occurrences_scored=1,
                is_exclusion=rule.is_exclusion,
            )
            cat_evidence.append(sig)
            if rule.is_exclusion:
                neg_total += abs(weight)
            else:
                pos_total += weight
                pos_types.add(rule.signal_type)

        for combo in rule_set.combos:
            group_hits: list[tuple[_Segment, str]] = []
            all_ok = True
            for group in combo.required_groups:
                hit = None
                for seg in segments:
                    for pat in group:
                        match = pat.search(seg.sanitized)
                        if match:
                            hit = (seg, match.group(0))
                            break
                    if hit:
                        break
                if hit is None:
                    all_ok = False
                    break
                group_hits.append(hit)
            if not all_ok:
                continue
            anchor_seg = group_hits[0][0]
            summary = " + ".join(txt for _, txt in group_hits)
            sig = EvidenceSignal(
                rule_id=combo.rule_id,
                category=rule_set.category,
                signal_type=combo.signal_type,
                page_number=page_num,
                block_locator=anchor_seg.block_locator,
                line_locator=anchor_seg.line_locator,
                table_locator=anchor_seg.table_locator,
                matched_text=_clip_match(summary),
                weight=round(combo.weight, 4),
                occurrences_observed=1,
                occurrences_scored=1,
                is_exclusion=combo.is_exclusion,
            )
            cat_evidence.append(sig)
            if combo.is_exclusion:
                neg_total += abs(combo.weight)
            else:
                pos_total += combo.weight
                pos_types.add(combo.signal_type)

        raw_score = round(max(0.0, pos_total - neg_total), 4)
        category_scores.append(
            CategoryScore(
                category=rule_set.category,
                raw_score=raw_score,
                positive_score=round(pos_total, 4),
                penalty_score=round(neg_total, 4),
                evidence_count=sum(1 for e in cat_evidence if not e.is_exclusion),
                distinct_signal_types=len(pos_types),
            )
        )
        evidence.extend(cat_evidence)

    if repeated_capped:
        page_warnings.append("repeated_header_capped")

    category_scores.sort(key=lambda s: (s.raw_score, s.positive_score, s.distinct_signal_types), reverse=True)
    category, review_status, decision_warnings, top_score, runner_cat, runner_score, margin = _decide_category(
        category_scores, min_score=config.min_page_score, config=config
    )
    for w in decision_warnings:
        if w not in page_warnings:
            page_warnings.append(w)

    # Keep highest-value evidence bounded.
    evidence.sort(key=lambda e: (e.category == category, abs(e.weight)), reverse=True)
    bounded_evidence = evidence[: config.max_evidence_per_page]
    method = "deterministic_rules" if review_status == "accepted" else "abstained"

    page_result = PageClassificationResult(
        page_number=page_num,
        extraction_status=page.status,
        eligible=True,
        category=category,
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP[category],
        method=method,
        review_status=review_status,
        top_score=round(top_score, 4),
        runner_up_category=runner_cat,
        runner_up_score=round(runner_score, 4) if runner_score is not None else None,
        margin=round(margin, 4) if margin is not None else None,
        category_scores=category_scores,
        evidence=bounded_evidence,
        warnings=page_warnings,
        detected_references=detected_refs,
        page_marker=page_marker,
        milliseconds=(perf_counter() - started) * 1000,
    )
    raw_by_cat = {cs.category: cs.raw_score for cs in category_scores}
    return _PageAnalysis(
        result=page_result,
        has_strong_heading=bool(strong_heading_cats),
        strong_heading_categories=frozenset(strong_heading_cats),
        has_continuation_marker=has_continuation,
        ref_map=ref_map,
        raw_scores_by_cat=raw_by_cat,
    )


def _reference_relation(group_refs: dict[str, set[str]], page_refs: dict[str, set[str]]) -> tuple[list[str], bool]:
    shared: list[str] = []
    conflict = False
    for kind, p_vals in page_refs.items():
        g_vals = group_refs.get(kind)
        if not g_vals:
            continue
        overlap = g_vals & p_vals
        if overlap:
            shared.extend(f"{kind}:{val}" for val in sorted(overlap))
        else:
            conflict = True
    return shared, conflict


def _group_logical_documents(analyses: list[_PageAnalysis]) -> tuple[list[LogicalDocumentGroup], list[PageClassificationResult]]:
    groups: list[dict] = []
    updated_pages: list[PageClassificationResult] = [a.result for a in analyses]
    current: dict | None = None

    def close_current():
        nonlocal current
        if current is not None:
            groups.append(current)
            current = None

    def start_group(idx: int, analysis: _PageAnalysis, reasons: list[str], uncertain: bool = False, extra_warnings: list[str] | None = None):
        nonlocal current
        res = analysis.result
        warns = list(extra_warnings or [])
        if uncertain and "uncertain_boundary" not in warns:
            warns.append("uncertain_boundary")
        review = "review_required" if (uncertain and res.review_status == "accepted") else res.review_status
        current = {
            "pages": [idx],
            "category": res.category,
            "review_status": review,
            "boundary_uncertain": uncertain,
            "reasons": list(reasons),
            "refs": {k: set(v) for k, v in analysis.ref_map.items()},
            "supporting_refs": list(res.detected_references),
            "last_marker": res.page_marker,
            "warnings": warns,
        }

    for idx, analysis in enumerate(analyses):
        res = analysis.result
        if res.extraction_status == "blank":
            # Blank page acts as a clean separator between logical documents.
            close_current()
            continue

        if not res.eligible:
            close_current()
            groups.append({
                "pages": [idx],
                "category": "unknown",
                "review_status": res.review_status,
                "boundary_uncertain": False,
                "reasons": ["ineligible_page"],
                "refs": {},
                "supporting_refs": [],
                "last_marker": None,
                "warnings": list(res.warnings),
            })
            continue

        if current is None:
            start_group(idx, analysis, ["initial_document_page"])
            continue

        group_cat = current["category"]
        shared_refs, ref_conflict = _reference_relation(current["refs"], analysis.ref_map)
        prev_marker = current["last_marker"]
        cur_marker = res.page_marker
        seq_marker = bool(
            prev_marker is not None
            and cur_marker is not None
            and cur_marker[1] == prev_marker[1]
            and cur_marker[0] == prev_marker[0] + 1
        )
        page_reset = bool(cur_marker is not None and cur_marker[0] == 1)

        # 1. Hard boundary splits.
        if page_reset:
            close_current()
            start_group(idx, analysis, ["new_page_one_marker"])
            continue
        if ref_conflict:
            close_current()
            start_group(idx, analysis, ["distinct_document_reference"])
            continue
        if res.category != "unknown" and group_cat != "unknown" and res.category != group_cat:
            close_current()
            start_group(idx, analysis, ["category_change"])
            continue

        # 2. Explicit continuation cues (page sequence, shared document reference, or continuation label).
        if (seq_marker or shared_refs or analysis.has_continuation_marker) and group_cat != "unknown":
            reasons = []
            if seq_marker:
                reasons.append("sequential_page_numbering")
            if shared_refs:
                reasons.append("shared_document_reference")
            if analysis.has_continuation_marker:
                reasons.append("explicit_continuation_marker")
            current["pages"].append(idx)
            current["reasons"].extend(r for r in reasons if r not in current["reasons"])
            for k, vals in analysis.ref_map.items():
                current["refs"].setdefault(k, set()).update(vals)
            for ref in shared_refs:
                if ref not in current["supporting_refs"]:
                    current["supporting_refs"].append(ref)
            if cur_marker is not None:
                current["last_marker"] = cur_marker
            if res.category == "unknown":
                # Inherit category for an eligible continuation page without repeated headings.
                inherited_sig = EvidenceSignal(
                    rule_id="continuation_inherited",
                    category=group_cat,
                    signal_type="continuation",
                    page_number=res.page_number,
                    block_locator=res.evidence[0].block_locator if res.evidence else None,
                    line_locator=res.evidence[0].line_locator if res.evidence else None,
                    matched_text=",".join(reasons),
                    weight=1.0,
                )
                updated_pages[idx] = res.model_copy(
                    update={
                        "category": group_cat,
                        "legacy_db_document_type": LEGACY_DB_DOCUMENT_TYPE_MAP[group_cat],
                        "method": "continuation_grouping",
                        "review_status": "accepted" if current["review_status"] == "accepted" else "review_required",
                        "evidence": [*res.evidence, inherited_sig],
                        "warnings": [w for w in res.warnings if w != "insufficient_evidence"],
                    }
                )
            continue

        # 3. Continuation body page without a new primary document heading.
        if group_cat != "unknown" and not analysis.has_strong_heading:
            support_score = analysis.raw_scores_by_cat.get(group_cat, 0.0)
            best_other = max((v for k, v in analysis.raw_scores_by_cat.items() if k != group_cat), default=0.0)
            if res.category == group_cat or (res.category == "unknown" and support_score >= 1.5 and support_score >= best_other):
                current["pages"].append(idx)
                current["reasons"].append("continuation_body_without_new_heading")
                if res.category == "unknown":
                    uncertain = support_score < 2.2
                    if uncertain:
                        current["boundary_uncertain"] = True
                        current["review_status"] = "review_required"
                        if "uncertain_boundary" not in current["warnings"]:
                            current["warnings"].append("uncertain_boundary")
                    inherited_sig = EvidenceSignal(
                        rule_id="continuation_body_compatible",
                        category=group_cat,
                        signal_type="continuation",
                        page_number=res.page_number,
                        block_locator=res.evidence[0].block_locator if res.evidence else None,
                        line_locator=res.evidence[0].line_locator if res.evidence else None,
                        matched_text="compatible_continuation_body",
                        weight=1.0,
                    )
                    updated_pages[idx] = res.model_copy(
                        update={
                            "category": group_cat,
                            "legacy_db_document_type": LEGACY_DB_DOCUMENT_TYPE_MAP[group_cat],
                            "method": "continuation_grouping",
                            "review_status": "review_required" if uncertain else "accepted",
                            "evidence": [*res.evidence, inherited_sig],
                            "warnings": [*(w for w in res.warnings if w != "insufficient_evidence"),
                                         *(["uncertain_boundary"] if uncertain else [])],
                        }
                    )
                continue

        # 4. Same category with a fresh primary heading and no shared reference or continuation cue:
        # do not silently merge unrelated consecutive documents solely because categories match.
        if group_cat != "unknown" and res.category == group_cat and analysis.has_strong_heading:
            close_current()
            start_group(idx, analysis, ["fresh_primary_heading_without_shared_reference"], uncertain=True)
            continue

        # 5. Default conservative split when grouping evidence is absent.
        close_current()
        start_group(idx, analysis, ["unlinked_page_boundary"], uncertain=(group_cat == res.category and group_cat != "unknown"))

    close_current()

    logical_groups: list[LogicalDocumentGroup] = []
    for gi, grp in enumerate(groups, 1):
        page_nums = [analyses[i].result.page_number for i in grp["pages"]]
        cat = grp["category"]
        logical_groups.append(
            LogicalDocumentGroup(
                group_index=gi,
                start_page=page_nums[0],
                end_page=page_nums[-1],
                page_numbers=page_nums,
                category=cat,
                legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP[cat],
                review_status=grp["review_status"],
                boundary_uncertain=grp["boundary_uncertain"],
                grouping_reasons=grp["reasons"],
                supporting_references=grp["supporting_refs"],
                warnings=grp["warnings"],
            )
        )
    return logical_groups, updated_pages


def _aggregate_document_scores(
    pages: list[PageClassificationResult],
    config: ClassificationConfig,
) -> tuple[list[CategoryScore], list[EvidenceSignal], bool]:
    """Aggregate page evidence with diminishing weights for repeated cross-page rules."""
    per_cat_rules: dict[str, dict[str, list[EvidenceSignal]]] = {c: {} for c in KNOWN_DOCUMENT_CATEGORIES}
    for page in pages:
        if not page.eligible:
            continue
        for sig in page.evidence:
            if sig.signal_type == "continuation" or sig.category not in per_cat_rules:
                continue
            per_cat_rules[sig.category].setdefault(sig.rule_id, []).append(sig)

    scores: list[CategoryScore] = []
    all_evidence: list[EvidenceSignal] = []
    repeated_capped = False

    for category in KNOWN_DOCUMENT_CATEGORIES:
        pos_total = 0.0
        neg_total = 0.0
        pos_types: set[str] = set()
        pos_rule_count = 0
        for rule_id, signals in per_cat_rules[category].items():
            # Primary occurrence contributes full weight; repeats across pages decay and cap.
            first = signals[0]
            base = abs(first.weight)
            repeats = len(signals) - 1
            if repeats > 0:
                repeated_capped = True
            factor = min(config.max_cross_page_rule_weight_factor, 1.0 + repeats * config.cross_page_repeat_decay)
            effective = base * factor
            if first.is_exclusion:
                neg_total += effective
            else:
                pos_total += effective
                pos_types.add(first.signal_type)
                pos_rule_count += 1
            all_evidence.append(first)
        raw_score = round(max(0.0, pos_total - neg_total), 4)
        scores.append(
            CategoryScore(
                category=category,
                raw_score=raw_score,
                positive_score=round(pos_total, 4),
                penalty_score=round(neg_total, 4),
                evidence_count=pos_rule_count,
                distinct_signal_types=len(pos_types),
            )
        )
    scores.sort(key=lambda s: (s.raw_score, s.positive_score, s.distinct_signal_types), reverse=True)
    return scores, all_evidence, repeated_capped


def classify_extraction(
    request_or_extraction: ClassificationRequest | ExtractionResult,
    config: ClassificationConfig | None = None,
) -> DocumentClassificationResult:
    """Deterministically classify a canonical ExtractionResult without mutating persistent state."""
    started = perf_counter()
    cfg = config or ClassificationConfig()

    if isinstance(request_or_extraction, ClassificationRequest):
        extraction = request_or_extraction.extraction
    elif isinstance(request_or_extraction, ExtractionResult):
        extraction = request_or_extraction
    else:
        raise ClassificationError("malformed_input")

    if extraction.schema_version != SCHEMA_VERSION:
        raise ClassificationError("unsupported_schema")
    if len(extraction.pages) > cfg.max_pages:
        raise ClassificationError("resource_limit")

    compat_key = classification_compatibility_key(extraction, cfg)
    metadata = ClassifierMetadata(rule_config_version=cfg.rule_config_version)

    # English-only qualified scope gate.
    if extraction.requested_languages != ("eng",):
        return DocumentClassificationResult(
            document_id=extraction.document_id,
            source_sha256=extraction.source_sha256,
            extraction_schema_version=extraction.schema_version,
            extraction_compatibility_key=extraction.compatibility_key,
            classification_compatibility_key=compat_key,
            metadata=metadata,
            document_category="unknown",
            legacy_db_document_type="unknown",
            method="ineligible",
            review_status="unsupported",
            top_score=0.0,
            warnings=["unsupported_language"],
            failure="unsupported_language",
            metrics=ClassificationMetrics(
                total_pages=len(extraction.pages),
                eligible_pages=0,
                classified_pages=0,
                blank_pages=0,
                ineligible_pages=len(extraction.pages),
                logical_document_count=0,
                milliseconds=(perf_counter() - started) * 1000,
            ),
        )

    # Whole-document extraction failure gate (do not classify failed extractions).
    if extraction.status == "failed" or not extraction.pages:
        return DocumentClassificationResult(
            document_id=extraction.document_id,
            source_sha256=extraction.source_sha256,
            extraction_schema_version=extraction.schema_version,
            extraction_compatibility_key=extraction.compatibility_key,
            classification_compatibility_key=compat_key,
            metadata=metadata,
            document_category="unknown",
            legacy_db_document_type="unknown",
            method="ineligible",
            review_status="ineligible",
            top_score=0.0,
            warnings=["extraction_failed"],
            failure="ineligible_extraction",
            metrics=ClassificationMetrics(
                total_pages=len(extraction.pages),
                eligible_pages=0,
                classified_pages=0,
                blank_pages=0,
                ineligible_pages=len(extraction.pages),
                logical_document_count=0,
                milliseconds=(perf_counter() - started) * 1000,
            ),
        )

    analyses = [_classify_page(page, cfg) for page in extraction.pages]
    logical_groups, pages = _group_logical_documents(analyses)

    blank_pages = sum(1 for p in pages if p.extraction_status == "blank")
    eligible_pages = sum(1 for p in pages if p.eligible)
    ineligible_pages = sum(1 for p in pages if not p.eligible and p.extraction_status != "blank")
    classified_pages = sum(1 for p in pages if p.category != "unknown")

    doc_warnings: list[str] = []
    for p in pages:
        for w in p.warnings:
            if w not in doc_warnings and w in (
                "prompt_injection_pattern_ignored",
                "unsupported_language",
                "mixed_language_suspected",
                "corrupted_text",
                "unusable_ocr",
                "extraction_failed",
                "extraction_review_required",
                "repeated_header_capped",
                "text_truncated_for_classification",
            ):
                doc_warnings.append(w)

    # All blank pages.
    if blank_pages == len(pages):
        return DocumentClassificationResult(
            document_id=extraction.document_id,
            source_sha256=extraction.source_sha256,
            extraction_schema_version=extraction.schema_version,
            extraction_compatibility_key=extraction.compatibility_key,
            classification_compatibility_key=compat_key,
            metadata=metadata,
            document_category="unknown",
            legacy_db_document_type="unknown",
            method="abstained",
            review_status="unknown",
            top_score=0.0,
            pages=pages,
            logical_documents=[],
            warnings=["blank_page"],
            metrics=ClassificationMetrics(
                total_pages=len(pages),
                eligible_pages=0,
                classified_pages=0,
                blank_pages=blank_pages,
                ineligible_pages=0,
                logical_document_count=0,
                milliseconds=(perf_counter() - started) * 1000,
            ),
        )

    # Zero eligible pages (all failed, withheld by OCR gate, corrupted, or unsupported language).
    if eligible_pages == 0:
        all_unsupported = all(p.review_status == "unsupported" for p in pages if p.extraction_status != "blank")
        review_status = "unsupported" if all_unsupported else "ineligible"
        failure = "unsupported_language" if all_unsupported else "ineligible_extraction"
        return DocumentClassificationResult(
            document_id=extraction.document_id,
            source_sha256=extraction.source_sha256,
            extraction_schema_version=extraction.schema_version,
            extraction_compatibility_key=extraction.compatibility_key,
            classification_compatibility_key=compat_key,
            metadata=metadata,
            document_category="unknown",
            legacy_db_document_type="unknown",
            method="ineligible",
            review_status=review_status,
            top_score=0.0,
            pages=pages,
            logical_documents=logical_groups,
            warnings=doc_warnings or ["extraction_incomplete"],
            failure=failure,
            metrics=ClassificationMetrics(
                total_pages=len(pages),
                eligible_pages=0,
                classified_pages=0,
                blank_pages=blank_pages,
                ineligible_pages=ineligible_pages,
                logical_document_count=len(logical_groups),
                milliseconds=(perf_counter() - started) * 1000,
            ),
        )

    scores, all_evidence, cross_repeat_capped = _aggregate_document_scores(pages, cfg)
    if cross_repeat_capped and "repeated_header_capped" not in doc_warnings:
        doc_warnings.append("repeated_header_capped")

    known_group_categories = {g.category for g in logical_groups if g.category != "unknown"}
    has_uncertain_boundary = any(g.boundary_uncertain for g in logical_groups)
    if has_uncertain_boundary and "uncertain_boundary" not in doc_warnings:
        doc_warnings.append("uncertain_boundary")

    # Combined multi-category document bundle: preserve logical groups and require review.
    if len(known_group_categories) > 1:
        if "mixed_document_categories" not in doc_warnings:
            doc_warnings.append("mixed_document_categories")
        if ineligible_pages > 0 and "partial_eligibility" not in doc_warnings:
            doc_warnings.append("partial_eligibility")
        top, runner, margin = _rank_scores(scores)
        bounded_evidence = sorted(all_evidence, key=lambda e: abs(e.weight), reverse=True)[: cfg.max_evidence_per_document]
        return DocumentClassificationResult(
            document_id=extraction.document_id,
            source_sha256=extraction.source_sha256,
            extraction_schema_version=extraction.schema_version,
            extraction_compatibility_key=extraction.compatibility_key,
            classification_compatibility_key=compat_key,
            metadata=metadata,
            document_category="unknown",
            legacy_db_document_type="unknown",
            method="deterministic_rules",
            review_status="review_required",
            top_score=round(top.raw_score, 4) if top else 0.0,
            runner_up_category=runner.category if runner and runner.raw_score > 0 else None,
            runner_up_score=round(runner.raw_score, 4) if runner and runner.raw_score > 0 else None,
            margin=round(margin, 4) if margin is not None else None,
            category_scores=scores,
            matched_evidence=bounded_evidence,
            pages=pages,
            logical_documents=logical_groups,
            warnings=doc_warnings,
            metrics=ClassificationMetrics(
                total_pages=len(pages),
                eligible_pages=eligible_pages,
                classified_pages=classified_pages,
                blank_pages=blank_pages,
                ineligible_pages=ineligible_pages,
                logical_document_count=len(logical_groups),
                milliseconds=(perf_counter() - started) * 1000,
            ),
        )

    # Single logical document or homogeneous multi-document bundle.
    doc_cat, doc_review, decision_warnings, top_score, runner_cat, runner_score, margin = _decide_category(
        scores, min_score=cfg.min_document_score, config=cfg
    )
    for w in decision_warnings:
        if w not in doc_warnings:
            doc_warnings.append(w)

    # Never silently accept a document containing ineligible/failed/review-required pages or uncertain boundaries.
    if ineligible_pages > 0:
        if "partial_eligibility" not in doc_warnings:
            doc_warnings.append("partial_eligibility")
        if doc_review == "accepted":
            doc_review = "review_required"
    if has_uncertain_boundary and doc_review == "accepted":
        doc_review = "review_required"

    # Reconcile single-page group if document threshold is stricter than page threshold.
    if len(logical_groups) == 1 and doc_cat == "unknown" and logical_groups[0].category != "unknown":
        logical_groups[0] = logical_groups[0].model_copy(
            update={
                "category": "unknown",
                "legacy_db_document_type": "unknown",
                "review_status": doc_review,
            }
        )

    bounded_evidence = sorted(
        all_evidence,
        key=lambda e: (e.category == doc_cat, abs(e.weight)),
        reverse=True,
    )[: cfg.max_evidence_per_document]
    method = "deterministic_rules" if doc_cat != "unknown" else "abstained"

    return DocumentClassificationResult(
        document_id=extraction.document_id,
        source_sha256=extraction.source_sha256,
        extraction_schema_version=extraction.schema_version,
        extraction_compatibility_key=extraction.compatibility_key,
        classification_compatibility_key=compat_key,
        metadata=metadata,
        document_category=doc_cat,
        legacy_db_document_type=LEGACY_DB_DOCUMENT_TYPE_MAP[doc_cat],
        method=method,
        review_status=doc_review,
        top_score=round(top_score, 4),
        runner_up_category=runner_cat,
        runner_up_score=round(runner_score, 4) if runner_score is not None else None,
        margin=round(margin, 4) if margin is not None else None,
        category_scores=scores,
        matched_evidence=bounded_evidence,
        pages=pages,
        logical_documents=logical_groups,
        warnings=doc_warnings,
        metrics=ClassificationMetrics(
            total_pages=len(pages),
            eligible_pages=eligible_pages,
            classified_pages=classified_pages,
            blank_pages=blank_pages,
            ineligible_pages=ineligible_pages,
            logical_document_count=len(logical_groups),
            milliseconds=(perf_counter() - started) * 1000,
        ),
    )


def classify_assigned(
    ticket: AssignedExtraction,
    engine,
    storage,
    runner,
    *,
    config: ClassificationConfig | None = None,
    authorize=authorize_worker,
) -> tuple[ExtractionResult, DocumentClassificationResult]:
    """Authorized read-only worker bridge: extract protected source bytes and classify only when eligible."""
    extraction = extract_assigned(ticket, engine, storage, runner, authorize=authorize)
    request = ClassificationRequest(
        document_id=extraction.document_id,
        source_sha256=extraction.source_sha256,
        extraction_schema_version=extraction.schema_version,
        extraction_compatibility_key=extraction.compatibility_key,
        extraction=extraction,
    )
    classification = classify_extraction(request, config=config)
    return extraction, classification
