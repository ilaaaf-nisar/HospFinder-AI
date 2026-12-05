"""Local OCR interface, structured Tesseract TSV adapter, and English usability checks."""
import csv
from dataclasses import dataclass
import io
import os
from pathlib import Path
import re
import shutil
from time import perf_counter
from typing import Protocol
import unicodedata

from PIL import Image

from app.schemas.document_extraction import Block, Line, Word
from app.services.claim_intelligence.extraction_process import ExtractionError, bounded_process
from app.services.claim_intelligence.image_preprocess import transform_box

DEFAULT_OCR_LANGUAGES = ("eng",)
SUPPORTED_OCR_LANGUAGES = ("eng",)
DEFAULT_OCR_PSM = 1
FALLBACK_NO_OSD_PSM = 3
SPARSE_OCR_PSMS = (11, 6)
VALID_OCR_PSMS = (1, 3, 6, 11)

_BENIGN_OUTER_PUNCT = ".,:;!?()\"'‘’“”-–—/"
_GARBLE_SYMBOLS = frozenset("°¢|{}[]~^\\©®¬§±÷×µ¶«»*=<>_")
_BENIGN_NON_ASCII = frozenset("‘’“”–—£€")
_ALLOWED_MEDICAL_MIXED = frozenset({"dL", "mL", "uL", "mEq", "mmol", "kPa", "mmHg", "HbA1c", "pH", "mRNA", "eGFR"})
_CURRENCY_OR_NUM_RE = re.compile(r"^[£$€]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?$")
_ISO_DATE_RE = re.compile(r"^(\d{4})[-/](\d{2})[-/](\d{2})$")
_DMY_DATE_RE = re.compile(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{2,4})$")
_TIME_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?$")
_UPPER_CODE_RE = re.compile(r"^[A-Z]{1,5}\d{1,8}$")
_NUM_CODE_RE = re.compile(r"^\d{1,6}[A-Z]$")
_ORDINAL_RE = re.compile(r"^\d{1,3}(?:st|nd|rd|th)$", re.IGNORECASE)
_NUM_UNIT_RE = re.compile(
    r"^\d+(?:\.\d+)?(?:mg|ml|mcg|kg|g|l|cm|mm|km|dpi|px|pt|hr|hrs|h|m|s|am|pm|iu|cc|oz|lb|lbs|gb|mb|kb)$",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_PLURAL_ACRONYM_RE = re.compile(r"^[A-Z]{2,}s$")
_MC_NAME_RE = re.compile(r"^(?:Mc|Mac)[A-Z][a-z]+$")
_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{6,}", re.IGNORECASE)


@dataclass(frozen=True)
class OcrWord:
    text: str
    bounds: tuple[int, int, int, int]
    group: tuple[int, int, int]
    raw_confidence: float | None


@dataclass(frozen=True)
class OcrOutput:
    words: tuple[OcrWord, ...]
    milliseconds: float
    psm: int | None = None
    osd_fallback: bool = False


@dataclass(frozen=True)
class OcrUsability:
    usable: bool
    strong: bool
    score: float
    reasons: tuple[str, ...]
    word_count: int
    alnum_word_count: int
    clean_word_fraction: float
    malformed_word_fraction: float
    alnum_char_fraction: float
    mean_confidence: float | None
    max_confidence: float | None


class OcrEngine(Protocol):
    version: str | None
    languages: tuple[str, ...]

    def recognize(self, image: Image.Image, *, timeout: float) -> OcrOutput: ...


def _valid_alpha_part(part: str) -> bool:
    if part in _ALLOWED_MEDICAL_MIXED:
        return True
    if not (
        part.islower()
        or part.isupper()
        or (len(part) >= 2 and part[0].isupper() and part[1:].islower())
        or _PLURAL_ACRONYM_RE.fullmatch(part)
        or _MC_NAME_RE.fullmatch(part)
    ):
        return False
    if len(part) >= 5 and (not part.isupper() or len(part) >= 6):
        if not any(ch in "aeiouyAEIOUY" for ch in part):
            return False
        if _CONSONANT_RUN_RE.search(part):
            return False
    return True


def _classify_english_token(token: str) -> str:
    if "\ufffd" in token or any(unicodedata.category(ch) == "Cc" for ch in token):
        return "malformed"
    if any(ch in _GARBLE_SYMBOLS for ch in token):
        return "malformed"
    if any(ord(ch) > 127 and ch not in _BENIGN_NON_ASCII for ch in token):
        return "malformed"
    core = token.strip(_BENIGN_OUTER_PUNCT)
    if not core:
        return "punctuation"
    if not any(ch.isascii() and ch.isalnum() for ch in core):
        return "punctuation" if all(ch in _BENIGN_OUTER_PUNCT + "$£€%+&#" for ch in core) else "malformed"
    if _CURRENCY_OR_NUM_RE.fullmatch(core) or _TIME_RE.fullmatch(core) or _EMAIL_RE.fullmatch(core):
        return "clean"
    iso = _ISO_DATE_RE.fullmatch(core)
    if iso:
        month, day = int(iso[2]), int(iso[3])
        return "clean" if 1 <= month <= 12 and 1 <= day <= 31 else "malformed"
    dmy = _DMY_DATE_RE.fullmatch(core)
    if dmy:
        first, second = int(dmy[1]), int(dmy[2])
        valid = (1 <= first <= 31 and 1 <= second <= 12) or (1 <= first <= 12 and 1 <= second <= 31)
        return "clean" if valid else "malformed"
    if core.startswith("#") and core[1:].isdigit():
        return "clean"
    if any(ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,:/-+'’&%$£€" for ch in core):
        return "malformed"
    parts = [p for p in re.split(r"[-/:&.,]+", core) if p]
    if not parts:
        return "malformed"
    for part in parts:
        subparts = [sp for sp in re.split(r"['’]", part) if sp]
        if not subparts or len(subparts) > 2:
            return "malformed"
        for sp in subparts:
            if sp.isdigit():
                continue
            if sp.isalpha():
                if not _valid_alpha_part(sp):
                    return "malformed"
            else:
                if not (
                    sp in _ALLOWED_MEDICAL_MIXED
                    or _UPPER_CODE_RE.fullmatch(sp)
                    or _NUM_CODE_RE.fullmatch(sp)
                    or _ORDINAL_RE.fullmatch(sp)
                    or _NUM_UNIT_RE.fullmatch(sp)
                ):
                    return "malformed"
    return "clean"


def assess_ocr_usability(output: OcrOutput) -> OcrUsability:
    """Assess English OCR text usability using structural, lexical, and confidence signals."""
    words = output.words
    if not words:
        return OcrUsability(False, False, 0.0, ("ocr_no_text",), 0, 0, 0.0, 0.0, 0.0, None, None)

    classes = [_classify_english_token(word.text) for word in words]
    word_count = len(words)
    clean_count = classes.count("clean")
    punct_count = classes.count("punctuation")
    malformed_count = classes.count("malformed")
    alnum_words = clean_count + malformed_count

    joined = "".join(word.text for word in words)
    nonws = [ch for ch in joined if not ch.isspace()]
    alnum_chars = sum(ch.isascii() and ch.isalnum() for ch in nonws)
    alnum_char_fraction = alnum_chars / len(nonws) if nonws else 0.0
    clean_fraction = clean_count / word_count
    malformed_fraction = malformed_count / word_count
    punct_fraction = punct_count / word_count

    short_fraction = sum(len(word.text) <= 2 for word in words) / word_count
    mean_len = sum(len(word.text) for word in words) / word_count

    confs = [word.raw_confidence for word in words if word.raw_confidence is not None]
    mean_conf = sum(confs) / len(confs) if confs else None
    max_conf = max(confs) if confs else None

    reasons = []
    if any("\ufffd" in w.text or any(unicodedata.category(c) == "Cc" for c in w.text) for w in words):
        reasons.append("bad_unicode")
    if alnum_words == 0:
        reasons.append("no_alphanumeric_tokens")
    if alnum_char_fraction < 0.55:
        reasons.append("low_alphanumeric_ratio")
    if punct_fraction > 0.40:
        reasons.append("excessive_punctuation_tokens")
    if malformed_fraction >= 0.30 or (word_count <= 3 and malformed_count >= 1):
        reasons.append("malformed_tokens")
    if word_count >= 4 and short_fraction >= 0.60 and mean_len < 2.6:
        reasons.append("fragmented_tokens")

    if mean_conf is not None and max_conf is not None:
        if alnum_chars <= 2 and mean_conf < 80.0:
            reasons.append("insufficient_legible_text")
        if max_conf < 60.0 and mean_conf < 50.0:
            reasons.append("low_legibility")
        elif mean_conf < 35.0:
            reasons.append("very_low_legibility")
        elif malformed_count > 0 and mean_conf < 65.0:
            reasons.append("malformed_with_low_confidence")

    usable = not reasons
    strong = bool(
        usable
        and malformed_count == 0
        and (
            mean_conf is None
            or mean_conf >= 70.0
            or (max_conf is not None and max_conf >= 85.0 and clean_fraction >= 0.80)
        )
    )
    conf_factor = (mean_conf / 100.0) if mean_conf is not None else 0.75
    word_bonus = min(clean_count, 10) / 10.0
    score = (
        (0.45 * clean_fraction)
        + (0.20 * alnum_char_fraction)
        + (0.20 * conf_factor)
        + (0.15 * word_bonus)
        - (0.50 * malformed_fraction)
    )
    if not usable:
        score = min(score, 0.35)
    return OcrUsability(
        usable=usable,
        strong=strong,
        score=max(0.0, score),
        reasons=tuple(reasons),
        word_count=word_count,
        alnum_word_count=alnum_words,
        clean_word_fraction=clean_fraction,
        malformed_word_fraction=malformed_fraction,
        alnum_char_fraction=alnum_char_fraction,
        mean_confidence=mean_conf,
        max_confidence=max_conf,
    )


def parse_tsv(data, width, height):
    try:
        rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig", errors="strict")), delimiter="\t", quoting=csv.QUOTE_NONE)
        fields = set("level page_num block_num par_num line_num word_num left top width height conf text".split())
        if set(rows.fieldnames or ()) != fields or len(rows.fieldnames or ()) != len(fields):
            raise ValueError
        entries = []
        for idx, row in enumerate(rows):
            if set(row) != fields or None in row.values():
                raise ValueError
            if int(row["level"]) != 5 or not row["text"].strip():
                continue
            page_num = int(row["page_num"])
            x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
            block_num, par_num, line_num, word_num = (
                int(row[k]) for k in ("block_num", "par_num", "line_num", "word_num")
            )
            group = (block_num, par_num, line_num)
            conf = float(row["conf"])
            if not (
                page_num >= 1
                and word_num >= 1
                and x >= 0
                and y >= 0
                and w > 0
                and h > 0
                and x + w <= width
                and y + h <= height
                and (conf == -1 or 0 <= conf <= 100)
                and all(k >= 0 for k in group)
            ):
                raise ValueError
            # Preserve logical reading order strictly via TSV hierarchy, never by rotated x/y coordinates.
            entries.append(((page_num, block_num, par_num, line_num, word_num, idx),
                            OcrWord(row["text"], (x, y, x + w, y + h), group, None if conf == -1 else conf)))
            if len(entries) > 10000:
                raise ExtractionError("resource_limit")
        entries.sort(key=lambda item: item[0])
        return tuple(word for _, word in entries)
    except (ValueError, UnicodeError, TypeError, KeyError, csv.Error):
        raise ExtractionError("invalid_ocr_output") from None


def detect_tesseract(explicit=None):
    explicit = explicit or os.getenv("AI_HOSPITAL_TESSERACT")
    if explicit:
        path = Path(explicit)
        return path if path.is_absolute() and path.is_file() else None
    located = shutil.which("tesseract")
    if located:
        return Path(located).resolve()
    for base in (Path("C:/Program Files"), Path("C:/Program Files (x86)")):
        path = base / "Tesseract-OCR/tesseract.exe"
        if path.is_file():
            return path
    return None


class Tesseract:
    supports_psm = True

    def __init__(self, executable, *, cwd, languages=DEFAULT_OCR_LANGUAGES, tessdata=None):
        if not languages or len(languages) > 4 or any(not re.fullmatch(r"[a-z][a-z0-9_]{1,19}", lang) for lang in languages):
            raise ValueError("Invalid local OCR languages.")
        self.executable, self.cwd = detect_tesseract(executable), cwd
        self.version, self.languages, self.installed = None, tuple(languages), ()
        self.options = []
        if tessdata:
            path = Path(tessdata)
            if not path.is_absolute() or not path.is_dir():
                self.executable = None
            else:
                self.options = ["--tessdata-dir", str(path)]
        if self.executable:
            try:
                code, version = bounded_process([str(self.executable), "--version"], b"", cwd=cwd,
                                                timeout=3, output_limit=16384)
                match = re.search(rb"(?mi)^tesseract\s+([\w.+-]+)", version)
                lang_code, data = bounded_process([str(self.executable), "--list-langs", *self.options], b"", cwd=cwd,
                                                  timeout=3, output_limit=16384)
                if not code and match and not lang_code:
                    self.version = match[1].decode("ascii")
                    self.installed = tuple(line for line in data.decode("utf-8", errors="replace").splitlines()
                                           if re.fullmatch(r"[a-z][a-z0-9_]{1,19}", line))
            except ExtractionError:
                pass

    @property
    def available(self):
        return bool(self.version and set(self.languages) <= set(self.installed))

    @property
    def osd_available(self):
        return bool(self.available and "osd" in self.installed)

    def _run_tsv(self, payload, psm, timeout):
        return bounded_process(
            [str(self.executable), "stdin", "stdout", *self.options,
             "-l", "+".join(self.languages), "--psm", str(psm), "tsv"],
            payload, cwd=self.cwd, timeout=timeout, output_limit=1024 * 1024,
        )

    def recognize(self, image, *, timeout, psm=DEFAULT_OCR_PSM):
        if not self.available:
            raise ExtractionError("ocr_unavailable")
        if psm not in VALID_OCR_PSMS:
            raise ValueError("Invalid local OCR page segmentation mode.")
        started = perf_counter()
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        if encoded.tell() > 16 * 1024 * 1024:
            raise ExtractionError("resource_limit")
        payload = encoded.getvalue()

        used_psm = psm
        osd_fallback = False
        if used_psm == DEFAULT_OCR_PSM and not self.osd_available:
            used_psm = FALLBACK_NO_OSD_PSM
            osd_fallback = True

        code, result = self._run_tsv(payload, used_psm, timeout)
        if code and used_psm == DEFAULT_OCR_PSM:
            # Recover gracefully from insufficient-character OSD failures without crashing.
            remaining = timeout - (perf_counter() - started)
            if remaining <= 0:
                raise ExtractionError("timeout")
            used_psm = FALLBACK_NO_OSD_PSM
            osd_fallback = True
            code, result = self._run_tsv(payload, used_psm, remaining)
        if code:
            raise ExtractionError("invalid_ocr_output")
        words = parse_tsv(result, *image.size)
        return OcrOutput(words, (perf_counter() - started) * 1000, psm=used_psm, osd_fallback=osd_fallback)


def ocr_blocks(page, output, mapping, dimensions):
    groups = {}
    for word in output.words:
        block, paragraph, line = word.group
        groups.setdefault(block, {}).setdefault((paragraph, line), []).append(word)
    blocks = []
    text_lines = []
    for bi, lines in enumerate(groups.values(), 1):
        prefix = f"p{page}/ocr/b{bi}"
        parsed_lines = []
        for li, raw_words in enumerate(lines.values(), 1):
            locator = f"{prefix}/l{li}"
            words = [Word(locator=f"{locator}/w{wi}", text=word.text,
                          raw_ocr_confidence=word.raw_confidence,
                          box=transform_box(mapping, word.bounds, dimensions.width, dimensions.height))
                     for wi, word in enumerate(raw_words, 1)]
            parsed_lines.append(Line(locator=locator, words=words))
            text_lines.append(" ".join(w.text for w in words))
        blocks.append(Block(locator=prefix, method="ocr", lines=parsed_lines))
    return blocks, "\n".join(text_lines)
