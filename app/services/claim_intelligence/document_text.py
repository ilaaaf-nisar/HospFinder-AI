"""Page-level native/OCR orchestration. No persistence or claim interpretation."""
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from time import monotonic, perf_counter
import unicodedata
import warnings

from PIL import Image, ImageOps

from app.schemas.document_extraction import (
    Dimensions,
    ExtractionRequest,
    ExtractionResult,
    OCR_AGREEMENT_CONTRACT_VERSION,
    OcrAgreementSummary,
    PageResult,
    Quality,
    SCHEMA_VERSION,
)
from app.services.claim_intelligence.extraction_process import ExtractionError, bounded_process
from app.services.claim_intelligence.image_preprocess import (
    IDENTITY,
    ImageOptions,
    check_image,
    estimate_skew_angle,
    preprocess,
)
from app.services.claim_intelligence.native_document import (
    inspect_marks, mupdf_layout, mupdf_raster, mupdf_tables, native_lines, package_version, source_dimensions, source_pages,
)
from app.services.claim_intelligence.ocr import (
    DEFAULT_OCR_LANGUAGES, DEFAULT_OCR_PSM, FALLBACK_NO_OSD_PSM, SPARSE_OCR_PSMS,
    SUPPORTED_OCR_LANGUAGES, VALID_OCR_PSMS, Tesseract, assess_ocr_usability, detect_tesseract, ocr_blocks,
)
from app.services.claim_intelligence.ocr_agreement import (
    compare_ocr_passes,
    has_low_confidence_critical_token,
)
from app.services.claim_intelligence.validation import KINDS, MAX_UPLOAD_BYTES

_WORKERS = BoundedSemaphore(2)
_ROTATION_FALLBACK_ANGLES = (180, 270, 90)
OCR_CALIBRATION_POLICY_VERSION = "claims-ocr-calibration-v1.1.0"
OCR_AGREEMENT_SKEW_TRIGGER_DEGREES = 0.4
CALIBRATED_UNROTATED_CONFIDENCE_THRESHOLD = 65.0


@dataclass(frozen=True)
class ExtractionConfig:
    image: ImageOptions = field(default_factory=ImageOptions)
    languages: tuple[str, ...] = DEFAULT_OCR_LANGUAGES
    dpi: int = 200
    max_pages: int = 50
    page_seconds: float = 8.
    document_seconds: float = 45.
    scan_fraction: float = .08
    tesseract_path: str | None = None
    tessdata: str | None = None
    use_optional_renderer: bool = True
    ocr_psm: int = DEFAULT_OCR_PSM
    sparse_ocr_psms: tuple[int, ...] = SPARSE_OCR_PSMS
    allow_rotation_fallback: bool = True
    max_ocr_retries: int = 5
    enable_ocr_agreement: bool = False
    ocr_agreement_confidence_threshold: float = CALIBRATED_UNROTATED_CONFIDENCE_THRESHOLD
    ocr_calibration_policy_version: str = OCR_CALIBRATION_POLICY_VERSION

    @classmethod
    def for_ocr_reliability(cls, **kwargs) -> "ExtractionConfig":
        """Opt-in bounded deskew + calibrated multi-pass OCR agreement configuration (Phases 9.4N / 9.4O)."""
        return cls(enable_ocr_agreement=True, **kwargs)

    def ocr_policy_fingerprint(self) -> str:
        """Deterministic SHA-256 fingerprint of the OCR reliability and calibration policy parameters."""
        payload = {
            "ocr_calibration_policy_version": self.ocr_calibration_policy_version,
            "ocr_agreement_contract_version": OCR_AGREEMENT_CONTRACT_VERSION,
            "enable_ocr_agreement": bool(self.enable_ocr_agreement),
            "skew_trigger_degrees": OCR_AGREEMENT_SKEW_TRIGGER_DEGREES,
            "unrotated_confidence_threshold": float(self.ocr_agreement_confidence_threshold),
            "ocr_psm": int(self.ocr_psm),
            "max_total_passes": 2 if self.enable_ocr_agreement else 1,
            "dpi": int(self.dpi),
            "languages": list(self.languages),
            "image_grayscale": bool(self.image.grayscale),
            "image_deskew": bool(self.image.deskew),
            "image_autocontrast": bool(self.image.autocontrast),
        }
        return sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def __post_init__(self):
        if not (72 <= self.dpi <= 300 and 1 <= self.max_pages <= 50 and
                .1 <= self.page_seconds <= 15 and self.page_seconds <= self.document_seconds <= 90 and
                .01 <= self.scan_fraction <= .9 and self.ocr_psm in VALID_OCR_PSMS and
                len(self.sparse_ocr_psms) <= 2 and all(p in (3, 6, 11) for p in self.sparse_ocr_psms) and
                0 <= self.max_ocr_retries <= 5 and 0.0 <= self.ocr_agreement_confidence_threshold <= 100.0):
            raise ValueError("Invalid extraction limits.")
        if not self.languages or any(lang not in SUPPORTED_OCR_LANGUAGES for lang in self.languages):
            raise ValueError("Unsupported OCR languages; English ('eng') is the default supported language.")


def normalize(raw):
    return "\n".join(" ".join(line.split()) for line in unicodedata.normalize("NFC", raw).splitlines()).strip()


def measure(raw, blocks=(), dimensions=None, image_fraction=None):
    characters = [c for c in raw if not c.isspace()]
    count = len(characters)
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    coverage = None
    if dimensions and blocks and all(block.box for block in blocks):
        # Sum of enclosing block areas, capped for detected overlap; a routing indicator only.
        coverage = min(1., sum((b.box.x1-b.box.x0)*(b.box.y1-b.box.y0) for b in blocks) /
                       (dimensions.width * dimensions.height))
    return Quality(nonwhitespace=count, printable_fraction=sum(c.isprintable() for c in characters)/count if count else None,
                   replacement_count=raw.count("\ufffd"), control_count=sum(unicodedata.category(c) == "Cc" for c in characters),
                   duplicate_line_fraction=1-len(set(lines))/len(lines) if lines else None,
                   image_coverage_fraction=image_fraction, text_coverage_fraction=coverage)


def decide_native(quality, *, has_scan, hidden):
    if hidden or quality.replacement_count or quality.control_count or (
        quality.printable_fraction is not None and quality.printable_fraction < .90
    ) or (quality.duplicate_line_fraction or 0) >= .5:
        return "review" if not has_scan else "mixed"
    if has_scan:
        return "mixed" if quality.nonwhitespace else "ocr"
    return "native" if quality.nonwhitespace else "blank"


def compatibility_key(request, config, *, parser_version, renderer_version, ocr_version, installed_languages=()):
    settings = asdict(config)
    payload = (request.source_sha256, request.mime, SCHEMA_VERSION, parser_version, renderer_version, ocr_version,
               sorted(installed_languages), settings)
    return sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def compatible(request, expected_key, result):
    return (result.status in ("completed", "blank") and result.document_id == request.document_id
            and result.source_sha256 == request.source_sha256 and result.compatibility_key == expected_key)


def result_status(pages):
    if not pages or all(page.status == "failed" for page in pages):
        return "failed"
    if any(page.status == "failed" for page in pages):
        return "partial"
    if any(page.status == "review_required" for page in pages):
        return "review_required"
    return "blank" if all(page.status == "blank" for page in pages) else "completed"


def failed_page(number, reason, *, dims=None, started=None, rotation=0):
    return PageResult(number=number,dimensions=dims,source_rotation=rotation,status="failed",method="none",
                      raw_text=None,normalized_text=None,failure=reason,
                      milliseconds=(perf_counter()-started)*1000 if started is not None else 0)


def _has_ink(image):
    with ImageOps.grayscale(image) as gray:
        lo, hi = gray.getextrema()
        if hi - lo <= 5:
            return False
        cutoff = min(230, hi - max(15, (hi - lo) // 4))
        with gray.point(lambda p: 255 if p < cutoff else 0) as mask:
            return mask.histogram()[255] >= 40


def apply_ocr(page, image, mapping, dpi, config, engine, started, deadline):
    def remaining_budget():
        return min(deadline - monotonic(), config.page_seconds - (perf_counter() - started))

    if remaining_budget() <= 0:
        raise ExtractionError("timeout")
    if engine.version is None or getattr(engine, "available", True) is False:
        raise ExtractionError("ocr_unavailable")

    def run_candidate(options, psm):
        processed, info = preprocess(image, options, mapping, dpi)
        try:
            remaining = remaining_budget()
            if remaining <= 0:
                raise ExtractionError("timeout")
            if getattr(engine, "supports_psm", False):
                output = engine.recognize(processed, timeout=remaining, psm=psm)
            else:
                output = engine.recognize(processed, timeout=remaining)
            blocks, raw = ocr_blocks(page.number, output, info.processed_to_page, page.dimensions)
        finally:
            processed.close()
        if perf_counter() - started > config.page_seconds or monotonic() > deadline:
            raise ExtractionError("timeout")
        return output, info, blocks, raw, assess_ocr_usability(output)

    # Avoid double rotation: when explicit external rotation is configured, run without OSD.
    primary_psm = (
        FALLBACK_NO_OSD_PSM
        if config.image.orientation_degrees != 0 and config.ocr_psm == DEFAULT_OCR_PSM
        else config.ocr_psm
    )
    primary = run_candidate(config.image, primary_psm)
    best = primary
    total_ocr_ms = primary[0].milliseconds
    retries = 0
    usable_candidates = [primary] if primary[4].usable else []
    used_sparse = False
    used_rotation = False
    used_osd_fallback = bool(primary[0].osd_fallback)

    # Sparse PSM fallback only when full-page OCR emitted no words.
    if not best[4].usable and not best[0].words and getattr(engine, "supports_psm", False):
        for sparse_psm in config.sparse_ocr_psms:
            if sparse_psm == primary_psm:
                continue
            if retries >= config.max_ocr_retries or remaining_budget() <= 0.25:
                break
            candidate = run_candidate(config.image, sparse_psm)
            retries += 1
            total_ocr_ms += candidate[0].milliseconds
            if candidate[4].usable:
                usable_candidates.append(candidate)
                if not best[4].usable or candidate[4].score > best[4].score:
                    best = candidate
                    used_sparse = True
                if candidate[4].strong:
                    break

    # Bounded explicit rotation fallback only when needed and no external rotation was already set.
    if (
        not best[4].usable
        and config.allow_rotation_fallback
        and config.image.orientation_degrees == 0
        and retries < config.max_ocr_retries
        and _has_ink(image)
    ):
        for angle in _ROTATION_FALLBACK_ANGLES:
            if retries >= config.max_ocr_retries or remaining_budget() <= 0.25:
                break
            candidate = run_candidate(replace(config.image, orientation_degrees=angle), FALLBACK_NO_OSD_PSM)
            retries += 1
            total_ocr_ms += candidate[0].milliseconds
            if candidate[4].usable:
                usable_candidates.append(candidate)
                if not best[4].usable or candidate[4].score > best[4].score:
                    best = candidate
                    used_rotation = True
                    used_sparse = False
                if candidate[4].strong:
                    break

    ambiguous = False
    if len(usable_candidates) >= 2 and not best[4].strong:
        ranked = sorted(usable_candidates, key=lambda item: item[4].score, reverse=True)
        if ranked[0][4].score - ranked[1][4].score < 0.08:
            ambiguous = True

    output, info, blocks, raw, usability = best
    confidence = [w.raw_confidence for w in output.words if w.raw_confidence is not None]
    confidence_mean = sum(confidence) / len(confidence) if confidence else None
    ocr_flags = []
    if used_osd_fallback:
        ocr_flags.append("ocr_osd_fallback")
    if used_sparse:
        ocr_flags.append("ocr_sparse_fallback")
    if used_rotation:
        ocr_flags.append("ocr_rotation_fallback")
    if not raw:
        ocr_flags.append("ocr_no_text")
    elif not usability.usable:
        ocr_flags.append("ocr_unusable")
    elif ambiguous:
        ocr_flags.append("ocr_ambiguous")

    ocr_agreement: OcrAgreementSummary | None = None
    if config.enable_ocr_agreement and raw and usability.usable and not ambiguous:
        deskew_t0 = perf_counter()
        est_skew = estimate_skew_angle(image, max_angle=5.0)
        deskew_ms = (perf_counter() - deskew_t0) * 1000.0
        trigger_reasons: list[str] = []
        if abs(est_skew) >= OCR_AGREEMENT_SKEW_TRIGGER_DEGREES:
            trigger_reasons.append("detected_skew_angle")
        if has_low_confidence_critical_token(blocks, threshold=config.ocr_agreement_confidence_threshold):
            trigger_reasons.append("low_confidence_critical_token")
        if bool(ocr_flags) or (usability.mean_confidence is not None and usability.mean_confidence < 75.0):
            trigger_reasons.append("ocr_usability_warning")

        if trigger_reasons and remaining_budget() > 0.35:
            if "detected_skew_angle" in trigger_reasons:
                sec_opts = replace(config.image, deskew=True, deskew_angle_override=float(est_skew))
                sec_psm = output.psm if output.psm in VALID_OCR_PSMS else primary_psm
                sec_pass_id = "secondary_deskew"
            else:
                # Contrast normalization at native scale preserves decimal points, minus signs, and slashed zeros.
                sec_opts = replace(config.image, autocontrast=True)
                sec_psm = 6 if getattr(engine, "supports_psm", False) else primary_psm
                sec_pass_id = "secondary_autocontrast_psm6"
            try:
                sec_out, sec_info, sec_blocks, _sec_raw, _sec_u = run_candidate(sec_opts, sec_psm)
                total_ocr_ms += sec_out.milliseconds
                compared, agreed, disagreements = compare_ocr_passes(blocks, sec_blocks)
                if disagreements:
                    ocr_flags.append("ocr_pass_disagreement")
                ocr_agreement = OcrAgreementSummary(
                    passes_executed=2,
                    secondary_triggered=True,
                    secondary_trigger_reasons=trigger_reasons,
                    estimated_skew_degrees=float(est_skew),
                    primary_pass_id="primary_raw",
                    secondary_pass_id=sec_pass_id,
                    primary_psm=output.psm,
                    secondary_psm=sec_out.psm,
                    primary_preprocessing=list(info.operations),
                    secondary_preprocessing=list(sec_info.operations),
                    deskew_milliseconds=deskew_ms,
                    secondary_ocr_milliseconds=sec_out.milliseconds,
                    aligned_regions_compared=compared,
                    agreed_critical_tokens=agreed,
                    disagreements=disagreements,
                )
            except ExtractionError:
                ocr_agreement = OcrAgreementSummary(
                    passes_executed=1,
                    secondary_triggered=False,
                    secondary_trigger_reasons=[*trigger_reasons, "secondary_skipped_budget_or_error"],
                    estimated_skew_degrees=float(est_skew),
                    primary_pass_id="primary_raw",
                    secondary_pass_id=None,
                    primary_psm=output.psm,
                    secondary_psm=None,
                    primary_preprocessing=list(info.operations),
                    secondary_preprocessing=[],
                    deskew_milliseconds=deskew_ms,
                    secondary_ocr_milliseconds=0.0,
                )
        else:
            ocr_agreement = OcrAgreementSummary(
                passes_executed=1,
                secondary_triggered=False,
                secondary_trigger_reasons=trigger_reasons,
                estimated_skew_degrees=float(est_skew),
                primary_pass_id="primary_raw",
                secondary_pass_id=None,
                primary_psm=output.psm,
                secondary_psm=None,
                primary_preprocessing=list(info.operations),
                secondary_preprocessing=[],
                deskew_milliseconds=deskew_ms,
                secondary_ocr_milliseconds=0.0,
            )

    updates = dict(
        preprocessing=info,
        ocr_milliseconds=total_ocr_ms,
        ocr_psm=output.psm,
        ocr_retries=retries,
        ocr_agreement=ocr_agreement,
        milliseconds=(perf_counter() - started) * 1000,
    )
    if page.raw_text and page.raw_text.strip():
        return PageResult.model_validate({
            **page.model_dump(), **updates, "status": "review_required", "method": "mixed",
            "supplemental_ocr_text": raw, "supplemental_blocks": blocks,
            "quality": page.quality.model_copy(update={"mean_raw_ocr_confidence": confidence_mean}),
            "warnings": [*page.warnings, "mixed_merge_unverified", *ocr_flags],
        })
    final_status = "completed" if (raw and usability.usable and not ambiguous) else "review_required"
    return PageResult.model_validate({
        **page.model_dump(), **updates, "status": final_status,
        "method": "ocr", "raw_text": raw, "normalized_text": normalize(raw), "blocks": blocks,
        "reading_order": "engine_order",
        "quality": measure(raw).model_copy(update={"mean_raw_ocr_confidence": confidence_mean}),
        "warnings": [*page.warnings, *ocr_flags],
    })


def pdf_page(source, optional, number, config, engine, deadline):
    started = perf_counter()
    dims, rotation = source_dimensions(source), source.rotation % 360
    if rotation not in (0,90,180,270):
        raise ExtractionError("malformed_document")
    regions, unknown, hidden, graphics = inspect_marks(source,dims)
    area = min(1.,sum((r.box.x1-r.box.x0)*(r.box.y1-r.box.y0) for r in regions)/(dims.width*dims.height))
    raw = source.extract_text() or ""
    layout = mupdf_layout(optional,number,dims) if optional is not None else native_lines(number,raw)
    quality = measure(raw,layout,dims,None if unknown else area)
    has_scan = unknown or area >= config.scan_fraction or bool(regions and not raw.strip())
    path = decide_native(quality,has_scan=has_scan,hidden=hidden)
    flags = ["reading_order_unverified"] if raw.strip() else []
    if raw.strip() and optional is None:
        flags.extend(("native_geometry_unavailable","table_geometry_unavailable"))
    if quality.replacement_count or quality.control_count or hidden or (quality.printable_fraction or 1) < .90:
        flags.append("bad_unicode")
    if (quality.duplicate_line_fraction or 0) >= .5:
        flags.append("duplicate_text")
    if has_scan:
        flags.append("scan_region")
        if raw.strip() and (quality.nonwhitespace or 0) < 40:
            flags.append("sparse_native")
    tables = []
    if optional is not None and graphics and raw.strip() and not has_scan:
        try:
            tables = mupdf_tables(optional,number,dims)
            if tables:
                flags.append("table_partial")
        except Exception:
            flags.append("table_geometry_unavailable")
    if path == "blank" and graphics:
        path = "ocr"
    if perf_counter()-started >= config.page_seconds or monotonic() >= deadline:
        return failed_page(number,"timeout",dims=dims,started=started,rotation=rotation)
    base = PageResult(number=number,dimensions=dims,source_rotation=rotation,
                      status={"blank":"blank","native":"completed"}.get(path,"review_required"),
                      method="native" if raw.strip() else "none",raw_text=raw if raw.strip() else "",
                      normalized_text=normalize(raw),blocks=layout,tables=tables,quality=quality,
                      reading_order="source_stream" if raw.strip() else "unavailable",warnings=flags,
                      milliseconds=(perf_counter()-started)*1000)
    if path in ("native","blank","review"):
        return base
    try:
        if not getattr(engine,"available",bool(engine.version)):
            raise ExtractionError("ocr_unavailable")
        if len(regions) == 1 and not unknown and not hidden and rotation == 0:
            image, mapping = regions[0].raster()
            dpi = None  # Native embedded pixels are not a fixed-DPI page render.
        elif optional is not None:
            image,mapping = mupdf_raster(optional,config.dpi)
            dpi = float(config.dpi)
        else:
            raise ExtractionError("renderer_unavailable")
        with image:
            return apply_ocr(base,image,mapping,dpi,config,engine,started,deadline)
    except ExtractionError as error:
        if base.raw_text:
            return base.model_copy(update={"failure":error.reason,"milliseconds":(perf_counter()-started)*1000})
        return failed_page(number,error.reason,dims=dims,started=started,rotation=rotation)


def image_page(contents, kind, config, engine, deadline):
    started = perf_counter()
    dims = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error",Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(contents),formats=[kind]) as loaded:
                check_image(*loaded.size)
                if getattr(loaded,"n_frames",1) != 1:
                    raise ExtractionError("unsupported_document")
                loaded.verify()
            with Image.open(io.BytesIO(contents),formats=[kind]) as loaded:
                loaded.load()
                dims = Dimensions(width=float(loaded.width),height=float(loaded.height),units="pixels")
                with ImageOps.grayscale(loaded) as gray:
                    lo,hi = gray.getextrema()
                blank = hi-lo <= 2 and lo >= 245
                base = PageResult(number=1,dimensions=dims,status="blank" if blank else "review_required",
                                  method="none",raw_text="" if blank else None,normalized_text="" if blank else None,
                                  milliseconds=(perf_counter()-started)*1000)
                if blank:
                    return base
                with loaded.convert("RGB") as image:
                    return apply_ocr(base,image,IDENTITY,None,config,engine,started,deadline)
    except ExtractionError as error:
        return failed_page(1,error.reason,dims=dims,started=started)
    except (Image.DecompressionBombError,Image.DecompressionBombWarning):
        return failed_page(1,"resource_limit",dims=dims,started=started)
    except (OSError,ValueError,SyntaxError):
        return failed_page(1,"malformed_document",dims=dims,started=started)


def versions(config):
    return package_version("pypdf"), package_version("PyMuPDF") if config.use_optional_renderer else None


def extract_local(request, contents, config, engine):
    """Child/fixture entry point. Runtime callers use the bounded ExtractionRunner."""
    start = perf_counter()
    deadline = monotonic()+config.document_seconds
    parser, renderer = versions(config)
    key = compatibility_key(request,config,parser_version=parser,renderer_version=renderer,ocr_version=engine.version,
                            installed_languages=getattr(engine,"installed",()))
    pages, failure, open_ms = [], None, None
    try:
        if len(contents)>MAX_UPLOAD_BYTES:
            raise ExtractionError("resource_limit")
        if sha256(contents).hexdigest() != request.source_sha256:
            raise ExtractionError("integrity_mismatch")
        kind, _, magic = KINDS[request.mime]
        if not contents.startswith(magic):
            raise ExtractionError("unsupported_document")
        if kind == "PNG" and not contents.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82") or (
            kind == "JPEG" and not contents.endswith(b"\xff\xd9")
        ):
            raise ExtractionError("malformed_document")
        if kind == "PDF":
            started = perf_counter()
            document = source_pages(contents,config.max_pages)
            with ExitStack() as opened:
                opened.enter_context(document)
                optional = None
                if renderer:
                    import pymupdf
                    optional = opened.enter_context(pymupdf.open(stream=contents,filetype="pdf"))
                open_ms = (perf_counter()-started)*1000
                for idx, page in enumerate(document.pages,1):
                    if monotonic() >= deadline:
                        pages.append(failed_page(idx,"timeout"))
                        continue
                    try:
                        pages.append(pdf_page(page,optional[idx-1] if optional is not None else None,idx,config,engine,deadline))
                    except ExtractionError as error:
                        pages.append(failed_page(idx,error.reason))
                    except Exception:
                        pages.append(failed_page(idx,"parser_failed"))
        else:
            pages.append(image_page(contents,kind,config,engine,deadline))
    except ExtractionError as error:
        failure = error.reason
    except Exception:
        failure = "parser_failed"
    if failure is None and pages and all(p.status == "failed" for p in pages):
        failure = pages[0].failure
    return ExtractionResult(document_id=request.document_id,source_sha256=request.source_sha256,compatibility_key=key,
                            pages=pages,status="failed" if failure and not pages else result_status(pages),failure=failure,
                            parser_version=parser,renderer_version=renderer,ocr_version=engine.version,
                            requested_languages=config.languages,open_milliseconds=open_ms,
                            total_milliseconds=(perf_counter()-start)*1000)


class ExtractionRunner:
    def __init__(self, config=None, *, scratch_root=None):
        self.config = config or ExtractionConfig()
        self.scratch_root = scratch_root

    def extract(self, request, contents):
        if not isinstance(request,ExtractionRequest):
            raise ValueError("Typed extraction request required.")
        config = self.config
        started = perf_counter()
        try:
            if len(contents)>MAX_UPLOAD_BYTES:
                raise ExtractionError("resource_limit")
            if sha256(contents).hexdigest() != request.source_sha256:
                raise ExtractionError("integrity_mismatch")
            if not _WORKERS.acquire(blocking=False):
                raise ExtractionError("resource_limit")
            try:
                with TemporaryDirectory(prefix="claims-pages-",dir=self.scratch_root) as scratch:
                    settings = asdict(config)
                    exe = detect_tesseract(config.tesseract_path)
                    settings["tesseract_path"] = str(exe) if exe else config.tesseract_path
                    worker = Path(__file__).resolve().with_name("extraction_worker.py")
                    command = [sys.executable,"-I",str(worker),request.model_dump_json(),json.dumps(settings)]
                    code,out = bounded_process(command,contents,cwd=scratch,timeout=config.document_seconds,
                                               output_limit=2*1024*1024,tree=True)
                    if code:
                        raise ExtractionError("parser_failed")
                    try:
                        result = ExtractionResult.model_validate_json(out)
                    except ValueError:
                        raise ExtractionError("parser_failed") from None
                    if (result.document_id,result.source_sha256) != (request.document_id,request.source_sha256):
                        raise ExtractionError("parser_failed")
            finally:
                _WORKERS.release()
            return result.model_copy(update={"total_milliseconds":(perf_counter()-started)*1000})
        except (OSError,ExtractionError) as error:
            failure = error.reason if isinstance(error,ExtractionError) else "temporary_storage_failed"
            parser,renderer = versions(config)
            return ExtractionResult(document_id=request.document_id,source_sha256=request.source_sha256,
                    status="failed",pages=[],failure=failure,compatibility_key=compatibility_key(request,config,
                    parser_version=parser,renderer_version=renderer,ocr_version=None),
                    parser_version=parser,renderer_version=renderer,ocr_version=None,
                    requested_languages=config.languages,total_milliseconds=(perf_counter()-started)*1000)

