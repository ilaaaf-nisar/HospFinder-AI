"""Versioned, page-local document evidence for benign claims extraction."""
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, model_validator

SCHEMA_VERSION = "claims-pages-v1"
Failure = Literal["unsupported_document", "encrypted_document", "malformed_document", "resource_limit",
                  "ocr_unavailable", "renderer_unavailable", "timeout", "invalid_ocr_output", "parser_failed",
                  "temporary_storage_failed", "source_missing", "integrity_mismatch", "invalid_state", "unauthorized"]
Warning = Literal["native_geometry_unavailable", "sparse_native", "bad_unicode", "duplicate_text",
                  "scan_region", "reading_order_unverified", "mixed_merge_unverified", "ocr_no_text",
                  "ocr_unusable", "ocr_ambiguous", "ocr_sparse_fallback", "ocr_rotation_fallback",
                  "ocr_osd_fallback", "ocr_pass_disagreement", "table_geometry_unavailable", "table_partial"]
OCR_AGREEMENT_CONTRACT_VERSION = "claims-ocr-agreement-v1.0.0"
OCR_CALIBRATION_POLICY_VERSION = "claims-ocr-calibration-v1.1.0"
OCR_AGREEMENT_SKEW_TRIGGER_DEGREES = 0.4
CALIBRATED_UNROTATED_CONFIDENCE_THRESHOLD = 65.0
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Nonnegative = Annotated[FiniteFloat, Field(ge=0)]
Positive = Annotated[FiniteFloat, Field(gt=0)]


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class ExtractionRequest(Contract):
    document_id: UUID
    source_sha256: Digest
    mime: Literal["application/pdf", "image/png", "image/jpeg"]


class Box(Contract):
    x0: Nonnegative
    y0: Nonnegative
    x1: Positive
    y1: Positive

    @model_validator(mode="after")
    def area(self):
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("Empty evidence bounding box.")
        return self


class Dimensions(Contract):
    width: Positive
    height: Positive
    units: Literal["pdf_points", "pixels"]


class Word(Contract):
    locator: str
    text: str
    box: Box | None = None
    raw_ocr_confidence: Annotated[FiniteFloat, Field(ge=0, le=100)] | None = None


class Line(Contract):
    locator: str
    words: list[Word]
    box: Box | None = None


class Block(Contract):
    locator: str
    method: Literal["native", "ocr"]
    lines: list[Line]
    box: Box | None = None


class Cell(Contract):
    locator: str
    row: Annotated[int, Field(ge=0)]
    column: Annotated[int, Field(ge=0)]
    text: str | None
    box: Box | None


class Table(Contract):
    locator: str
    box: Box
    cells: list[Cell]
    method: Literal["native"] = "native"
    uncertain: bool


class Preprocessing(Contract):
    operations: list[str]
    parameters: dict[str, FiniteFloat | bool]
    original_width: Annotated[int, Field(gt=0)]
    original_height: Annotated[int, Field(gt=0)]
    processed_width: Annotated[int, Field(gt=0)]
    processed_height: Annotated[int, Field(gt=0)]
    rotation_degrees: FiniteFloat
    # Output pixels -> original top-left page coordinates. x'=a*x+b*y+c, y'=d*x+e*y+f.
    processed_to_page: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
    render_dpi: Positive | None = None


class Quality(Contract):
    nonwhitespace: Annotated[int, Field(ge=0)] | None = None
    printable_fraction: Annotated[FiniteFloat, Field(ge=0, le=1)] | None = None
    replacement_count: Annotated[int, Field(ge=0)] | None = None
    control_count: Annotated[int, Field(ge=0)] | None = None
    duplicate_line_fraction: Annotated[FiniteFloat, Field(ge=0, le=1)] | None = None
    image_coverage_fraction: Annotated[FiniteFloat, Field(ge=0, le=1)] | None = None
    text_coverage_fraction: Annotated[FiniteFloat, Field(ge=0, le=1)] | None = None
    mean_raw_ocr_confidence: Annotated[FiniteFloat, Field(ge=0, le=100)] | None = None
    confidence_is_calibrated: Literal[False] = False


class OcrFieldDisagreement(Contract):
    agreement_status: Literal["conflicting", "missing_in_secondary", "missing_in_primary"]
    token_class: Literal["identifier", "monetary", "date", "lab_measurement", "critical_numeric"]
    primary_line_locator: str | None = None
    primary_word_locator: str | None = None
    primary_text: str
    secondary_text: str | None = None
    primary_confidence: Annotated[FiniteFloat, Field(ge=0, le=100)] | None = None
    secondary_confidence: Annotated[FiniteFloat, Field(ge=0, le=100)] | None = None
    normalized_primary: str
    normalized_secondary: str | None = None
    source_box: Box | None = None
    disagreement_kinds: list[str] = Field(default_factory=list)
    char_diffs: list[str] = Field(default_factory=list)
    material_uncertainty_reason: str


class OcrAgreementSummary(Contract):
    contract_version: str = OCR_AGREEMENT_CONTRACT_VERSION
    passes_executed: Annotated[int, Field(ge=1, le=2)] = 1
    secondary_triggered: bool = False
    secondary_trigger_reasons: list[str] = Field(default_factory=list)
    estimated_skew_degrees: FiniteFloat = 0.0
    primary_pass_id: str = "primary_raw"
    secondary_pass_id: str | None = None
    primary_psm: Annotated[int, Field(ge=0)] | None = None
    secondary_psm: Annotated[int, Field(ge=0)] | None = None
    primary_preprocessing: list[str] = Field(default_factory=list)
    secondary_preprocessing: list[str] = Field(default_factory=list)
    deskew_milliseconds: Nonnegative = 0.0
    secondary_ocr_milliseconds: Nonnegative = 0.0
    aligned_regions_compared: Annotated[int, Field(ge=0)] = 0
    agreed_critical_tokens: Annotated[int, Field(ge=0)] = 0
    disagreements: list[OcrFieldDisagreement] = Field(default_factory=list)


class PageResult(Contract):
    number: Annotated[int, Field(gt=0)]
    dimensions: Dimensions | None
    # Geometry is always in the source's unrotated top-left page frame.
    coordinate_system: Literal["source_top_left_unrotated"] = "source_top_left_unrotated"
    source_rotation: Literal[0, 90, 180, 270] = 0
    status: Literal["completed", "blank", "failed", "review_required"]
    method: Literal["native", "ocr", "mixed", "none"]
    raw_text: str | None
    normalized_text: str | None
    supplemental_ocr_text: str | None = None
    blocks: list[Block] = Field(default_factory=list)
    supplemental_blocks: list[Block] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    reading_order: Literal["source_stream", "engine_order", "unavailable"] = "unavailable"
    quality: Quality = Field(default_factory=Quality)
    preprocessing: Preprocessing | None = None
    warnings: list[Warning] = Field(default_factory=list)
    failure: Failure | None = None
    milliseconds: Nonnegative = 0
    ocr_milliseconds: Nonnegative | None = None
    ocr_psm: Annotated[int, Field(ge=0)] | None = None
    ocr_retries: Annotated[int, Field(ge=0)] = 0
    ocr_agreement: OcrAgreementSummary | None = None

    @model_validator(mode="after")
    def review_geometry(self):
        objects = []
        for block in (*self.blocks, *self.supplemental_blocks):
            objects.append(block)
            for line in block.lines:
                objects.extend([line, *line.words])
        for table in self.tables:
            objects.extend([table, *table.cells])
        locators = [item.locator for item in objects]
        if len(set(locators)) != len(locators) or any(not loc.startswith(f"p{self.number}/") for loc in locators):
            raise ValueError("Invalid page evidence locator.")
        for item in objects:
            if item.box and (self.dimensions is None or item.box.x1 > self.dimensions.width
                             or item.box.y1 > self.dimensions.height):
                raise ValueError("Evidence box outside source page.")
        if self.status == "completed" and (self.failure or not self.raw_text or not self.raw_text.strip()):
            raise ValueError("Incomplete page cannot be completed.")
        if self.status == "blank" and self.raw_text != "":
            raise ValueError("Blank page requires an empty extracted string.")
        return self


class ExtractionResult(Contract):
    document_id: UUID
    source_sha256: Digest
    schema_version: Literal["claims-pages-v1"] = SCHEMA_VERSION
    status: Literal["completed", "partial", "blank", "failed", "review_required"]
    pages: list[PageResult]
    failure: Failure | None = None
    compatibility_key: Digest
    parser_version: str | None
    renderer_version: str | None
    ocr_version: str | None
    requested_languages: tuple[str, ...]
    open_milliseconds: Nonnegative | None = None
    total_milliseconds: Nonnegative

    @model_validator(mode="after")
    def prevent_overclaim(self):
        if [p.number for p in self.pages] != list(range(1, len(self.pages) + 1)):
            raise ValueError("Original page sequence required.")
        if self.status == "completed" and (not self.pages or self.failure or
                any(p.status not in ("completed", "blank") for p in self.pages)):
            raise ValueError("An incomplete document cannot be completed.")
        return self
