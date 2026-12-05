"""Strict, versioned, evidence-grounded structured extraction schemas for 10 English medical claim categories."""
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import re
from typing import Annotated, Generic, Literal, TypeVar, Union
from uuid import UUID

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    StringConstraints,
    WithJsonSchema,
    model_validator,
)

from app.schemas.document_extraction import Box, Digest, Nonnegative

STRUCTURED_EXTRACTION_SCHEMA_VERSION = "claims-structured-v1.0.0"
VALIDATION_CONFIG_VERSION = "claims-validation-v1.0.0"
REVIEW_ROUTING_VALIDATION_CONFIG_VERSION = "claims-validation-review-routing-v2.0.0"
OCR_AWARE_VALIDATION_CONFIG_VERSION = "claims-validation-ocr-aware-v3.0.0"
PRESCRIPTION_SAFETY_VALIDATION_CONFIG_VERSION = "claims-validation-prescription-safety-v4.0.0"
PRESCRIPTION_AND_NUMERIC_SAFETY_VALIDATION_CONFIG_VERSION = "claims-validation-prescription-numeric-safety-v4.1.0"
HYBRID_FINANCIAL_SAFETY_VALIDATION_CONFIG_VERSION = "claims-validation-hybrid-financial-v4.2.0"

KnownDocumentCategory = Literal[
    "medical_invoice",
    "claim_form",
    "discharge_summary",
    "prescription",
    "laboratory_report",
    "diagnostic_report",
    "consultation_report",
    "insurance_authorization",
    "explanation_of_benefits",
    "claim_settlement",
]

ObservationStatus = Literal[
    "observed",
    "derived",
    "not_found",
    "unreadable",
    "ambiguous",
    "conflicting",
    "not_applicable",
]

DatePrecision = Literal["year", "year_month", "day", "datetime", "ambiguous"]
CurrencyStatus = Literal["observed", "inherited_document", "ambiguous", "missing"]
ExtractionMethodTag = Literal["native", "ocr", "mixed", "manual", "canonical_reference"]
ReviewStatus = Literal["validated", "review_required", "rejected", "not_evaluable", "withheld"]
ValidationSeverity = Literal["error", "warning", "info"]
ValidationOutcome = Literal["passed", "failed", "not_evaluable", "warning"]
ValidationLayer = Literal[
    "json_structural",
    "category_schema",
    "observation_status",
    "evidence_provenance",
    "financial_consistency",
    "temporal_consistency",
    "cross_field_consistency",
    "review_policy",
]
ReviewDecisionOrigin = Literal[
    "model_predicted_uncertainty",
    "deterministic_source_evidence",
    "schema_validation",
    "financial_validation",
    "temporal_validation",
    "evidence_verification",
]
ClinicalCertainty = Literal["documented", "suspected", "ruled_out", "negated", "history_of", "unspecified"]
LabResultType = Literal["numeric", "qualitative", "comparator", "non_numeric", "pending", "indeterminate"]

ShortText = Annotated[str, StringConstraints(min_length=1, max_length=160)]
BoundedText = Annotated[str, StringConstraints(min_length=1, max_length=1000)]
NarrativeText = Annotated[str, StringConstraints(min_length=1, max_length=4000)]
CurrencyCode = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
LocatorString = Annotated[str, StringConstraints(min_length=1, max_length=100)]

_DECIMAL_STR_RE = re.compile(r"^-?\d{1,13}(?:\.\d{1,4})?$")
_ISO_YEAR_RE = re.compile(r"^\d{4}$")
_ISO_YM_RE = re.compile(r"^\d{4}-\d{2}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?$")


def _parse_canonical_decimal(value):
    if isinstance(value, bool) or isinstance(value, float) or isinstance(value, int):
        raise ValueError("Decimal values must be Decimal or canonical decimal strings; binary floats and ints are rejected.")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, str):
        if not _DECIMAL_STR_RE.fullmatch(value):
            raise ValueError("Decimal string must match finite canonical format ^-?\\d{1,13}(?:\\.\\d{1,4})?$.")
        try:
            dec = Decimal(value)
        except InvalidOperation:
            raise ValueError("Invalid decimal value.") from None
    else:
        raise ValueError("Unsupported decimal input type.")
    if not dec.is_finite():
        raise ValueError("Non-finite decimal value (NaN/Infinity) rejected.")
    tup = dec.as_tuple()
    if isinstance(tup.exponent, int) and tup.exponent < -4:
        raise ValueError("Decimal scale cannot exceed 4 fractional digits.")
    if abs(dec) > Decimal("9999999999999.9999"):
        raise ValueError("Decimal magnitude exceeds maximum bound.")
    return dec


def _serialize_decimal(value: Decimal) -> str:
    return format(value, "f")


CanonicalDecimal = Annotated[
    Decimal,
    BeforeValidator(_parse_canonical_decimal),
    PlainSerializer(_serialize_decimal, return_type=str, when_used="json"),
    WithJsonSchema(
        {
            "type": "string",
            "pattern": r"^-?\d{1,13}(?:\.\d{1,4})?$",
            "description": "Finite canonical base-10 decimal string (no binary float, NaN, or Infinity).",
        }
    ),
]


def _parse_strict_uuid(value):
    if isinstance(value, UUID):
        return value
    if isinstance(value, str):
        return UUID(value)
    raise ValueError("UUID must be a UUID instance or canonical UUID string.")


StrictUUID = Annotated[
    UUID,
    BeforeValidator(_parse_strict_uuid),
    WithJsonSchema({"type": "string", "format": "uuid"}),
]


class StrictClaimModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class EvidenceLocator(StrictClaimModel):
    document_id: StrictUUID
    source_sha256: Digest
    page_number: Annotated[int, Field(gt=0, le=50)]
    logical_group_index: Annotated[int, Field(gt=0, le=50)]
    block_locator: LocatorString | None = None
    line_locator: LocatorString | None = None
    word_locator: LocatorString | None = None
    table_locator: LocatorString | None = None
    cell_locator: LocatorString | None = None
    char_start: Annotated[int, Field(ge=0)] | None = None
    char_end: Annotated[int, Field(gt=0)] | None = None
    source_text: BoundedText
    box: Box | None = None
    extraction_method: ExtractionMethodTag
    limitations: list[ShortText] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def verify_locator_consistency(self):
        prefix = f"p{self.page_number}/"
        for loc in (self.block_locator, self.line_locator, self.word_locator, self.table_locator, self.cell_locator):
            if loc is not None and not loc.startswith(prefix):
                raise ValueError("Evidence locator prefix must match page_number.")
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must be provided together.")
        if self.char_start is not None and self.char_end is not None and self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start.")
        return self


class DerivationProvenance(StrictClaimModel):
    formula: ShortText
    operand_paths: list[ShortText] = Field(min_length=1, max_length=20)
    rounding_policy: ShortText = "ROUND_HALF_UP_2DP"
    algorithm_version: ShortText = VALIDATION_CONFIG_VERSION


class AlternativeObservation(StrictClaimModel):
    raw_value: BoundedText
    evidence: list[EvidenceLocator] = Field(min_length=1, max_length=5)
    note: ShortText | None = None


class MoneyValue(StrictClaimModel):
    amount: CanonicalDecimal
    currency: CurrencyCode | None = None
    currency_status: CurrencyStatus = "missing"

    @model_validator(mode="after")
    def verify_nonnegative_and_currency(self):
        if self.amount < Decimal("0"):
            raise ValueError("Non-negative MoneyValue cannot be negative; use SignedMoneyValue for credits/adjustments.")
        if self.currency is not None and self.currency_status not in ("observed", "inherited_document"):
            raise ValueError("Currency code requires currency_status of 'observed' or 'inherited_document'.")
        if self.currency is None and self.currency_status in ("observed", "inherited_document"):
            raise ValueError("Observed/inherited currency_status requires a 3-letter ISO currency code.")
        return self


class SignedMoneyValue(StrictClaimModel):
    """Permits legitimate negative credits, discounts, reversals, or adjustments."""
    amount: CanonicalDecimal
    currency: CurrencyCode | None = None
    currency_status: CurrencyStatus = "missing"
    sign_semantics: Literal["charge", "credit_or_discount", "adjustment", "unspecified"] = "unspecified"

    @model_validator(mode="after")
    def verify_currency(self):
        if self.currency is not None and self.currency_status not in ("observed", "inherited_document"):
            raise ValueError("Currency code requires currency_status of 'observed' or 'inherited_document'.")
        if self.currency is None and self.currency_status in ("observed", "inherited_document"):
            raise ValueError("Observed/inherited currency_status requires a 3-letter ISO currency code.")
        return self


class QuantityValue(StrictClaimModel):
    value: CanonicalDecimal
    unit: ShortText | None = None

    @model_validator(mode="after")
    def verify_nonnegative(self):
        if self.value < Decimal("0"):
            raise ValueError("Quantity cannot be negative.")
        return self


class PercentageValue(StrictClaimModel):
    value: CanonicalDecimal

    @model_validator(mode="after")
    def verify_range(self):
        if not Decimal("0") <= self.value <= Decimal("100"):
            raise ValueError("Percentage must be between 0 and 100.")
        return self


class MeasurementValue(StrictClaimModel):
    value_numeric: CanonicalDecimal | None = None
    value_text: ShortText | None = None
    comparator: Literal["<", "<=", ">", ">=", "=", "~"] | None = None
    unit: ShortText | None = None

    @model_validator(mode="after")
    def verify_nonempty(self):
        if self.value_numeric is None and self.value_text is None:
            raise ValueError("MeasurementValue requires value_numeric or value_text.")
        return self


class DateObservationValue(StrictClaimModel):
    iso_value: ShortText | None = None
    raw_text: ShortText
    precision: DatePrecision

    @model_validator(mode="after")
    def verify_precision_and_calendar(self):
        if self.precision == "ambiguous":
            if self.iso_value is not None:
                raise ValueError("Ambiguous dates must keep iso_value null instead of guessing day/month order.")
            return self
        if self.iso_value is None:
            raise ValueError("Non-ambiguous DateObservationValue requires iso_value.")
        if self.precision == "year":
            if not _ISO_YEAR_RE.fullmatch(self.iso_value):
                raise ValueError("Year precision requires YYYY.")
            year = int(self.iso_value)
            if not 1900 <= year <= 2100:
                raise ValueError("Year out of valid range.")
        elif self.precision == "year_month":
            if not _ISO_YM_RE.fullmatch(self.iso_value):
                raise ValueError("Year-month precision requires YYYY-MM.")
            y, m = int(self.iso_value[:4]), int(self.iso_value[5:7])
            if not (1900 <= y <= 2100 and 1 <= m <= 12):
                raise ValueError("Invalid year-month.")
        elif self.precision == "day":
            if not _ISO_DATE_RE.fullmatch(self.iso_value):
                raise ValueError("Day precision requires YYYY-MM-DD.")
            date.fromisoformat(self.iso_value)
        elif self.precision == "datetime":
            if not _ISO_DT_RE.fullmatch(self.iso_value):
                raise ValueError("Datetime precision requires ISO-8601 datetime.")
            datetime.fromisoformat(self.iso_value.replace("Z", "+00:00"))
        return self


class IdentifierValue(StrictClaimModel):
    """Preserves leading zeros and exact formatting as a strict string."""
    value: Annotated[str, StringConstraints(min_length=1, max_length=120)]
    scheme: ShortText | None = None


T = TypeVar("T")


class ExtractedField(StrictClaimModel, Generic[T]):
    value: T | None = None
    raw_text: BoundedText | None = None
    status: ObservationStatus
    evidence: list[EvidenceLocator] = Field(default_factory=list, max_length=10)
    derivation: DerivationProvenance | None = None
    alternatives: list[AlternativeObservation] = Field(default_factory=list, max_length=5)
    uncertainty_note: ShortText | None = None

    @model_validator(mode="after")
    def enforce_observation_semantics(self):
        st = self.status
        if st == "observed":
            if self.value is None:
                raise ValueError("Observed field must have a non-null value.")
            if not self.evidence:
                raise ValueError("Observed field must include supporting source evidence.")
            if self.derivation is not None:
                raise ValueError("Observed field cannot carry derivation provenance; use status='derived'.")
        elif st == "derived":
            if self.value is None:
                raise ValueError("Derived field must have a non-null value.")
            if self.derivation is None:
                raise ValueError("Derived field requires derivation provenance.")
        elif st in ("not_found", "unreadable", "not_applicable"):
            if self.value is not None:
                raise ValueError(f"Field with status='{st}' must have null value.")
        elif st == "conflicting":
            if self.value is not None:
                raise ValueError("Conflicting field must hold aggregate value null until human review.")
            if len(self.alternatives) < 2:
                raise ValueError("Conflicting field must preserve at least two alternative observations.")
        elif st == "ambiguous":
            if self.value is not None:
                if not (isinstance(self.value, DateObservationValue) and self.value.precision == "ambiguous"):
                    raise ValueError("Ambiguous field must hold scalar value null (except ambiguous DateObservationValue).")
            if not self.alternatives and not self.uncertainty_note and not self.evidence:
                raise ValueError("Ambiguous field requires alternatives, evidence, or uncertainty_note.")
        return self


TextField = ExtractedField[BoundedText]
NarrativeField = ExtractedField[NarrativeText]
MoneyField = ExtractedField[MoneyValue]
SignedMoneyField = ExtractedField[SignedMoneyValue]
DateField = ExtractedField[DateObservationValue]
IdentifierField = ExtractedField[IdentifierValue]
QuantityField = ExtractedField[QuantityValue]
PercentageField = ExtractedField[PercentageValue]
MeasurementField = ExtractedField[MeasurementValue]
CurrencyField = ExtractedField[CurrencyCode]
BoolFlagField = ExtractedField[bool]


def not_found_field() -> dict:
    return {"value": None, "status": "not_found"}


def _nf(field_cls):
    return Field(default_factory=lambda: field_cls(status="not_found"))


# --- Reusable domain composites ---


class PersonInfo(StrictClaimModel):
    full_name: TextField = _nf(TextField)
    person_reference: IdentifierField = _nf(IdentifierField)
    date_of_birth: DateField = _nf(DateField)
    sex: TextField = _nf(TextField)
    contact_reference: TextField = _nf(TextField)


class HealthcareProviderInfo(StrictClaimModel):
    facility_name: TextField = _nf(TextField)
    facility_identifier: IdentifierField = _nf(IdentifierField)
    tax_registration_number: IdentifierField = _nf(IdentifierField)
    department: TextField = _nf(TextField)
    clinician_name: TextField = _nf(TextField)
    clinician_identifier: IdentifierField = _nf(IdentifierField)


class InsuranceInfo(StrictClaimModel):
    insurer_name: TextField = _nf(TextField)
    plan_name: TextField = _nf(TextField)
    policy_reference: IdentifierField = _nf(IdentifierField)
    membership_reference: IdentifierField = _nf(IdentifierField)
    network_name: TextField = _nf(TextField)


class ClinicalStatement(StrictClaimModel):
    statement: TextField
    code: IdentifierField = _nf(IdentifierField)
    code_system: TextField = _nf(TextField)
    certainty: ClinicalCertainty = "documented"
    qualifier_note: ShortText | None = None


# --- Category 1: Medical Invoice (Task 6) ---


class InvoiceLineItem(StrictClaimModel):
    line_index: Annotated[int, Field(gt=0, le=500)]
    description: TextField
    billing_code: IdentifierField = _nf(IdentifierField)
    service_date: DateField = _nf(DateField)
    quantity: QuantityField = _nf(QuantityField)
    unit_price: MoneyField = _nf(MoneyField)
    discount: SignedMoneyField = _nf(SignedMoneyField)
    tax: MoneyField = _nf(MoneyField)
    line_amount: SignedMoneyField = _nf(SignedMoneyField)


class MedicalInvoiceExtraction(StrictClaimModel):
    category: Literal["medical_invoice"] = "medical_invoice"
    invoice_reference: IdentifierField = _nf(IdentifierField)
    invoice_date: DateField = _nf(DateField)
    provider: HealthcareProviderInfo = Field(default_factory=HealthcareProviderInfo)
    patient: PersonInfo = Field(default_factory=PersonInfo)
    service_dates: list[DateField] = Field(default_factory=list, max_length=50)
    line_items: list[InvoiceLineItem] = Field(default_factory=list, max_length=500)
    discounts: list[SignedMoneyField] = Field(default_factory=list, max_length=50)
    tax: MoneyField = _nf(MoneyField)
    subtotal: MoneyField = _nf(MoneyField)
    invoice_total: SignedMoneyField = _nf(SignedMoneyField)
    amount_paid: MoneyField = _nf(MoneyField)
    outstanding_amount: SignedMoneyField = _nf(SignedMoneyField)
    currency: CurrencyField = _nf(CurrencyField)
    payment_status: TextField = _nf(TextField)


# --- Category 2: Claim Form (Task 7) ---


class ClaimFormExtraction(StrictClaimModel):
    category: Literal["claim_form"] = "claim_form"
    claim_reference: IdentifierField = _nf(IdentifierField)
    documented_claim_type: TextField = _nf(TextField)
    claimant: PersonInfo = Field(default_factory=PersonInfo)
    patient: PersonInfo = Field(default_factory=PersonInfo)
    insurer: InsuranceInfo = Field(default_factory=InsuranceInfo)
    policy_reference: IdentifierField = _nf(IdentifierField)
    membership_reference: IdentifierField = _nf(IdentifierField)
    provider: HealthcareProviderInfo = Field(default_factory=HealthcareProviderInfo)
    treatment_dates: list[DateField] = Field(default_factory=list, max_length=50)
    reason_for_claim: NarrativeField = _nf(NarrativeField)
    requested_reimbursement: MoneyField = _nf(MoneyField)
    currency: CurrencyField = _nf(CurrencyField)
    supporting_document_references: list[IdentifierField] = Field(default_factory=list, max_length=50)
    declaration_present: BoolFlagField = _nf(BoolFlagField)
    declaration_text: NarrativeField = _nf(NarrativeField)
    declaration_authenticated: Literal[False] = False
    submission_date: DateField = _nf(DateField)


# --- Category 3: Discharge Summary (Task 8) ---


class DischargeSummaryExtraction(StrictClaimModel):
    category: Literal["discharge_summary"] = "discharge_summary"
    provider: HealthcareProviderInfo = Field(default_factory=HealthcareProviderInfo)
    patient: PersonInfo = Field(default_factory=PersonInfo)
    admission_date: DateField = _nf(DateField)
    discharge_date: DateField = _nf(DateField)
    admission_reason: NarrativeField = _nf(NarrativeField)
    diagnoses: list[ClinicalStatement] = Field(default_factory=list, max_length=100)
    diagnosis_codes: list[IdentifierField] = Field(default_factory=list, max_length=100)
    procedures: list[ClinicalStatement] = Field(default_factory=list, max_length=100)
    hospital_course: NarrativeField = _nf(NarrativeField)
    discharge_condition: TextField = _nf(TextField)
    discharge_medications: list[TextField] = Field(default_factory=list, max_length=100)
    discharge_instructions: NarrativeField = _nf(NarrativeField)
    follow_up_details: NarrativeField = _nf(NarrativeField)


# --- Category 4: Prescription (Task 9) ---


class PrescribedMedicationItem(StrictClaimModel):
    item_index: Annotated[int, Field(gt=0, le=200)]
    medication_name_as_written: TextField
    strength: TextField = _nf(TextField)
    dosage: TextField = _nf(TextField)
    dosage_unit: TextField = _nf(TextField)
    route: TextField = _nf(TextField)
    frequency: TextField = _nf(TextField)
    duration: TextField = _nf(TextField)
    quantity: QuantityField = _nf(QuantityField)
    administration_instructions: NarrativeField = _nf(NarrativeField)
    refills: TextField = _nf(TextField)
    ambiguous_instruction: bool = False


class PrescriptionExtraction(StrictClaimModel):
    category: Literal["prescription"] = "prescription"
    prescription_reference: IdentifierField = _nf(IdentifierField)
    prescription_date: DateField = _nf(DateField)
    prescriber: HealthcareProviderInfo = Field(default_factory=HealthcareProviderInfo)
    patient: PersonInfo = Field(default_factory=PersonInfo)
    valid_from_date: DateField = _nf(DateField)
    valid_until_date: DateField = _nf(DateField)
    medications: list[PrescribedMedicationItem] = Field(default_factory=list, max_length=200)


# --- Category 5: Laboratory Report (Task 10) ---


class LabTestResultItem(StrictClaimModel):
    item_index: Annotated[int, Field(gt=0, le=500)]
    test_name: TextField
    result_value: MeasurementField = _nf(MeasurementField)
    result_type: LabResultType = "non_numeric"
    unit: TextField = _nf(TextField)
    reference_interval: TextField = _nf(TextField)
    abnormal_flag: TextField = _nf(TextField)
    methodology: TextField = _nf(TextField)
    remarks: NarrativeField = _nf(NarrativeField)


class LaboratoryReportExtraction(StrictClaimModel):
    category: Literal["laboratory_report"] = "laboratory_report"
    laboratory_reference: IdentifierField = _nf(IdentifierField)
    laboratory_provider: HealthcareProviderInfo = Field(default_factory=HealthcareProviderInfo)
    patient: PersonInfo = Field(default_factory=PersonInfo)
    specimen_type: TextField = _nf(TextField)
    collection_datetime: DateField = _nf(DateField)
    report_datetime: DateField = _nf(DateField)
    results: list[LabTestResultItem] = Field(default_factory=list, max_length=500)
    remarks: NarrativeField = _nf(NarrativeField)


# --- Category 6: Diagnostic Report (Task 11) ---


class DiagnosticReportExtraction(StrictClaimModel):
    category: Literal["diagnostic_report"] = "diagnostic_report"
    report_reference: IdentifierField = _nf(IdentifierField)
    provider: HealthcareProviderInfo = Field(default_factory=HealthcareProviderInfo)
    patient: PersonInfo = Field(default_factory=PersonInfo)
    examination_date: DateField = _nf(DateField)
    reporting_date: DateField = _nf(DateField)
    examination_type: TextField = _nf(TextField)
    modality: TextField = _nf(TextField)
    anatomical_region: TextField = _nf(TextField)
    clinical_indication: NarrativeField = _nf(NarrativeField)
    technique: NarrativeField = _nf(NarrativeField)
    comparison: NarrativeField = _nf(NarrativeField)
    findings: NarrativeField = _nf(NarrativeField)
    impression: NarrativeField = _nf(NarrativeField)
    recommendations: NarrativeField = _nf(NarrativeField)
    reporting_clinician: TextField = _nf(TextField)


# --- Category 7: Consultation Report (Task 12) ---


class VitalSignItem(StrictClaimModel):
    name: TextField
    measurement: MeasurementField


class ConsultationReportExtraction(StrictClaimModel):
    category: Literal["consultation_report"] = "consultation_report"
    consultation_date: DateField = _nf(DateField)
    provider: HealthcareProviderInfo = Field(default_factory=HealthcareProviderInfo)
    clinician: TextField = _nf(TextField)
    patient: PersonInfo = Field(default_factory=PersonInfo)
    presenting_complaint: NarrativeField = _nf(NarrativeField)
    clinical_history: NarrativeField = _nf(NarrativeField)
    examination_findings: NarrativeField = _nf(NarrativeField)
    vital_signs: list[VitalSignItem] = Field(default_factory=list, max_length=50)
    assessment: NarrativeField = _nf(NarrativeField)
    diagnoses: list[ClinicalStatement] = Field(default_factory=list, max_length=100)
    management_plan: NarrativeField = _nf(NarrativeField)
    investigations: list[TextField] = Field(default_factory=list, max_length=100)
    follow_up_instructions: NarrativeField = _nf(NarrativeField)


# --- Category 8: Insurance Authorization (Task 13) ---


class InsuranceAuthorizationExtraction(StrictClaimModel):
    category: Literal["insurance_authorization"] = "insurance_authorization"
    authorization_reference: IdentifierField = _nf(IdentifierField)
    insurer: InsuranceInfo = Field(default_factory=InsuranceInfo)
    policy_reference: IdentifierField = _nf(IdentifierField)
    membership_reference: IdentifierField = _nf(IdentifierField)
    provider: HealthcareProviderInfo = Field(default_factory=HealthcareProviderInfo)
    patient: PersonInfo = Field(default_factory=PersonInfo)
    requested_services: list[TextField] = Field(default_factory=list, max_length=100)
    authorized_services: list[TextField] = Field(default_factory=list, max_length=100)
    excluded_or_denied_services: list[TextField] = Field(default_factory=list, max_length=100)
    authorization_status: TextField = _nf(TextField)
    authorization_conditions: NarrativeField = _nf(NarrativeField)
    effective_date: DateField = _nf(DateField)
    expiry_date: DateField = _nf(DateField)
    authorization_limit: MoneyField = _nf(MoneyField)
    currency: CurrencyField = _nf(CurrencyField)
    # Authorization never implies treatment performed, claim approved, or payment made.
    implies_treatment_or_payment: Literal[False] = False


# --- Category 9: Explanation of Benefits (Task 14) ---


class EobLineItem(StrictClaimModel):
    line_index: Annotated[int, Field(gt=0, le=500)]
    description: TextField
    service_date: DateField = _nf(DateField)
    billed_amount: MoneyField = _nf(MoneyField)
    allowed_amount: MoneyField = _nf(MoneyField)
    covered_amount: MoneyField = _nf(MoneyField)
    insurer_contribution: MoneyField = _nf(MoneyField)
    deductible: MoneyField = _nf(MoneyField)
    copayment: MoneyField = _nf(MoneyField)
    coinsurance: MoneyField = _nf(MoneyField)
    patient_responsibility: MoneyField = _nf(MoneyField)
    adjustments: list[SignedMoneyField] = Field(default_factory=list, max_length=20)
    reason_codes: list[IdentifierField] = Field(default_factory=list, max_length=20)


class ExplanationOfBenefitsExtraction(StrictClaimModel):
    category: Literal["explanation_of_benefits"] = "explanation_of_benefits"
    eob_reference: IdentifierField = _nf(IdentifierField)
    claim_reference: IdentifierField = _nf(IdentifierField)
    insurer: InsuranceInfo = Field(default_factory=InsuranceInfo)
    provider: HealthcareProviderInfo = Field(default_factory=HealthcareProviderInfo)
    patient: PersonInfo = Field(default_factory=PersonInfo)
    service_dates: list[DateField] = Field(default_factory=list, max_length=50)
    line_items: list[EobLineItem] = Field(default_factory=list, max_length=500)
    billed_amount: MoneyField = _nf(MoneyField)
    allowed_amount: MoneyField = _nf(MoneyField)
    covered_amount: MoneyField = _nf(MoneyField)
    insurer_contribution: MoneyField = _nf(MoneyField)
    deductible: MoneyField = _nf(MoneyField)
    copayment: MoneyField = _nf(MoneyField)
    coinsurance: MoneyField = _nf(MoneyField)
    patient_responsibility: MoneyField = _nf(MoneyField)
    adjustments: list[SignedMoneyField] = Field(default_factory=list, max_length=50)
    reason_codes: list[IdentifierField] = Field(default_factory=list, max_length=50)
    explanation_text: NarrativeField = _nf(NarrativeField)
    claim_disposition: TextField = _nf(TextField)
    currency: CurrencyField = _nf(CurrencyField)


# --- Category 10: Claim Settlement (Task 15) ---


class ClaimSettlementExtraction(StrictClaimModel):
    category: Literal["claim_settlement"] = "claim_settlement"
    settlement_reference: IdentifierField = _nf(IdentifierField)
    claim_reference: IdentifierField = _nf(IdentifierField)
    insurer: InsuranceInfo = Field(default_factory=InsuranceInfo)
    provider: HealthcareProviderInfo = Field(default_factory=HealthcareProviderInfo)
    requested_claim_amount: MoneyField = _nf(MoneyField)
    approved_amount: MoneyField = _nf(MoneyField)
    rejected_or_disallowed_amount: MoneyField = _nf(MoneyField)
    deductions: list[SignedMoneyField] = Field(default_factory=list, max_length=50)
    settlement_amount: SignedMoneyField = _nf(SignedMoneyField)
    payment_amount: MoneyField = _nf(MoneyField)
    currency: CurrencyField = _nf(CurrencyField)
    payment_reference: IdentifierField = _nf(IdentifierField)
    settlement_date: DateField = _nf(DateField)
    payment_date: DateField = _nf(DateField)
    settlement_status: TextField = _nf(TextField)
    disposition_and_remarks: NarrativeField = _nf(NarrativeField)


StructuredPayload = Annotated[
    Union[
        MedicalInvoiceExtraction,
        ClaimFormExtraction,
        DischargeSummaryExtraction,
        PrescriptionExtraction,
        LaboratoryReportExtraction,
        DiagnosticReportExtraction,
        ConsultationReportExtraction,
        InsuranceAuthorizationExtraction,
        ExplanationOfBenefitsExtraction,
        ClaimSettlementExtraction,
    ],
    Field(discriminator="category"),
]


class ModelExecutionMetadata(StrictClaimModel):
    execution_mode: Literal["unexecuted_contract", "fixture_supplied", "base_llm", "fine_tuned_qlora"] = "unexecuted_contract"
    model_id: ShortText | None = None
    model_revision: ShortText | None = None
    prompt_version: ShortText | None = None
    decoding_config: dict[ShortText, ShortText | int | float | bool] | None = None

    @model_validator(mode="after")
    def verify_no_fabricated_model(self):
        if self.execution_mode in ("unexecuted_contract", "fixture_supplied"):
            if any(v is not None for v in (self.model_id, self.model_revision, self.prompt_version, self.decoding_config)):
                raise ValueError("Do not invent LLM execution metadata when no model has executed.")
        return self


class SchemaRouteDecision(StrictClaimModel):
    document_id: UUID
    source_sha256: Digest
    logical_group_index: Annotated[int, Field(gt=0)]
    page_range: tuple[Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]]
    category: str
    eligible: bool
    schema_name: ShortText | None = None
    schema_version: ShortText | None = None
    withheld_reason: ShortText | None = None
    extraction_compatibility_key: Digest
    classification_compatibility_key: Digest

    @model_validator(mode="after")
    def verify_route_bounds(self):
        if self.page_range[1] < self.page_range[0]:
            raise ValueError("Invalid page_range ordering.")
        if self.eligible and (self.schema_name is None or self.schema_version is None):
            raise ValueError("Eligible route requires schema_name and schema_version.")
        if not self.eligible and self.schema_name is not None:
            raise ValueError("Ineligible route must not select a category schema.")
        return self


class StructuredExtractionEnvelope(StrictClaimModel):
    document_id: UUID
    source_sha256: Digest
    logical_group_index: Annotated[int, Field(gt=0)]
    page_range: tuple[Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]]
    category: KnownDocumentCategory
    schema_version: Literal["claims-structured-v1.0.0"] = STRUCTURED_EXTRACTION_SCHEMA_VERSION
    extraction_compatibility_key: Digest
    classification_compatibility_key: Digest
    structured_compatibility_key: Digest
    model_metadata: ModelExecutionMetadata = Field(default_factory=ModelExecutionMetadata)
    payload: StructuredPayload

    @model_validator(mode="after")
    def verify_envelope_binding(self):
        if self.page_range[1] < self.page_range[0]:
            raise ValueError("Invalid page_range ordering.")
        if self.payload.category != self.category:
            raise ValueError("Envelope category must match payload category.")
        return self


class ValidationIssue(StrictClaimModel):
    rule_id: ShortText
    layer: ValidationLayer
    severity: ValidationSeverity
    outcome: ValidationOutcome
    field_path: ShortText
    message: ShortText
    reported_value: ShortText | None = None
    calculated_value: ShortText | None = None
    review_origin: ReviewDecisionOrigin | None = None


class FinancialCheckResult(StrictClaimModel):
    check_id: ShortText
    outcome: ValidationOutcome
    currency: CurrencyCode | None = None
    reported_amount: CanonicalDecimal | None = None
    calculated_amount: CanonicalDecimal | None = None
    difference: CanonicalDecimal | None = None
    tolerance: CanonicalDecimal
    operands_present: list[ShortText] = Field(default_factory=list)
    operands_missing: list[ShortText] = Field(default_factory=list)


class StructuredValidationResult(StrictClaimModel):
    document_id: UUID
    source_sha256: Digest
    logical_group_index: Annotated[int, Field(gt=0)]
    page_range: tuple[Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]]
    category: str
    schema_version: ShortText
    validation_config_version: ShortText = VALIDATION_CONFIG_VERSION
    structured_compatibility_key: Digest
    review_status: ReviewStatus
    valid: bool
    layers_checked: list[ValidationLayer]
    issues: list[ValidationIssue] = Field(default_factory=list)
    financial_checks: list[FinancialCheckResult] = Field(default_factory=list)
    evidence_checked: Annotated[int, Field(ge=0)] = 0
    evidence_verified: Annotated[int, Field(ge=0)] = 0
    evidence_failed: Annotated[int, Field(ge=0)] = 0
    milliseconds: Nonnegative = 0
