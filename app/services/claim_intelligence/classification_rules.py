"""Versioned deterministic English medical document classification rules."""
from dataclasses import dataclass
import re

from app.schemas.document_classification import EvidenceSignalType, KNOWN_DOCUMENT_CATEGORIES, RULE_CONFIG_VERSION


@dataclass(frozen=True)
class PatternRule:
    rule_id: str
    signal_type: EvidenceSignalType
    pattern: re.Pattern[str]
    weight: float
    top_position_boost: float = 0.0
    strong_heading: bool = False
    is_exclusion: bool = False


@dataclass(frozen=True)
class ComboRule:
    rule_id: str
    signal_type: EvidenceSignalType
    required_groups: tuple[tuple[re.Pattern[str], ...], ...]
    weight: float
    is_exclusion: bool = False


@dataclass(frozen=True)
class CategoryRuleSet:
    category: str
    patterns: tuple[PatternRule, ...]
    combos: tuple[ComboRule, ...] = ()


@dataclass(frozen=True)
class ClassificationConfig:
    rule_config_version: str = RULE_CONFIG_VERSION
    min_page_score: float = 4.0
    min_document_score: float = 4.5
    min_distinct_signals: int = 2
    min_category_margin: float = 1.5
    min_relative_margin: float = 0.20
    max_pages: int = 50
    max_chars_per_page: int = 100_000
    max_evidence_per_page: int = 60
    max_evidence_per_document: int = 120
    # Diminishing multiplier for repeated identical rules across multiple pages.
    cross_page_repeat_decay: float = 0.25
    max_cross_page_rule_weight_factor: float = 1.5
    # Minimum alphanumeric characters before treating page as sparse.
    min_non_sparse_chars: int = 25
    # Non-Latin alphabetic ratio threshold for rejecting non-English/mixed documents.
    max_non_latin_alpha_fraction: float = 0.15
    max_non_latin_alpha_count: int = 10

    def __post_init__(self):
        if not (
            0.5 <= self.min_page_score <= 20.0
            and 0.5 <= self.min_document_score <= 20.0
            and 1 <= self.min_distinct_signals <= 5
            and 0.1 <= self.min_category_margin <= 10.0
            and 0.0 <= self.min_relative_margin <= 0.9
            and 1 <= self.max_pages <= 50
            and 1_000 <= self.max_chars_per_page <= 250_000
        ):
            raise ValueError("Invalid classification configuration thresholds.")


def _rx(expr: str) -> re.Pattern[str]:
    return re.compile(expr, re.IGNORECASE | re.MULTILINE)


# Bounded, non-backtracking patterns for untrusted instruction neutralization.
PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    _rx(r"\b(?:ignore|disregard|override|bypass|forget)\b[^.\n]{0,80}\b(?:rules?|instructions?|policy|classifier|classification|system|prompt)\b"),
    _rx(r"\b(?:classify|mark|label|treat)\s+(?:this|it|the\s+document)\s+as\b[^.\n]{0,60}"),
    _rx(r"\b(?:system\s+prompt|developer\s+override|execute\s+command|run\s+sql)\b[^.\n]{0,80}"),
)

# Structural continuation and boundary patterns.
PAGE_MARKER_PATTERNS: tuple[re.Pattern[str], ...] = (
    _rx(r"\bpage\s+(\d{1,3})\s*(?:of|/)\s*(\d{1,3})\b"),
    _rx(r"\bpg\.?\s+(\d{1,3})\s*(?:of|/)\s*(\d{1,3})\b"),
)

CONTINUATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    _rx(r"\b(?:continued\s+from\s+page|continuation\s+(?:sheet|page|schedule)|continued\s+on\s+next\s+page|cont['’]?d)\b|\(continued\)"),
    _rx(r"\b(?:itemized\s+charges\s+continued|medications\s+continued|results\s+continued|findings\s+continued|schedule\s+continued)\b"),
)

# Document-specific reference extractors for logical grouping (typed prefix + ID).
DOCUMENT_REFERENCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("invoice", _rx(r"\b(?:invoice|inv|bill|receipt)\s*(?:no\.?|number|ref(?:erence)?|#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,28})\b")),
    ("claim", _rx(r"\b(?:claim|submission)\s*(?:no\.?|number|ref(?:erence)?|id|#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,28})\b")),
    ("authorization", _rx(r"\b(?:pre-?auth(?:orization)?|auth(?:orization)?|approval)\s*(?:no\.?|number|ref(?:erence)?|id|#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,28})\b")),
    ("settlement", _rx(r"\b(?:settlement|remittance|voucher|eft)\s*(?:no\.?|number|ref(?:erence)?|id|#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,28})\b")),
    ("eob", _rx(r"\b(?:eob|statement|adjudication)\s*(?:no\.?|number|ref(?:erence)?|id|#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,28})\b")),
    ("prescription", _rx(r"\b(?:prescription|rx)\s*(?:no\.?|number|ref(?:erence)?|id|#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,28})\b")),
    ("accession", _rx(r"\b(?:accession|specimen|sample|lab|study|report)\s*(?:no\.?|number|ref(?:erence)?|id|#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,28})\b")),
    ("encounter", _rx(r"\b(?:encounter|admission|visit|episode|document)\s*(?:no\.?|number|ref(?:erence)?|id|#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,28})\b")),
)


DEFAULT_RULE_SETS: tuple[CategoryRuleSet, ...] = (
    # 1. Medical Invoice
    CategoryRuleSet(
        category="medical_invoice",
        patterns=(
            PatternRule("inv_heading", "heading", _rx(r"\b(?:synthetic\s+)?(?:medical|hospital|clinic|healthcare|pharmacy|tax|billing|patient)\s+(?:invoice|bill)\b|\bitemized\s+(?:bill|invoice|statement\s+of\s+charges)\b|\bstatement\s+of\s+charges\b"), 3.4, top_position_boost=0.6, strong_heading=True),
            PatternRule("inv_heading_plain", "heading", _rx(r"^\s*(?:invoice|tax\s+invoice|hospital\s+bill)\s*$"), 3.0, top_position_boost=0.6, strong_heading=True),
            PatternRule("inv_number", "identifier", _rx(r"\b(?:invoice|bill)\s*(?:no\.?|number|ref(?:erence)?|#)\s*[:#]?\s*[A-Z0-9-]{3,}|\bdocument\s+reference\s*:\s*[A-Z0-9-]*INV[A-Z0-9-]*\b"), 2.2),
            PatternRule("inv_trn", "identifier", _rx(r"\b(?:tax\s+registration|trn|vat\s+reg(?:istration)?)\s*(?:no\.?|number|#)?\b"), 1.2),
            PatternRule("inv_itemized", "section_heading", _rx(r"\b(?:itemized\s+charges|billing\s+summary|charge\s+details|service\s+charges|summary\s+of\s+charges)\b"), 2.0),
            PatternRule("inv_unit_price", "table_header", _rx(r"\b(?:unit\s+price|unit\s+rate|rate\s+per\s+unit)\b"), 2.2),
            PatternRule("inv_qty_col", "table_header", _rx(r"\b(?:qty|quantity)\b[^.\n]{0,40}\b(?:unit\s+price|rate|amount|total|extended)\b"), 2.2),
            PatternRule("inv_subtotal_tax", "phrase", _rx(r"\b(?:subtotal|sub-total)\b"), 1.5),
            PatternRule("inv_tax_discount", "phrase", _rx(r"\bvat\s*(?:\(\d+%\)|\d+%|\bamount\b)|\b(?:tax\s+amount|discount(?:\s+(?:applied|amount))?)\b"), 1.4),
            PatternRule("inv_total_due", "phrase", _rx(r"\b(?:total\s+invoice\s+amount|invoice\s+total|total\s+charges|total\s+amount\s+due|amount\s+due|balance\s+due|net\s+payable)\b"), 1.8),
            PatternRule("inv_charge_lines", "keyword", _rx(r"\b(?:consultation|laboratory|medication|diagnostic|pharmacy|room|procedure)\s+charges?\b"), 1.6),
            PatternRule("inv_date", "field_combo", _rx(r"\binvoice\s+date\b"), 1.4),
            PatternRule("inv_excl_eob", "exclusion", _rx(r"\b(?:explanation\s+of\s+benefits|this\s+is\s+not\s+a\s+bill|benefit\s+adjudication)\b"), -3.6, is_exclusion=True),
            PatternRule("inv_excl_settlement", "exclusion", _rx(r"\b(?:claim\s+settlement\s+statement|remittance\s+advice|net\s+settlement\s+amount|settlement\s+reference)\b"), -3.4, is_exclusion=True),
            PatternRule("inv_excl_rx", "exclusion", _rx(r"^\s*(?:sig|refills?)\s*:|\b(?:take\s+\d+\s+(?:tablet|capsule|drop)|dispense\s+as\s+written)\b"), -3.0, is_exclusion=True),
        ),
        combos=(
            ComboRule("inv_combo_pricing", "supporting_combo", ((_rx(r"\b(?:subtotal|total\s+invoice|amount\s+due|balance\s+due|net\s+payable|invoice\s+total)\b"),), (_rx(r"\b(?:unit\s+price|qty|quantity|itemized|discount|vat|charges?)\b"),)), 1.8),
            ComboRule("inv_excl_eob_triad", "exclusion", ((_rx(r"\ballowed\s+amount\b"),), (_rx(r"\b(?:patient\s+responsibility|member\s+responsibility|insurer\s+paid|plan\s+paid|insurer\s+contribution)\b"),)), -3.2, is_exclusion=True),
        ),
    ),

    # 2. Claim Form
    CategoryRuleSet(
        category="claim_form",
        patterns=(
            PatternRule("cf_heading", "heading", _rx(r"\b(?:medical|health|insurance|reimbursement|outpatient|inpatient)?\s*claim\s+(?:submission\s+)?form\b|\breimbursement\s+request\s+form\b"), 3.6, top_position_boost=0.6, strong_heading=True),
            PatternRule("cf_declaration", "section_heading", _rx(r"\b(?:claimant\s+declaration|insured\s+declaration|member\s+declaration|declaration\s+by\s+(?:claimant|insured|patient)|i\s+hereby\s+declare)\b"), 2.8),
            PatternRule("cf_submission_sec", "section_heading", _rx(r"\b(?:claim\s+submission|reimbursement\s+details|claimant\s+details|policyholder\s+information|member\s+details|bank\s+details\s+for\s+reimbursement|attachments\s+checklist)\b"), 2.2),
            PatternRule("cf_ref", "identifier", _rx(r"\b(?:claim\s+(?:form\s+)?(?:ref(?:erence)?|no\.?|number)|submission\s+(?:ref(?:erence)?|id))\s*[:#]?\s*[A-Z0-9-]{3,}\b"), 1.8),
            PatternRule("cf_policy", "identifier", _rx(r"\b(?:policy\s*(?:no\.?|number)|membership\s*(?:no\.?|number|id)|member\s+id|card\s+number)\b"), 1.6),
            PatternRule("cf_reimburse", "phrase", _rx(r"\b(?:reimbursement\s+request|request\s+for\s+reimbursement|total\s+claimed\s+amount|claimed\s+amount|amount\s+claimed)\b"), 2.2),
            PatternRule("cf_signature", "field_combo", _rx(r"\b(?:claimant\s+signature|signature\s+of\s+(?:insured|claimant|member)|physician\s+stamp\s+and\s+signature)\b"), 1.6),
            PatternRule("cf_excl_auth", "exclusion", _rx(r"\b(?:prior\s+authorization|pre-?authorization\s+(?:letter|approval|decision)|authorized\s+services|guarantee\s+of\s+payment|approval\s+validity)\b"), -3.2, is_exclusion=True),
            PatternRule("cf_excl_eob", "exclusion", _rx(r"\b(?:explanation\s+of\s+benefits|allowed\s+amount|this\s+is\s+not\s+a\s+bill)\b"), -3.2, is_exclusion=True),
            PatternRule("cf_excl_settlement", "exclusion", _rx(r"\b(?:claim\s+settlement\s+statement|remittance\s+advice|net\s+settlement)\b"), -3.2, is_exclusion=True),
            PatternRule("cf_excl_discharge", "exclusion", _rx(r"\b(?:discharge\s+summary|hospital\s+course|condition\s+at\s+discharge)\b"), -3.2, is_exclusion=True),
        ),
        combos=(
            ComboRule("cf_combo_submission", "supporting_combo", ((_rx(r"\b(?:policy|membership|member\s+id)\b"),), (_rx(r"\b(?:claimant\s+declaration|reimbursement|claim\s+submission|claimed\s+amount|claimant\s+signature)\b"),)), 2.2),
        ),
    ),

    # 3. Discharge Summary
    CategoryRuleSet(
        category="discharge_summary",
        patterns=(
            PatternRule("ds_heading", "heading", _rx(r"\b(?:inpatient\s+|hospital\s+)?discharge\s+(?:summary|report)\b"), 3.8, top_position_boost=0.6, strong_heading=True),
            PatternRule("ds_hospital_course", "section_heading", _rx(r"\b(?:hospital\s+course|inpatient\s+course|course\s+in\s+hospital|clinical\s+course\s+during\s+admission)\b"), 2.8),
            PatternRule("ds_final_dx", "section_heading", _rx(r"\b(?:final\s+diagnosis|discharge\s+diagnosis|principal\s+discharge\s+diagnosis)\b"), 2.2),
            PatternRule("ds_instructions", "section_heading", _rx(r"\b(?:discharge\s+instructions|discharge\s+advice|condition\s+(?:at|on)\s+discharge|discharge\s+disposition)\b"), 2.4),
            PatternRule("ds_meds", "section_heading", _rx(r"\b(?:discharge\s+medications|medications\s+at\s+discharge)\b"), 1.8),
            PatternRule("ds_followup", "phrase", _rx(r"\b(?:follow-?up\s+(?:plan|instructions|appointment|care)|return\s+to\s+(?:clinic|emergency))\b"), 1.4),
            PatternRule("ds_adm_date", "field_combo", _rx(r"\b(?:admission\s+date|date\s+of\s+admission|admitted\s+on)\b"), 1.6),
            PatternRule("ds_dis_date", "field_combo", _rx(r"\b(?:discharge\s+date|date\s+of\s+discharge|discharged\s+on|length\s+of\s+stay)\b"), 1.8),
            PatternRule("ds_excl_consult", "exclusion", _rx(r"\b(?:outpatient\s+consultation|consultation\s+report|clinic\s+visit\s+note|specialist\s+consultation)\b"), -3.0, is_exclusion=True),
            PatternRule("ds_excl_claim", "exclusion", _rx(r"\b(?:claimant\s+declaration|reimbursement\s+request|tax\s+invoice|unit\s+price)\b"), -3.0, is_exclusion=True),
        ),
        combos=(
            ComboRule("ds_combo_dates", "field_combo", ((_rx(r"\b(?:admission\s+date|date\s+of\s+admission|admitted\s+on)\b"),), (_rx(r"\b(?:discharge\s+date|date\s+of\s+discharge|discharged\s+on)\b"),)), 2.4),
            ComboRule("ds_combo_core", "supporting_combo", ((_rx(r"\b(?:hospital\s+course|discharge\s+instructions|condition\s+(?:at|on)\s+discharge)\b"),), (_rx(r"\b(?:final\s+diagnosis|discharge\s+diagnosis|follow-?up|admission\s+date|discharge\s+date)\b"),)), 2.2),
        ),
    ),

    # 4. Prescription
    CategoryRuleSet(
        category="prescription",
        patterns=(
            PatternRule("rx_heading", "heading", _rx(r"\b(?:medical\s+|outpatient\s+|electronic\s+)?prescription\b|\bmedication\s+order\b|\brx\s+order\b"), 3.5, top_position_boost=0.6, strong_heading=True),
            PatternRule("rx_id", "identifier", _rx(r"\b(?:rx\s*(?:no\.?|number|#)|prescription\s*(?:no\.?|number|id|#))\s*[:#]?\s*[A-Z0-9-]{2,}\b|\brx\s*:"), 2.4),
            PatternRule("rx_sig", "section_heading", _rx(r"^\s*sig\s*:|\b(?:medication\s+instructions|dosage\s+instructions|dispensing\s+instructions|prescribed\s+medications)\b"), 2.4),
            PatternRule("rx_dosage", "field_combo", _rx(r"\b(?:dosage|dose)\s*[:\-]|\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml|iu)\b[^.\n]{0,30}\b(?:tablet|capsule|syrup|inhaler|cream|drops|injection|oral)\b"), 2.0),
            PatternRule("rx_frequency", "phrase", _rx(r"\b(?:frequency\s*[:\-]|once\s+daily|twice\s+daily|three\s+times\s+daily|every\s+\d+\s+hours|at\s+bedtime|as\s+needed|\b(?:od|bd|bid|tid|qid|q\d+h|prn)\b)"), 2.0),
            PatternRule("rx_duration", "field_combo", _rx(r"\bduration\s*[:\-]|\b(?:for\s+\d+\s+(?:days?|weeks?|months?)|\d+[\s-]day\s+supply)\b"), 1.8),
            PatternRule("rx_route", "field_combo", _rx(r"\broute(?:\s+of\s+administration)?\s*[:\-]|\b(?:by\s+mouth|route\s*:\s*(?:oral|po|topical|iv|im|sc)|(?:oral|topical|subcutaneous|intramuscular)\s+route)\b"), 2.0),
            PatternRule("rx_refills", "keyword", _rx(r"\b(?:refills?\s*[:\-]\s*\d+|prescriber\s*(?:license|id|signature|name)|dispense\s+quantity|generic\s+substitution)\b"), 1.6),
            PatternRule("rx_excl_invoice", "exclusion", _rx(r"\b(?:tax\s+invoice|medical\s+invoice|pharmacy\s+invoice|invoice\s+(?:no\.?|number|date)|unit\s+price|subtotal|amount\s+due|total\s+invoice|medication\s+charges)\b"), -3.6, is_exclusion=True),
            PatternRule("rx_excl_discharge", "exclusion", _rx(r"\b(?:discharge\s+summary|hospital\s+course|date\s+of\s+admission)\b"), -3.4, is_exclusion=True),
            PatternRule("rx_excl_consult", "exclusion", _rx(r"\b(?:consultation\s+report|chief\s+complaint|physical\s+examination)\b"), -2.6, is_exclusion=True),
        ),
        combos=(
            ComboRule("rx_combo_regimen", "supporting_combo", ((_rx(r"\b(?:dosage|dose|\d+\s*(?:mg|mcg|ml))\b"),), (_rx(r"^\s*sig\s*:|\b(?:frequency|once\s+daily|twice\s+daily|three\s+times\s+daily|every\s+\d+\s+hours|bid|tid|qid)\b"),), (_rx(r"\b(?:duration|route|for\s+\d+\s+days?|oral|by\s+mouth|refills?|dispense)\b"),)), 2.8),
        ),
    ),

    # 5. Laboratory Report
    CategoryRuleSet(
        category="laboratory_report",
        patterns=(
            PatternRule("lab_heading", "heading", _rx(r"\b(?:clinical\s+|medical\s+|diagnostic\s+)?(?:laboratory|pathology|hematology|biochemistry|microbiology|chemistry)\s+(?:test\s+)?report\b|\blab(?:oratory)?\s+results?\s+report\b"), 3.6, top_position_boost=0.6, strong_heading=True),
            PatternRule("lab_table_cols", "table_header", _rx(r"\b(?:test(?:\s+name)?|analyte|parameter|investigation)\b[^.\n]{0,45}\b(?:result|value|observed)\b[^.\n]{0,45}\b(?:unit|units|reference|range|interval)\b"), 3.0),
            PatternRule("lab_ref_range", "section_heading", _rx(r"\b(?:reference\s+range|reference\s+interval|normal\s+range|biological\s+reference)\b"), 2.6),
            PatternRule("lab_specimen", "field_combo", _rx(r"\b(?:specimen(?:\s+type|\s+id|\s+source)?|sample\s+(?:type|id|collected)|collection\s+date|venous\s+blood|serum\s+sample|urine\s+specimen)\b"), 2.2),
            PatternRule("lab_units", "phrase", _rx(r"\b\d+(?:\.\d+)?\s*(?:g/dl|mg/dl|mmol/l|u/l|iu/l|ng/ml|pg/ml|meq/l|10\^9/l|k/ul|fl|pg)\b"), 2.0),
            PatternRule("lab_accession", "identifier", _rx(r"\b(?:lab(?:oratory)?\s+(?:ref(?:erence)?|no\.?|id)|accession\s+(?:no\.?|number)|pathologist|laboratory\s+director)\b"), 1.4),
            PatternRule("lab_flags", "keyword", _rx(r"\b(?:flag\s*[:\-]?\s*(?:high|low|normal|abnormal)|assay\s+method)\b|^\s*methodology\s*:"), 1.4),
            PatternRule("lab_excl_imaging", "exclusion", _rx(r"\b(?:radiology\s+report|imaging\s+report|mri\s+report|ct\s+report|ultrasound\s+report|reporting\s+radiologist)\b|^\s*(?:impression|clinical\s+indication)\s*:"), -3.4, is_exclusion=True),
            PatternRule("lab_excl_invoice", "exclusion", _rx(r"\b(?:tax\s+invoice|invoice\s+(?:no\.?|number)|unit\s+price|subtotal|amount\s+due|laboratory\s+charges)\b"), -3.4, is_exclusion=True),
        ),
        combos=(
            ComboRule("lab_combo_core", "supporting_combo", ((_rx(r"\b(?:reference\s+range|reference\s+interval|normal\s+range)\b"),), (_rx(r"\b(?:specimen|sample|unit|units|g/dl|mg/dl|mmol/l|u/l|result|analyte)\b"),)), 2.4),
        ),
    ),

    # 6. Diagnostic Report (imaging and non-lab diagnostic studies)
    CategoryRuleSet(
        category="diagnostic_report",
        patterns=(
            PatternRule("diag_heading", "heading", _rx(r"\b(?:diagnostic\s+imaging|radiology|imaging|mri|ct(?:\s+scan)?|ultrasound|ultrasonography|x-?ray|echocardiogra(?:phy|m)|ecg|ekg|endoscopy|diagnostic\s+study)\s+report\b|\bdiagnostic\s+report\b"), 3.6, top_position_boost=0.6, strong_heading=True),
            PatternRule("diag_modality", "field_combo", _rx(r"\b(?:modality|imaging\s+modality|examination|study\s+type|procedure\s+performed)\s*[:\-]\s*(?:mri|ct|ultrasound|x-?ray|radiograph|doppler|echocardiogram|ecg|endoscopy|mammography|chest|brain|knee|abdomen|spine)\b"), 2.4),
            PatternRule("diag_indication", "section_heading", _rx(r"\b(?:clinical\s+indication|reason\s+for\s+exam(?:ination)?)\b|^\s*indication\s*:"), 2.0),
            PatternRule("diag_findings", "section_heading", _rx(r"^\s*findings\s*:|\b(?:imaging|radiological|study)\s+findings\b"), 2.2),
            PatternRule("diag_impression", "section_heading", _rx(r"^\s*(?:impression|conclusion)\s*:|\b(?:radiological|diagnostic)\s+impression\b"), 2.4),
            PatternRule("diag_technique", "section_heading", _rx(r"^\s*(?:technique|comparison)\s*:|\b(?:imaging\s+protocol|exam(?:ination)?\s+date|study\s+date)\b"), 1.8),
            PatternRule("diag_radiologist", "keyword", _rx(r"\b(?:radiologist|interpreting\s+physician|cardiologist\s+interpretation|dicom|contrast\s+(?:administered|enhanced)|without\s+contrast)\b"), 1.6),
            PatternRule("diag_excl_lab", "exclusion", _rx(r"\b(?:laboratory\s+report|pathology\s+report|reference\s+range|reference\s+interval|specimen\s+type|analyte)\b"), -3.4, is_exclusion=True),
            PatternRule("diag_excl_invoice", "exclusion", _rx(r"\b(?:tax\s+invoice|invoice\s+(?:no\.?|number)|unit\s+price|subtotal|amount\s+due|diagnostic\s+charges)\b"), -3.4, is_exclusion=True),
            PatternRule("diag_excl_discharge", "exclusion", _rx(r"\b(?:discharge\s+summary|hospital\s+course|discharge\s+instructions)\b"), -3.0, is_exclusion=True),
            PatternRule("diag_excl_consult", "exclusion", _rx(r"\b(?:consultation\s+report|outpatient\s+consultation|presenting\s+complaint|chief\s+complaint|management\s+plan)\b"), -3.0, is_exclusion=True),
        ),
        combos=(
            ComboRule("diag_combo_study", "supporting_combo", ((_rx(r"^\s*findings\s*:|\b(?:imaging|radiological|study)\s+findings\b"),), (_rx(r"^\s*(?:impression|conclusion)\s*:|\b(?:radiological|diagnostic)\s+impression\b"),), (_rx(r"\b(?:indication|modality|technique|examination|mri|ct|ultrasound|x-?ray|echocardiogram|ecg|radiologist)\b"),)), 2.8),
        ),
    ),

    # 7. Consultation Report
    CategoryRuleSet(
        category="consultation_report",
        patterns=(
            PatternRule("cons_heading", "heading", _rx(r"\b(?:medical\s+|clinical\s+|specialist\s+|outpatient\s+)?consultation\s+(?:report|note|summary)\b|\boutpatient\s+(?:visit|clinic)\s+(?:note|report|summary)\b"), 3.6, top_position_boost=0.6, strong_heading=True),
            PatternRule("cons_complaint", "section_heading", _rx(r"\b(?:presenting\s+complaint|chief\s+complaint|reason\s+for\s+consultation)\b"), 2.4),
            PatternRule("cons_history", "section_heading", _rx(r"\b(?:clinical\s+history|history\s+of\s+present\s+illness|past\s+medical\s+history)\b|^\s*hpi\s*:"), 2.0),
            PatternRule("cons_exam", "section_heading", _rx(r"\b(?:physical\s+examination|examination\s+findings|clinical\s+examination|vital\s+signs)\b"), 2.0),
            PatternRule("cons_assessment", "section_heading", _rx(r"\b(?:clinical\s+assessment|assessment\s+and\s+plan)\b|^\s*assessment\s*:"), 2.2),
            PatternRule("cons_plan", "section_heading", _rx(r"\b(?:management\s+plan|treatment\s+plan|clinical\s+plan)\b|^\s*plan\s*:"), 2.2),
            PatternRule("cons_clinician", "field_combo", _rx(r"\b(?:consulting\s+physician|consultation\s+date|clinic\s+department|encounter\s+date)\b"), 1.4),
            PatternRule("cons_excl_discharge", "exclusion", _rx(r"\b(?:discharge\s+summary|inpatient\s+discharge|hospital\s+course|date\s+of\s+admission|discharge\s+date|condition\s+at\s+discharge)\b"), -3.6, is_exclusion=True),
            PatternRule("cons_excl_diag", "exclusion", _rx(r"\b(?:radiology\s+report|imaging\s+report|reporting\s+radiologist)\b|^\s*(?:technique|impression)\s*:"), -3.0, is_exclusion=True),
            PatternRule("cons_excl_invoice", "exclusion", _rx(r"\b(?:tax\s+invoice|invoice\s+(?:no\.?|number)|unit\s+price|subtotal|amount\s+due)\b"), -3.2, is_exclusion=True),
        ),
        combos=(
            ComboRule("cons_combo_soap", "supporting_combo", ((_rx(r"\b(?:presenting\s+complaint|chief\s+complaint|clinical\s+history|history\s+of\s+present\s+illness)\b"),), (_rx(r"\b(?:physical\s+examination|examination\s+findings|clinical\s+assessment)\b|^\s*assessment\s*:"),), (_rx(r"\b(?:management\s+plan|treatment\s+plan)\b|^\s*plan\s*:"),)), 2.8),
        ),
    ),

    # 8. Insurance Authorization
    CategoryRuleSet(
        category="insurance_authorization",
        patterns=(
            PatternRule("auth_heading", "heading", _rx(r"\b(?:insurance\s+|medical\s+|prior\s+|pre-?)authorization(?:\s+(?:letter|notice|approval|determination|certificate))?\b|\bpre-?approval\s+(?:letter|notice|authorization)\b|\bguarantee\s+of\s+payment\b"), 3.8, top_position_boost=0.6, strong_heading=True),
            PatternRule("auth_ref", "identifier", _rx(r"\b(?:pre-?auth(?:orization)?|auth(?:orization)?|approval)\s*(?:no\.?|number|ref(?:erence)?|id|#)\s*[:#]?\s*[A-Z0-9-]{3,}\b"), 2.4),
            PatternRule("auth_services", "section_heading", _rx(r"\b(?:authorized\s+services?|approved\s+services?|requested\s+services?|scope\s+of\s+authorization|approved\s+procedures?)\b"), 2.4),
            PatternRule("auth_conditions", "section_heading", _rx(r"\b(?:approval\s+conditions|conditions\s+of\s+(?:approval|authorization)|authorization\s+terms|subject\s+to\s+policy\s+terms|does\s+not\s+guarantee\s+payment)\b"), 2.2),
            PatternRule("auth_validity", "field_combo", _rx(r"\b(?:authorization\s+validity|validity\s+period|valid\s+from|valid\s+until|valid\s+through|expiration\s+date|expiry\s+date)\b"), 2.2),
            PatternRule("auth_status", "field_combo", _rx(r"\b(?:authorization\s+status|approval\s+status|determination)\s*[:\-]\s*(?:approved|partially\s+approved|conditional|pending|denied)\b"), 2.0),
            PatternRule("auth_excl_claim_form", "exclusion", _rx(r"\b(?:claim\s+form|claimant\s+declaration|reimbursement\s+request|bank\s+details\s+for\s+reimbursement)\b"), -3.2, is_exclusion=True),
            PatternRule("auth_excl_eob", "exclusion", _rx(r"\b(?:explanation\s+of\s+benefits|allowed\s+amount|patient\s+responsibility|this\s+is\s+not\s+a\s+bill)\b"), -3.4, is_exclusion=True),
            PatternRule("auth_excl_settlement", "exclusion", _rx(r"\b(?:claim\s+settlement\s+statement|remittance\s+advice|net\s+settlement|bank\s+transfer\s+reference)\b"), -3.4, is_exclusion=True),
        ),
        combos=(
            ComboRule("auth_combo_core", "supporting_combo", ((_rx(r"\b(?:authorization|pre-?auth|pre-?approval|guarantee\s+of\s+payment)\b"),), (_rx(r"\b(?:authorized\s+services?|approved\s+services?|requested\s+services?)\b"),), (_rx(r"\b(?:valid\s+from|valid\s+until|validity|expiry|approval\s+conditions|conditions\s+of\s+approval|authorization\s+status)\b"),)), 2.6),
        ),
    ),

    # 9. Explanation of Benefits (EOB)
    CategoryRuleSet(
        category="explanation_of_benefits",
        patterns=(
            PatternRule("eob_heading", "heading", _rx(r"\bexplanation\s+of\s+benefits\b|\beob\s+(?:statement|summary|notice)\b|\bbenefit\s+adjudication\s+(?:summary|statement)\b"), 4.0, top_position_boost=0.6, strong_heading=True),
            PatternRule("eob_not_bill", "phrase", _rx(r"\bthis\s+is\s+not\s+a\s+bill\b"), 2.2),
            PatternRule("eob_billed", "field_combo", _rx(r"\b(?:billed\s+amount|amount\s+billed|submitted\s+charges?)\b"), 1.6),
            PatternRule("eob_allowed", "field_combo", _rx(r"\b(?:allowed\s+amount|eligible\s+amount|approved\s+eligible)\b"), 2.4),
            PatternRule("eob_insurer_paid", "field_combo", _rx(r"\b(?:insurer\s+(?:paid|contribution|share|payment)|plan\s+(?:paid|contribution|share)|benefit\s+paid)\b"), 2.2),
            PatternRule("eob_patient_resp", "field_combo", _rx(r"\b(?:patient\s+responsibility|member\s+responsibility|your\s+responsibility|you\s+may\s+owe)\b"), 2.4),
            PatternRule("eob_cost_share", "keyword", _rx(r"\b(?:coinsurance|co-?pay(?:ment)?|deductible\s+applied|non-?covered\s+amount|disallowed\s+amount)\b"), 1.8),
            PatternRule("eob_adj_codes", "section_heading", _rx(r"\b(?:explanation\s+codes?|adjustment\s+(?:codes?|reasons?|details)|remark\s+codes?|adjudication\s+notes?)\b"), 2.2),
            PatternRule("eob_table_cols", "table_header", _rx(r"\bbilled\b[^.\n]{0,35}\ballowed\b[^.\n]{0,45}\b(?:plan|insurer|paid|patient|responsibility)\b"), 2.8),
            PatternRule("eob_excl_settlement", "exclusion", _rx(r"\b(?:claim\s+settlement\s+statement|settlement\s+advice|remittance\s+advice|net\s+settlement\s+amount|settlement\s+ref(?:erence)?|eft\s+reference|wire\s+transfer\s+reference)\b"), -3.2, is_exclusion=True),
            PatternRule("eob_excl_invoice", "exclusion", _rx(r"\b(?:tax\s+invoice|medical\s+invoice|unit\s+price|subtotal)\b|\bvat\s+\d+%"), -2.6, is_exclusion=True),
        ),
        combos=(
            ComboRule("eob_combo_adjudication", "supporting_combo", ((_rx(r"\b(?:allowed\s+amount|eligible\s+amount)\b"),), (_rx(r"\b(?:insurer\s+(?:paid|contribution)|plan\s+(?:paid|contribution)|benefit\s+paid)\b"),), (_rx(r"\b(?:patient\s+responsibility|member\s+responsibility|deductible|coinsurance|copay|adjustment|explanation\s+code)\b"),)), 3.0),
        ),
    ),

    # 10. Claim Settlement
    CategoryRuleSet(
        category="claim_settlement",
        patterns=(
            PatternRule("set_heading", "heading", _rx(r"\bclaim\s+settlement(?:\s+(?:statement|advice|notice|voucher))?\b|\bsettlement\s+(?:statement|advice|summary)\b|\b(?:payment\s+)?remittance\s+advice\b"), 4.0, top_position_boost=0.6, strong_heading=True),
            PatternRule("set_ref", "identifier", _rx(r"\b(?:settlement|remittance|payment\s+voucher|disbursement)\s*(?:no\.?|number|ref(?:erence)?|id|#)\s*[:#]?\s*[A-Z0-9-]{3,}\b"), 2.6),
            PatternRule("set_amount", "field_combo", _rx(r"\b(?:settlement\s+amount|net\s+settlement(?:\s+amount)?|total\s+settled|amount\s+settled|net\s+disbursed)\b"), 2.6),
            PatternRule("set_payment_info", "section_heading", _rx(r"\b(?:payment\s+information|payment\s+details|payment\s+method|bank\s+transfer|eft\s+reference|wire\s+reference|payment\s+date|remittance\s+date)\b"), 2.2),
            PatternRule("set_deductions", "field_combo", _rx(r"\b(?:deductions?|withheld\s+amount|contractual\s+reduction|rejected\s+amount|recovery\s+amount|admin(?:istration)?\s+fee)\b"), 1.8),
            PatternRule("set_disposition", "field_combo", _rx(r"\b(?:claim\s+disposition|settlement\s+status|disposition)\s*[:\-]\s*(?:settled|partially\s+settled|paid\s+in\s+full|closed|final\s+settlement)\b|\bfinal\s+settlement\b"), 2.2),
            PatternRule("set_excl_eob", "exclusion", _rx(r"\b(?:explanation\s+of\s+benefits|this\s+is\s+not\s+a\s+bill|coinsurance|your\s+responsibility)\b"), -3.2, is_exclusion=True),
            PatternRule("set_excl_invoice", "exclusion", _rx(r"\b(?:tax\s+invoice|medical\s+invoice|unit\s+price|subtotal|amount\s+due)\b"), -3.0, is_exclusion=True),
            PatternRule("set_excl_auth", "exclusion", _rx(r"\b(?:prior\s+authorization|pre-?authorization|authorized\s+services|valid\s+until)\b"), -3.0, is_exclusion=True),
        ),
        combos=(
            ComboRule("set_combo_payout", "supporting_combo", ((_rx(r"\b(?:settlement\s+(?:ref|reference|no|number|amount)|net\s+settlement|remittance)\b"),), (_rx(r"\b(?:payment\s+date|payment\s+method|bank\s+transfer|eft|wire|disbursement|deductions?|disposition|settled)\b"),)), 2.6),
        ),
    ),
)

assert tuple(rs.category for rs in DEFAULT_RULE_SETS) == KNOWN_DOCUMENT_CATEGORIES
