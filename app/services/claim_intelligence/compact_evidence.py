"""Deterministic compact evidence catalogue (E001, E002, ...) scoped strictly to an authorized logical group."""
from copy import deepcopy
from dataclasses import dataclass

from app.schemas.document_extraction import Box, ExtractionResult
from app.schemas.structured_claims import SchemaRouteDecision

EVIDENCE_CATALOGUE_VERSION = "claims-evidence-cat-v1.0.0"


@dataclass(frozen=True)
class EvidenceCatalogueEntry:
    evidence_id: str
    document_id: str
    source_sha256: str
    logical_group_index: int
    page_number: int
    block_locator: str | None
    line_locator: str | None
    word_locator: str | None
    table_locator: str | None
    cell_locator: str | None
    source_text: str
    box: Box | None
    extraction_method: str

    def to_canonical_evidence_dict(self) -> dict:
        out: dict = {
            "document_id": self.document_id,
            "source_sha256": self.source_sha256,
            "page_number": self.page_number,
            "logical_group_index": self.logical_group_index,
            "source_text": self.source_text,
            "extraction_method": self.extraction_method,
        }
        if self.block_locator is not None:
            out["block_locator"] = self.block_locator
        if self.line_locator is not None:
            out["line_locator"] = self.line_locator
        if self.word_locator is not None:
            out["word_locator"] = self.word_locator
        if self.table_locator is not None:
            out["table_locator"] = self.table_locator
        if self.cell_locator is not None:
            out["cell_locator"] = self.cell_locator
        if self.box is not None:
            out["box"] = self.box.model_dump(mode="json")
        return out


@dataclass(frozen=True)
class EvidenceResolutionError:
    rule_id: str
    field_path: str
    evidence_id: str | None
    message: str


class EvidenceCatalogue:
    """Immutable, route-scoped evidence lookup table mapping E001..Ennn to canonical ExtractionResult spans."""

    def __init__(
        self,
        *,
        document_id: str,
        source_sha256: str,
        logical_group_index: int,
        page_range: tuple[int, int],
        entries: list[EvidenceCatalogueEntry],
    ):
        self.version = EVIDENCE_CATALOGUE_VERSION
        self.document_id = document_id
        self.source_sha256 = source_sha256
        self.logical_group_index = logical_group_index
        self.page_range = page_range
        self.entries: tuple[EvidenceCatalogueEntry, ...] = tuple(entries)
        self._by_id: dict[str, EvidenceCatalogueEntry] = {e.evidence_id: e for e in self.entries}

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, evidence_id: str) -> EvidenceCatalogueEntry | None:
        return self._by_id.get(evidence_id)

    def render_prompt_block(self, *, max_chars: int = 24_000) -> tuple[str, bool]:
        """Render compact [E001] lines for the model prompt without exposing server metadata."""
        lines: list[str] = []
        current_page: int | None = None
        for entry in self.entries:
            if entry.page_number != current_page:
                lines.append(f"--- PAGE {entry.page_number} ---")
                current_page = entry.page_number
            tag = f"[{entry.evidence_id}]"
            if entry.cell_locator is not None:
                tag = f"[{entry.evidence_id} | cell]"
            lines.append(f"{tag} {entry.source_text}")
        rendered = "\n".join(lines)
        if len(rendered) > max_chars:
            return rendered[:max_chars], True
        return rendered, False

    def resolve_ids(
        self,
        ids: object,
        *,
        field_path: str,
    ) -> tuple[list[dict], list[EvidenceResolutionError]]:
        """Deterministically resolve evidence IDs. Rejects unknown, malformed, out-of-scope, or duplicate IDs."""
        errors: list[EvidenceResolutionError] = []
        if not isinstance(ids, list) or not ids:
            errors.append(
                EvidenceResolutionError(
                    rule_id="missing_evidence_ids",
                    field_path=field_path,
                    evidence_id=None,
                    message="Observed field must cite at least one valid evidence ID.",
                )
            )
            return [], errors

        resolved: list[dict] = []
        seen: set[str] = set()
        for raw_id in ids:
            if not isinstance(raw_id, str) or not raw_id.strip():
                errors.append(
                    EvidenceResolutionError(
                        rule_id="malformed_evidence_id",
                        field_path=field_path,
                        evidence_id=None,
                        message="Evidence ID must be a non-empty string.",
                    )
                )
                continue
            eid = raw_id.strip()
            if eid in seen:
                errors.append(
                    EvidenceResolutionError(
                        rule_id="duplicate_evidence_id",
                        field_path=field_path,
                        evidence_id=eid,
                        message=f"Duplicate evidence ID '{eid}' cited for field '{field_path[:80]}'.",
                    )
                )
                continue
            seen.add(eid)
            entry = self._by_id.get(eid)
            if entry is None:
                errors.append(
                    EvidenceResolutionError(
                        rule_id="unknown_evidence_id",
                        field_path=field_path,
                        evidence_id=eid[:32],
                        message=f"Unknown or out-of-scope evidence ID '{eid[:32]}' cited at '{field_path[:80]}'.",
                    )
                )
                continue
            # Defense-in-depth: ensure resolved entry still matches authorized route page range.
            if not (self.page_range[0] <= entry.page_number <= self.page_range[1]):
                errors.append(
                    EvidenceResolutionError(
                        rule_id="evidence_id_out_of_scope",
                        field_path=field_path,
                        evidence_id=eid,
                        message="Evidence ID falls outside authorized logical document page range.",
                    )
                )
                continue
            resolved.append(entry.to_canonical_evidence_dict())
        return resolved, errors


def build_evidence_catalogue(
    extraction: ExtractionResult,
    route: SchemaRouteDecision,
) -> EvidenceCatalogue:
    """Build deterministic E001..Ennn evidence catalogue strictly from pages inside route.page_range."""
    if route.document_id != extraction.document_id or route.source_sha256 != extraction.source_sha256:
        raise ValueError("Route and extraction identities do not match.")

    start_p, end_p = route.page_range
    doc_id = str(extraction.document_id)
    sha = extraction.source_sha256
    entries: list[EvidenceCatalogueEntry] = []
    counter = 0

    for page in extraction.pages:
        if not (start_p <= page.number <= end_p):
            continue
        if page.status != "completed":
            continue
        method = "ocr" if page.method == "ocr" else ("native" if page.method == "native" else "canonical_reference")
        emitted_page = False
        for block in page.blocks:
            for line in block.lines:
                text = " ".join(w.text for w in line.words if w.text).strip()
                if not text:
                    continue
                counter += 1
                entries.append(
                    EvidenceCatalogueEntry(
                        evidence_id=f"E{counter:03d}",
                        document_id=doc_id,
                        source_sha256=sha,
                        logical_group_index=route.logical_group_index,
                        page_number=page.number,
                        block_locator=block.locator,
                        line_locator=line.locator,
                        word_locator=None,
                        table_locator=None,
                        cell_locator=None,
                        source_text=text[:1000],
                        box=line.box or block.box,
                        extraction_method=method,
                    )
                )
                emitted_page = True
        for table in page.tables:
            for cell in table.cells:
                ctext = (cell.text or "").strip()
                if not ctext:
                    continue
                counter += 1
                entries.append(
                    EvidenceCatalogueEntry(
                        evidence_id=f"E{counter:03d}",
                        document_id=doc_id,
                        source_sha256=sha,
                        logical_group_index=route.logical_group_index,
                        page_number=page.number,
                        block_locator=None,
                        line_locator=None,
                        word_locator=None,
                        table_locator=table.locator,
                        cell_locator=cell.locator,
                        source_text=ctext[:1000],
                        box=cell.box or table.box,
                        extraction_method=method,
                    )
                )
                emitted_page = True
        if not emitted_page and page.raw_text and page.raw_text.strip():
            counter += 1
            entries.append(
                EvidenceCatalogueEntry(
                    evidence_id=f"E{counter:03d}",
                    document_id=doc_id,
                    source_sha256=sha,
                    logical_group_index=route.logical_group_index,
                    page_number=page.number,
                    block_locator=None,
                    line_locator=None,
                    word_locator=None,
                    table_locator=None,
                    cell_locator=None,
                    source_text=page.raw_text.strip()[:1000],
                    box=None,
                    extraction_method=method,
                )
            )

    return EvidenceCatalogue(
        document_id=doc_id,
        source_sha256=sha,
        logical_group_index=route.logical_group_index,
        page_range=route.page_range,
        entries=entries,
    )


def resolve_compact_evidence_in_canonical_payload(
    parsed_payload: dict,
    catalogue: EvidenceCatalogue,
) -> tuple[dict, list[EvidenceResolutionError]]:
    """Arm C adapter: resolve evidence=[ 'E001', ... ] lists inside a canonical-shaped payload to canonical EvidenceLocators."""
    out = deepcopy(parsed_payload)
    all_errors: list[EvidenceResolutionError] = []

    def _walk(node, path: str):
        if isinstance(node, dict):
            if "evidence" in node and isinstance(node["evidence"], list):
                ev_list = node["evidence"]
                if ev_list:
                    resolved, errs = catalogue.resolve_ids(ev_list, field_path=path or "$")
                    all_errors.extend(errs)
                    node["evidence"] = resolved
            if "alternatives" in node and isinstance(node["alternatives"], list):
                for idx, alt in enumerate(node["alternatives"]):
                    if isinstance(alt, dict) and isinstance(alt.get("evidence"), list):
                        resolved, errs = catalogue.resolve_ids(
                            alt["evidence"], field_path=f"{path}.alternatives[{idx}]"
                        )
                        all_errors.extend(errs)
                        alt["evidence"] = resolved
            for k, v in node.items():
                if k not in ("evidence", "alternatives"):
                    child_path = f"{path}.{k}" if path else k
                    _walk(v, child_path)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    _walk(out, "")
    return out, all_errors
