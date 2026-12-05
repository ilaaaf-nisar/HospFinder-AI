# HospFinder AI

> This report covers the full `AI_HOSPITAL_PROJECT` submission. Use the [deployment README](README.md) to install and run this repository. Paths under `docs/` and full-project setup instructions refer to the source project.

Hospital Finder & Medical Claims Intelligence

**Project report and technical README | Engineering demonstration | December 2026**

> **Status:** Locally working synthetic engineering MVP with documented assignment and model limitations. The operator confirmed that the Voice Bot works after interactive troubleshooting. The frozen V2 adapter is executable locally. Independent operational confirmation has not been executed; the original strict model acceptance contract remains unmet. This system is not approved for actual patient intake, clinical decisions, insurance adjudication or payment authorization.

## Current curated hospital workflow

The local `hospital_ai` directory serves 36 curated facilities, 36 approved Place IDs, and 26 independently sourced coordinate records. Specialty and city filters govern the initial search. A details follow-up resolves the selected hospital and reads its complete profile by stable hospital code. The card distinguishes the search match from all listed categories and shows available descriptions and Maps links. The spoken answer summarizes the profile and asks users to verify service availability with the facility.

Clear requests run deterministically. The opt-in local Qwen model handles unresolved references such as “the latter.” Its proposals are validated before the existing directory services supply facts. The latest profile replay used one actual Qwen call across 11 turns, and the targeted suite passed 113 tests. The synthetic assignment examples and historical Claims results below retain their original scope. Setup (`docs/SETUP_AND_REPRODUCIBILITY.md#optional-local-qwen-for-curated-voice`) · Architecture (`docs/ARCHITECTURE.md#curated-hospital-voice-path`) · Validation (`docs/HOSPITAL_CONVERSATION_VALIDATION.md`)

## Contents

- [1. Executive summary](#1-executive-summary)
- [2. Original assignment and scope](#2-original-assignment-and-scope)
- [3. System architecture](#3-system-architecture)
- [4. Technology stack and rationale](#4-technology-stack-and-rationale)
- [5. Development history — phase-by-phase](#5-development-history--phase-by-phase)
- [6. Dataset engineering and fine-tuning methodology](#6-dataset-engineering-and-fine-tuning-methodology)
- [7. Validation, evidence and financial reasoning](#7-validation-evidence-and-financial-reasoning)
- [8. Evaluation methodology and results](#8-evaluation-methodology-and-results)
- [9. Implementation challenges and solutions](#9-implementation-challenges-and-solutions)
- [10. Current limitations and prioritized improvement plan](#10-current-limitations-and-prioritized-improvement-plan)
- [11. Project structure and important files](#11-project-structure-and-important-files)
- [12. Installation and reproducibility](#12-installation-and-reproducibility)
- [13. Demonstration walkthrough and application evidence](#13-demonstration-walkthrough-and-application-evidence)
- [14. Testing, cleanup and submission integrity](#14-testing-cleanup-and-submission-integrity)
- [15. Documentation and evidence index](#15-documentation-and-evidence-index)
- [16. Final delivery checklist](#16-final-delivery-checklist)
- [17. Conclusion](#17-conclusion)

## 1. Executive summary

This project implements two connected healthcare demonstration modules. Module A accepts spoken or typed hospital queries, identifies geographic and insurance constraints, retrieves eligible hospital profiles using a vector database, calculates geographic proximity, and returns grounded textual and spoken answers. Module B processes synthetic medical documents, identifies document forms, extracts structured information using a domain-adapted language model, validates the extracted fields against document evidence, and exposes safe claims querying and analytics.

The project evolved from an isolated database and retrieval prototype into a local application with Streamlit and FastAPI interfaces. Its main technical contribution is not simply training a language model: it combines speech recognition, metadata-aware semantic retrieval, spatial search, OCR, QLoRA, constrained decoding, deterministic financial validation, provenance and human-review controls. The research also demonstrates that excellent field-level scores do not necessarily establish reliable end-to-end performance or safety under corrupted source evidence.

| Final engineering outcome | Reported result |
|---|---|
| Synthetic hospital directory | 30 hospitals; 336 specialty mappings; 10 insurers; 20 plans |
| Hospital retrieval | PostgreSQL + pgvector + PostGIS, actual vector queries |
| Speech interface | Faster Whisper, multi-turn dialogue, offline Windows SAPI TTS |
| Claims base model | Qwen2.5-1.5B-Instruct, approximately 1.54B parameters |
| V1 training | 6,001 records; 376 optimizer updates |
| V2 training | 4,000 records; 250 optimizer updates |
| Local inference | Frozen Step 250 adapter, NF4 4-bit on RTX 3070 Ti Laptop GPU |
| Latest post-cleanup selected regression suite | 195 passed, 19 skipped, 0 failures, in both working tree and extracted ZIP |
| Final cleanup | 157,340 temporary files removed; 78 archived; reported 137.7 GB recovered |
| Final project ZIP | 21,419,028 bytes; 1,043 files |
| Further paid compute during final integration/cleanup | $0.00 |

## 2. Original assignment and scope

The assignment requires a working English voice bot for nearby network hospital search, downloadable speech transcripts, area/city and specialty understanding, insurance network filtering, vector similarity search and geographic ranking. It additionally requires PyTorch/QLoRA fine-tuning for medical claims, document-form and claim-type classification, structured extraction, a Streamlit form, basic analytical queries, comparative evaluation, and architecture diagrams.

The implemented demonstration uses **fictional synthetic data**, not anonymized real patient records. The hospital directory is also fictional; it must never be used as a real hospital or insurance network directory. The distinction is important because synthetic fixtures do not establish clinical or operational validity.

### 2.1 Requirement traceability

| Requirement | Implementation and evidence | Status |
|---|---|---|
| English spoken input | Browser microphone and audio upload; local Faster Whisper | Operator confirmed Voice Bot works; individual final manual checks remain separately tracked |
| Transcript text file | UTF-8 transcript display and download | Implemented |
| Spoken output | Windows SAPI offline WAV synthesis and player | Programmatic synthesis verified; physical audibility tracked separately |
| Multi-turn intent and entities | Deterministic-first parser and session dialogue | Implemented; typed five-turn refinement demonstrated |
| Area, city, specialty, insurance | Hard filters and explicit plan/provider resolution | Implemented against synthetic data |
| Vector database | E5 embeddings, 768 dimensions, pgvector cosine similarity | Actual retrieval verified |
| Nearest hospital | PostGIS geography distance; area-reference or supplied coordinates | Implemented; geographic distance is not road distance |
| 20–50 hospital records | 30 fictional UAE hospitals | Implemented; ratings unavailable, no real network verification |
| PyTorch and QLoRA | Two completed adapters with frozen base model | Implemented |
| Document form classification | Rule-based classifier integrated with extraction pipeline | Working; fine-tuned form-classification accuracy not separately established |
| Claim-type classification | Evidence-grounded classification for Inpatient, Outpatient, Maternity, Dental, Other, with abstention | Working; separate from LLM extraction; broad classification accuracy not established |
| Structured fields | Diagnosis, procedure, claimed amount, admission date, IDs, financial roles, evidence/status | Implemented where source supports values |
| Claims RAG | LocalE5 semantic retrieval of claim evidence; controlled SQL for exact analytics | Implemented; do not misrepresent SQL answers as LLM-generated RAG |
| Required queries | Outpatient list/count, claim amount >1000, document type | Verified on synthetic fixtures |
| Streamlit testing form | Three tabs in the current app, with live and recorded claims extraction distinguished | Implemented |
| Comparative model evaluation | Matched V1 base/adapter comparison; V2 development and hybrid studies | Partial scientific acceptance; independent V2 confirmation not run |
| Working end-to-end code | Local and extracted-package verification | Engineering demo ready with documented gaps |

## 3. System architecture

### 3.1 Unified application

```mermaid
flowchart TD
    U[User: local browser] --> UI[HospFinder AI Streamlit application]
    U --> API[FastAPI and HTML alternative]
    UI --> A[Hospital voice and text services]
    API --> A
    UI --> B[Medical claims services]
    API --> B
    A --> STT[Faster Whisper and session dialogue]
    A --> E5[Local multilingual E5]
    E5 --> PG[(PostgreSQL / pgvector / PostGIS)]
    PG --> RESP[Grounded hospital response]
    RESP --> TTS[Offline Windows SAPI WAV]
    B --> OCR[PyMuPDF / Tesseract and evidence catalogue]
    OCR --> Q[Qwen 1.5B + frozen V2 LoRA]
    Q --> V[Constrained JSON / hybrid recovery / validation]
    V --> SQ[(Isolated synthetic SQLite v3)]
    SQ --> QUERY[Controlled SQL and evidence retrieval]
    QUERY --> UI
    TTS --> UI
```

### 3.2 Module A — Voice RAG pipeline

```mermaid
flowchart TD
    M[Microphone or uploaded audio] --> W[Decode and check speech signal]
    W --> STT[Faster Whisper STT]
    STT --> TXT[Exact transcript and UTF-8 download]
    TXT --> D[Intent parser and per-session dialogue]
    T[Typed message] --> D
    D --> C{Intent and entity completeness}
    C -->|Greeting, clarification, safety or unsupported| R[Deterministic grounded reply]
    C -->|Eligible search| F[Resolve city, area, specialty, insurer and plan]
    F --> E[768-dimensional query embedding]
    F --> SQL[SQL eligibility and metadata constraints]
    E --> V[pgvector cosine scoring of eligible chunks]
    SQL --> V
    SQL --> GEO[PostGIS geography distance]
    V --> K[Ranking and deduplication]
    GEO --> K
    K --> R
    R --> OUT[Text, evidence and expandable technical trace]
    R --> WAV[Offline TTS WAV]
    WAV --> PLAY[Browser playback]
```

Retrieval is **constraint-aware**. An excellent cosine score cannot override an incompatible city, specialty or mandatory insurance plan. The system retains confirmed dialogue entities and allows refinement. It asks for clarification when necessary rather than guessing. Greetings and clarifications need not invoke the vector database. The final demo uses real SQL/vector/spatial execution against the synthetic test database; the older simple directory interface is not the sole retrieval path.

Cosine similarity is the normalized dot product of query and document embeddings. pgvector supports cosine distance, which can be converted into similarity as `1 - distance`. PostGIS `ST_Distance` on geography computes distance in metres; divide by 1,000 to display kilometres. The implementation uses weighted semantic relevance and proximity in combined ranking, with explicit nearest-search behavior and stable tie-breaking in the underlying retrieval design. Exact coefficients and route-specific order should be read from the current recommendation service rather than inferred from this report. When coordinates are absent, the system can use a named area's reference point and must label this as an estimate, not exact user GPS. The final trace includes filters, candidate information, scores and distance provenance.

### 3.3 Module B — Medical claims document intelligence

```mermaid
flowchart TD
    DOC[Synthetic PDF or image] --> G[File and scope validation]
    G --> P{Native text usable?}
    P -->|Yes| PDF[PyMuPDF native text and coordinates]
    P -->|No| O[Tesseract OCR, orientation and deskew]
    PDF --> E[Evidence catalogue: page, line, cell and raw value]
    O --> E
    E --> C[Document classification and schema routing]
    C --> I[Frozen Qwen V2 inference with constrained JSON]
    E --> H[Deterministic labelled-table candidates]
    I --> H
    H --> VAL[Strict schema, evidence, numeric and financial validation]
    VAL --> R{Disposition}
    R -->|Validated| PROV[Provisional extraction]
    R -->|Review required| REV[Review-only supported fields and issues]
    R -->|Rejected or withheld| STOP[Excluded from trusted financial totals]
    PROV --> DB[(Synthetic SQLite and audit trail)]
    REV --> DB
    STOP --> DB
    DB --> HR[Explicit human verification]
    HR --> Q[Read-only queries and permitted reviewed aggregates]
```

A valid JSON object is not necessarily a correct extraction. Each supported critical value must be tied to source evidence, monetary roles must remain distinct, and ambiguous values must not be converted to zeros. The hybrid extractor adds independently supported missing rows and identifiers without silently replacing conflicting model output. A rejected record cannot be promoted directly to validated by recovery. Human approval is separate from automated validation.

### 3.4 Training and MLOps architecture

```mermaid
flowchart LR
    S[Synthetic source documents and labels] --> SPLIT[Template-family split and frozen manifests]
    SPLIT --> TOK[Tokenizer and assistant-only loss masks]
    BASE[Pinned Qwen 1.5B base] --> NF4[NF4 quantization and BF16 compute]
    TOK --> TR[PyTorch / PEFT QLoRA training]
    NF4 --> TR
    TR --> CK[Versioned checkpoints and integrity manifests]
    CK --> REC[Bounded resume and recovery]
    REC --> TR
    CK --> EV[Teacher-forced and generative evaluation]
    EV --> FREEZE[Frozen experimental Step 250 adapter]
    FREEZE --> LOCAL[Local inference and deterministic validation]
```

## 4. Technology stack and rationale

| Technology | Role and reason for selection |
|---|---|
| Python 3.11.9 | Main implementation language and reproducible runtime |
| PowerShell / VS Code | Windows development, scripts and local execution |
| Streamlit | Interactive microphone, text search, document testing, analytics and evaluation UI |
| FastAPI / Uvicorn | Alternative local API and HTML demonstration |
| PostgreSQL | Relational hospital metadata and network eligibility |
| pgvector | Store/query 768-dimensional embeddings in the same relational system |
| PostGIS | Accurate straight-line geography distances and spatial indexing |
| SQLite | Isolated, lightweight synthetic claims MVP storage; not production PostgreSQL claims persistence |
| Sentence Transformers / multilingual E5 base | Local semantic embeddings and cross-language representation; English is the validated workflow |
| Faster Whisper / CTranslate2 | Efficient offline speech recognition with CUDA support |
| Windows SAPI | Offline speech synthesis without a paid service; eSpeak NG was explored in earlier CLI work |
| PyMuPDF | Native PDF text and positional extraction |
| Tesseract / Pillow | Scanned-document OCR, image rotation and preprocessing |
| Pydantic / JSON Schema | Explicit typed document contracts and strict validation |
| Python Decimal | Currency-aware exact monetary comparisons and reconciliation |
| Qwen2.5-1.5B-Instruct | Compact instruction model suitable for resource-constrained inference and QLoRA |
| PyTorch / Transformers | Model execution, training, tokenization and inference |
| PEFT / bitsandbytes | Low-rank adaptation and 4-bit quantization |
| Accelerate / safetensors | Training support and tensor artifact serialization |
| Hugging Face Hub / Jobs | Pinned model artifacts, cloud training and immutable checkpoint retrieval |
| CUDA / NVML / psutil | Hardware/resource monitoring and bounded execution |
| pytest / unittest / Streamlit AppTest | Unit, integration, UI-event and migration verification |
| Mermaid | Renders the architecture diagrams in Markdown viewers with Mermaid support |

The project explored optional local Ollama and Gemini/Maps-assisted hospital-preview routes during research. The final synthetic demonstration relies on deterministic routing and locally cached models; it does not require a paid LLM or Maps API. LangChain/LangGraph are assignment suggestions, not necessary to the custom implementation; their use is not asserted here.

## 5. Development history — phase-by-phase

The following ledger reconstructs the actual work from operator logs and phase reports. Early roadmap numbers and later execution labels were not always the same. Where a precise subphase report was not available, the activity is described without inventing a completion date, metric or official phase number. A phase marked complete may mean **engineering work completed**, not that its model acceptance gate passed.

### 5.1 Foundation and Module A (Phases 1–7)

| Phase / workstream | What was implemented, investigated or verified | Outcome |
|---|---|---|
| 1 — Environment foundation | Python/VS Code, isolated venv, PostgreSQL, PowerShell, dependencies, CUDA-capable workstation | Established |
| Early database and data work (Phases 2–3 in original roadmap) | Hospital, location, specialty, insurer, plan and mapping schemas; synthetic directory; extensions; schema migrations and seed/ingestion checks | Working isolated synthetic database. Exact original subphase labels not fully recoverable |
| Early RAG work (Phases 4–5 in original roadmap) | Hospital text profiles and metadata, E5 embeddings, vector indexes, geographic queries, deterministic entity extraction and initial voice architecture | Implemented; later refined in Phases 6–7 |
| 6 — Hospital retrieval evaluation | Exact eligibility, area/city, specialty/insurance, geographic and semantic ranking; independent fixture oracle | 39/39 reported evaluation cases passed |
| 7 — English voice baseline | Faster Whisper Small CUDA FP16, audio fixtures, STT, transcript normalization, intent/entity resolution, confirmation logic, spoken response | Fixed human-audio result improved from 17/31 to 25/31; 0 eligibility violations in hardened run |
| 7 — Speech hints and recovery | Compared no hints, initial prompt and hotwords; retained optional hints because they can introduce specialty substitutions; tested confirmation and correction | Raw WER 9.77% in best fixed-audio configuration; 76% entity accuracy, not a full speech acceptance pass |
| 7 — Multi-turn CLI | Explicit recording, listening/processing/speaking, confirmation, numbered selection, repeat, corrections, cancellation, reset and emergency preemption | Six stub-recognizer recovery flows passed; genuine follow-up/held-out recording coverage incomplete at that stage |
| 7 — Local runtime and optional provider exploration | Resolved Windows runtime, pytest permissions and audio tooling; evaluated deterministic versus optional local LLM routes and memory/latency | Deterministic-first architecture retained |
| 7C — Real-world directory research | Source collection, rights/provenance checks, geographic normalization, clinical/insurance catalogues; candidate directory (36 entries at one audit) | Rights-gated internal preview only; unknown coverage not invented |
| 7C.2 — Internal preview | Identity/location lookup, optional grounded Maps trials, exact scope and no-match handling; distinguish source-reported facts from eligibility | Preview, not real network verification; live Maps not required in final demo |
| 7C.3 — PostgreSQL real-preview ingestion | Separate migration 009 and nullable geography, explicit target checks, profile/embedding commits, JSON/PostgreSQL parity checks, read-only replay | Reported parity for selected probes; no documented clinical/insurance match inferred from identity/geography |
| 7D — Further real-world acceptance | Additional rights, coverage verification and release work | Deferred; final assignment uses fictional hospitals |

Database foundation details: PostgreSQL 19 development installation, PostGIS 3.7.0, pgvector 0.8.7; migrations 001–006 established extensions, master tables, mappings, vectors, claim tables and indexes. A malformed index migration containing console output was corrected and rerun. pgvector dimensions and HNSW index presence were verified; a database password environment-variable conflict was resolved. The real-preview migration is separately scoped. The final synthetic hospital database is `hospital_ai_test`.

### 5.2 Module B foundation (Phase 8)

| Phase | Work and outcome |
|---|---|
| 8.1 / early claims foundation | Designed a separate claims module, document lifecycle, privacy boundary and typed extraction interfaces. Exact 8.1 acceptance record not available in this synthesis. |
| 8.2 / isolated database and storage | Claims, document, extraction and processing-log models; tenant-aware relationships, scoped roles, deduplication and private staging/quarantine. |
| 8.2D | Restricted foundation tested in isolated preview/disposable PostgreSQL databases; default-deny tenant controls, synthetic-only smoke tests, cleanup. Persistent sensitive intake and public claims endpoints remained disabled. |
| 8.3 | Native PDF and OCR extraction, page routing, layout coordinates, evidence catalogues, file handling and unusable-input withholding. Earlier subphase numbering not fully established from the available reports. |
| 8.3D | OCR extraction reliability and regression work preceding English OCR closure. |
| 8.3E | English OCR orientation recovery, bounded PSM fallback, TSV coordinates, native PDF/page/table routing; 19/19 orientation recovery, 0/6 false acceptances, 0/45 unnecessary withholdings, 6/6 native PDF and 4/4 ruled-table checks. Arabic/bilingual validation deferred. |
| 8.4 | English document taxonomy and deterministic classification; held-out synthetic canonical/native/OCR macro F1 1.0000, logical-boundary F1 1.0000; 10/11 unsupported/unknown detections and one ambiguous-record error. This is classifier performance, not QLoRA classification accuracy. |
| 8.4 follow-up | Investigated colon-heading regex defect and classification ambiguity. Do not silently alter historical held-out scores. |
| 8.5 | Ten versioned Pydantic document schemas and JSON Schema exports; eight-layer deterministic validation; evidence, currency and temporal rules; evaluator with explicit denominators. Canonical/native evidence 203/203 in each track; rotated OCR evidence 142/142 on six accepted fixtures; blur withheld. |
| 8.6 / 8.6A and subsequent extraction preparation | LLM structured extraction baseline, prompt/evidence serialization and evaluation contracts, with category routing and bounded regression coverage. Exact individual subphase metrics are not reproduced without their complete reports. |

The extraction system distinguishes document categories from insurance claim categories. Its field statuses include `observed`, `derived`, `not_found`, `unreadable`, `ambiguous`, `conflicting` and `not_applicable`. Evidence links carry source identifiers and locations. Explicit zero differs from unknown, and source text is preserved even when validation rejects the interpreted value.

### 5.3 Initial fine-tuning and independent evaluation (Phase 9.1–9.4G)

| Phase | Work and outcome |
|---|---|
| 9.1 | Prepared V1 synthetic SFT data, family-aware train/validation/test partitions, pinned base model and isolated training dependencies. Train 6,001; validation 1,999; test 1,999. |
| 9.2 | QLoRA feasibility, tokenizer and assistant-only masking, local resource checks and model loading; standard RAM/VRAM guardrails blocked some attempts. |
| 9.2A | Profiled bounded memory stages; explicit BF16 loading, selective RMSNorm upcast instead of broad frozen embedding upcast, streaming dataset reads, staged subprocesses and update-budget ledger. Separately approved experimental lower-RAM guardrail; no silent truncation. |
| 9.2B | Subsequent resource/feasibility remediation and bounded training readiness. Exact standalone acceptance metrics are not available in this synthesis. |
| 9.3 | Completed V1 local one-epoch QLoRA training: 376 updates, 6,001 records, 8,696,918 sequence tokens and 4,489,979 supervised tokens. |
| 9.3A | Recovered completed checkpoints without extra optimizer updates; diagnosed generation dtype failure; audited low loss with counterfactual checks; exported unmerged final and selected V1 adapters. |
| 9.4 | Froze independent evaluation protocol and nested 100/500/1,999 record cohorts before inference. Completed matched 100-record Stage A; larger stages not completed. |
| 9.4A | Independent base versus fine-tuned execution, instrumentation/recovery and timing analysis. V1 clean-text Stage A showed strong extraction but review recall failed. |
| 9.4B | OCR robustness evaluation and extraction failure analysis. Large schema/field performance drop on scanned inputs; no claim of clean-text generalization to OCR. |
| 9.4C | Audited OCR, schema, evidence and contract failure modes; prepared remediation rather than relaxing targets. |
| 9.4D | Frozen development cohort, matched baseline/prompt/constrained generation experiments, real tokenizer and resource controls; demonstrated that grammar constraints cannot alone ensure semantic accuracy. |
| 9.4E | Intermediate analysis/remediation bridge between constrained experiments and hybrid evaluation; exact standalone completion record unavailable. |
| 9.4F | Evidence-labelled deterministic candidates and hybrid merge/replay; 90 candidates reported, but 0/11 rejected records recovered in the earlier strict test. |
| 9.4G | Financial diagnostic: 26 records, 20 eligible and 6 withheld controls; 20/20 strict rejected, raw financial recovery incomplete. Zero model calls on withheld controls; motivated targeted V2 training. |

### 5.4 V2 data, training and cloud reliability (Phase 9.4H–9.4L)

| Phase | Work and outcome |
|---|---|
| 9.4H | Closed V1 financial diagnostic; designed targeted V2 data and bounded pilot dataset. No weights loaded or optimizer updates in this readiness phase. |
| 9.4I | Built full V2 train/validation corpus (4,000/500), frozen 100-document generative validation subset and separate sealed 160-document confirmation set. 120 eligible, 40 withheld; sealed gold remains outside execution. |
| 9.4J | Implemented separate V2 trainer, frozen config, chunked loss correctness, schedule, CPU/CUDA feasibility and resource checks. Local disk/RAM below approved floor prevented full local training. |
| 9.4J-A (cloud feasibility iterations through A.8) | Packaged private worker, isolated immutable inputs, resource checks, receipt/checkpoint integrity, leases, bounded budgets and tiny cloud feasibility runs. A.8 completed three disposable updates and resume proof; not the final training run. |
| 9.4K-A | Enabled authorization-gated train/train-resume launcher and immutable checkpoint recovery workflow. Offline/cloud-safety tests and worker build verification. |
| 9.4K-B | Stage 1 L4 training completed 249/250 updates before safe deadline; preserved exact next record, optimizer/scheduler/RNG and frozen-base checks. |
| 9.4K-C | First resume attempt failed before final update because the local manifest included a PEFT-generated README not published in the checkpoint. No hidden training continuation. |
| 9.4K-D | Fixed optional README manifest handling with a narrow compatibility exception; real PEFT lifecycle tests; successful cross-Job resume to step 250. Final V2 model-only decision remained `TRAINING_COMPLETE_NO_ACCEPTABLE_CANDIDATE`. |
| 9.4L | Planned independent confirmation of frozen candidate/pipeline. Not executed; no claim of independent V2 acceptance. |

### 5.5 OCR and semantic remediation (Phase 9.4M–9.4R)

| Phase | Work and outcome |
|---|---|
| 9.4M | Deterministic review routing for ambiguous dates and critical evidence. Historical Step 250 F1 99.06% retained; one unsafe case remained due to silent OCR identifier substitution. |
| 9.4N | Reconstructed OCR example, deskew and multi-pass disagreement detection. Flagged `V2V-CLM-749282` vs `V2V-CLM-740282`; zero unsafe in diagnostic replay but precision 89.47%; 19/46 reconstructed OCR catalogues diverged from frozen evidence. Original raster binaries unavailable. |
| 9.4O-A | Calibrated unrotated OCR critical-token threshold from 78 to 65; fractional deskew threshold 0.4° retained. Persisted 100 reconstructed development documents and audited revised references v2.0.0. |
| 9.4O-B | First inference Job failed on BF16 tensor-to-NumPy hashing before generation; fixed dtype-safe fingerprinting and reran. Fresh 100-doc Step 250 inference completed: 31,096 tokens, 13.85 tok/s, about 37.4 minutes of generation, F1 96.49%. |
| 9.4P | Prescription ambiguity checks, lossless JSON repair, separate partial field recovery, strict numeric evidence checks v4.1.0. Corrupted values quarantined rather than guessed; historical strict acceptance still failed. |
| 9.4Q-A | Independently audited 100 development references; version v2.1.0 corrected four corrupted fields across three documents. Verified real Qwen tokenizer/grammar offline; froze 10-document diagnostic cohort. |
| 9.4Q-B | One bounded constrained inference run on 10 documents, 5,130 tokens at 11.35 tok/s; 10/10 grammar complete, no fallback/dead end. Strict semantic omissions persisted. Decision `NO_GO_CONSTRAINED_DECODING_INSUFFICIENT`. |
| 9.4R | Generalized table/identifier recovery, financial role validation, EOB/invoice/settlement adjustment-status fix, strict v4.2.0 and separate hybrid partial contract. Recovered two omitted EOB rows and readable claim reference. 369 passed/1 skipped; 21/21 protected artifact hashes matched at that stage. Decision `GO_FOR_OPERATOR_REVIEW_OF_HYBRID_PIPELINE`. |
| Operator freeze | Approved separate partial-recovery contract only for synthetic engineering demo; rejected fresh paid 100-doc inference, retraining and sealed confirmation. Original strict contract retained. |

### 5.6 Final integration and submission (post-9.4R workstreams)

These are actual subsequent workstreams, not invented numbered research phases.

| Workstream | Implementation and verification |
|---|---|
| MVP integration | Unified FastAPI/HTML, isolated SQLite synthetic records, review history, controlled claims queries, authentic recorded-prediction fallback. |
| Assignment alignment | Added required Streamlit six-section interface, real PostgreSQL/E5/pgvector/PostGIS retrieval, audio/transcript and claims querying. Corrected incorrect 7B assumption; actual base is 1.5B. |
| Local inference | Retrieved existing frozen V2 adapter; verified live GPU inference with no retraining. Reported 7.52–8.19 tok/s and sampled peak VRAM 1,472 MB in one smoke test. |
| Legacy SQLite fix | Old 41-column `claims_records` lacked nine new fields. Split table creation, migrations and indexes; schema v0→v2, 50 columns, 10 records and 20 old audit events preserved plus migration event. Fixed Tab D analytics key mismatch. |
| Interactive UI fixes | Corrected `city_filter` signature, duplicate plan/provider and area/city composition; added multi-turn greetings/clarifications, persisted session responses and WAV rendering; updated Streamlit deprecations. |
| Financial role correction | Schema v2→v3; removed EOB billed amount conflation with actual claimed amount. Unknown claim amounts remain unresolved. |
| Microphone integration | Separated typed, uploaded-audio and microphone actions; tested recorder widget event, prevented duplicate rerun processing; real Whisper/SAPI fixture tests. Browser recording initially failed silently, then explicitly rejected no-audible-signal recordings. Operator subsequently confirmed Voice Bot working. Exact final physical microphone configuration fix was not reported. |
| Submission packaging | Versioned ZIPs, setup guide, architecture, model/dataset cards, evaluation and limitations. Checked extraction and required files. |
| Final cleanup/freeze | Removed 157,340 verified temporary files, archived 78, kept active models/environments/SQLite/Git. Exact final ZIP and local selected suite passed 195 tests with 19 skips and zero failures. Four historical protected paths absent, one byte-identical replacement verified; remaining absences not concealed. |

The previously planned production persistence and deployment stages were intentionally not completed. The isolated SQLite demonstration is not a replacement for the PostgreSQL claims foundation or a production medical system.

## 6. Dataset engineering and fine-tuning methodology

### 6.1 Source data and splits

The datasets were generated from synthetic narratives, document templates and rendered images/PDFs. They do not contain real patient records. Categories cover medical invoices, claim forms, discharge summaries, prescriptions, lab reports, consultations, diagnostic reports, insurance authorizations, explanations of benefits (EOBs) and claim settlements. Layout diversity, adversarial variations, missing/ambiguous fields, multiple currencies and OCR stress are intentionally represented. Family-level partitioning reduces near-template leakage; it does not eliminate all synthetic generator biases.

| Dataset | Records | Purpose |
|---|---:|---|
| V1 training | 6,001 | Initial supervised domain adaptation |
| V1 validation | 1,999 | Checkpoint selection and development monitoring |
| V1 independent test pool | 1,999 | Nested evaluation; only 100 paired clean records completed in Stage A |
| V2 training | 4,000 | Targeted remediation and retention |
| V2 validation | 500 | Teacher-forced and generative development checks |
| V2 generative development subset | 100 | Fixed checkpoint comparisons; later OCR reconstruction/revision explicitly versioned |
| V2 independent confirmation | 160 (120 eligible, 40 withheld) | Future independent operational test; NOT EXECUTED |

V2 train allocation: 1,600 financial, 1,000 nonfinancial OCR, 1,000 V1 clean-retention, 400 uncertainty examples. It spans 146 training families and 3,903 physical source documents representing 4,000 logical records. The source modalities comprise 2,030 actual OCR inputs (1,020 PNG, 550 JPEG, 460 scanned PDF), 810 native PDF and 1,160 canonical-text records. Alternate representations were excluded to avoid duplication and unsuitable examples quarantined (52 training, 13 validation reported). Validation included 100 clean/canonical, 150 native and 250 OCR records. The separate confirmation set includes 83 unseen families; of its 120 eligible documents, 43 require review and 77 do not. Withheld controls comprise 20 nonmedical and 20 severely blurred records.

These figures are dataset composition, not measured real-world prevalence. Frozen references, template-family splits, manifests, source-only inputs, checksums and strict withholding policies are used for reproducibility. Some earlier development raster binaries were not retained, so later OCR reconstructions were explicitly treated as reconstructed rather than original source evidence. Reference revisions are separately versioned; historical scores are not silently recomputed or relabeled.

### 6.2 Why QLoRA?

Full fine-tuning updates all base parameters and requires substantially more VRAM, gradients and optimizer memory. LoRA freezes the pretrained weights and learns small low-rank matrices that modify selected linear layers. For an original weight matrix W, the effective transformation is W + (alpha/r)BA, where A and B have rank r. QLoRA stores the frozen base in 4-bit form, while training the adapter in a higher-precision computation path. The final adapter is portable and does not require a duplicate full base-model checkpoint.

The two training generations use the same pinned Qwen base. V1 established that targeted supervision could generate schema-specific, evidence-linked outputs. V2 focused on deficiencies revealed by OCR and financial evaluation rather than simply extending V1's training epochs.

| V2 training parameter | Configuration |
|---|---|
| Base | `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0 base license) |
| Base revision | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Base parameters | 1,543,714,304 reported; 338 frozen tensors |
| Quantization | NF4 4-bit, double quantization |
| Compute precision | BF16 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Target projections | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Microbatch / gradient accumulation | 1 / 16 |
| Effective batch size | 16 examples per optimizer update |
| Maximum sequence length | 2,816 tokens |
| Optimizer | Paged AdamW 8-bit |
| Learning-rate schedule | 8e-5 to 8e-6, cosine; 13 warmup updates |
| Gradient checkpointing | Non-reentrant |
| Chunked loss | 256-token chunks |
| Masking | Assistant response only; prompt/padding excluded with -100 labels |
| Completed updates | 250/250 |
| Completed records | 4,000/4,000 |
| Total sequence tokens | 4,125,703 |
| Supervised tokens | 1,782,843 |
| Truncation / skipped / duplicate schedule entries | 0 reported |
| Adapter identity | 392 trainable adapter tensors reported |

Teacher-forced validation measures loss under known previous target tokens. Autoregressive evaluation generates independently and is more informative for actual extraction behavior. V2 evaluated 500 teacher-forced validation records every 50 steps and used fixed generative subsets at intermediate checkpoints, with full 100-record development evaluation at steps 200 and 250. Step 250 teacher-forced loss was 0.004609 versus 0.005227 at step 200. These low losses are not evidence of clinical accuracy. Synthetic regularity and template similarity can make loss unusually low; the V1 recovery phase included masking/loss audits and counterfactual perturbations.

### 6.3 Resource constraints and training reliability

Development machine: Windows 11, Intel Core i7-12650H, 16 GB RAM, NVIDIA RTX 3070 Ti Laptop GPU with 8 GB VRAM. Separate `venv` and `.venv-training` environments isolate application from training dependencies. The training runtime used Python 3.11.9, PyTorch 2.9.1+cu128, Transformers 4.57.6, PEFT 0.18.1, Accelerate 1.12.0, bitsandbytes 0.49.1, datasets 3.6.0, safetensors 0.8.0 and tokenizers 0.22.2 in the recorded training lock; use the consolidated requirements.txt for the current installation. It embeds the historical training lock.

V1 was trained locally after resolving memory spikes and mixed-precision issues. V2 local feasibility was blocked by available memory/disk requirements, so bounded cloud L4 execution was used. Its reliability features included explicit operator approval, immutable worker/input revisions, source hashes, monitored RAM/VRAM/disk/temperature, finite loss/gradient checks, no automatic paid retries, deadline-driven checkpoint publication, resumable state and receipt ledgers. The 249→250 cross-Job recovery proved that the final update could be resumed without repeating the previous 249. Base weights were verified unchanged. Training cost estimates recorded for the successful V2 training stages totalled approximately $2.09–$2.16; this excludes some earlier diagnostics, failed attempts and subsequent inference. These are historical estimates, not a billing statement. No additional paid compute is required for the final local demo.

### 6.4 Frozen model identity

| Artifact | Identity |
|---|---|
| Base weights | `data/models/base/Qwen2.5-1.5B-Instruct/model.safetensors` |
| Base size | 3,087,467,144 bytes |
| Base SHA-256 | `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee338` |
| V1 selected adapter | `data/models/claims_qlora/v1/runs/run_20261129T154907Z/selected_adapter/` |
| V1 adapter SHA-256 | `5fd1c289037201f1b6d09ad41f2719e10ec90e28749860491d768af96efa4976` |
| V2 active adapter directory | `data/models/claims_qlora/v2_step250_frozen/` |
| V2 private repository | `Ilaaaf/ai-hospital-claims-qlora-v2-train` |
| V2 immutable Step 250 revision | `dba76da63bdf4a98a877a856717661346bcbc644` |
| V2 adapter SHA-256 | `20d8ca770b1715a90f51236d372d346ef2bc21b441c602e8bef28e5ab770cad3` |
| E5 | `intfloat/multilingual-e5-base`, revision `d13f1b27baf31030b7fd040960d60d909913633f` |
| STT | `Systran/faster-whisper-small`, revision `536b0662742c02347bc0e980a01041f333bce120` |

The V2 artifact is a **frozen experimental inference adapter**, not an independently accepted selected adapter. Its use is authorized for the synthetic MVP only. Do not present it as an accepted model release. The base and adapter must be compatible; do not substitute a 7B model. Public base-model downloads and the supplied custom adapter avoid further cloud GPU training.

## 7. Validation, evidence and financial reasoning

### 7.1 Validation layers

1. Strict JSON parsing: reject malformed, oversized, duplicate-key or nonfinite payloads.
2. Category-specific schema validation: enforce known fields, types, allowed statuses and correct document routing.
3. Observation semantics: distinguish absent/unreadable/ambiguous/conflicting from observed or deterministically derived values.
4. Evidence validation: verify the locator, source text, document/page and support for each extracted value.
5. Numeric verification: exact token completeness, sign, currency, units and strict treatment of corrupted numbers.
6. Financial reconciliation: use Decimal and role-specific operands; distinguish passed, failed and not evaluable.
7. Temporal and prescription checks: partial or conflicting dates, unsafe ambiguity, dose/unit/frequency/route uncertainty.
8. Review routing: preserve all uncertainty and reject unsupported critical outputs; maintain immutable raw prediction and audit history.

Constrained decoding masks tokens that violate the JSON grammar. This improves syntax but does not guarantee that a syntactically valid value appears in the source document. Hybrid recovery addresses semantic completeness by finding independently labelled rows, columns and identifiers. Partial recovery retains supported fields **only under a separate review-aware contract**; it does not silently replace the strict whole-document scoring policy.

### 7.2 Financial semantics

| Concept | Meaning |
|---|---|
| Billed amount | Provider invoice/service charges |
| Claim amount | Amount explicitly claimed/submitted |
| Approved amount | Amount explicitly authorized/approved |
| Paid amount | Payment explicitly recorded |
| Patient responsibility | Patient's documented share |
| Adjustment / deduction | Role-specific amount, possibly signed or zero |
| Unknown | No reliable amount; NULL/unresolved, never assumed zero |

These amounts are not interchangeable. An invoice total is not automatically a claim amount, an approval is not a payment, and insurance authorization is not proof of actual coverage. Currency is explicit; aggregate only within a currency unless a separately supported conversion policy exists. The v4.2 validator corrected a list-truthiness bug: `[{'status':'not_found'}]` must not bypass reconciliation merely because the list is nonempty. Unreadable or conflicting operands cannot be assumed zero. SQLite schema v3 also corrected the earlier EOB billed-to-claimed backfill conflation.

### 7.3 Example provisional output (illustrative, not an inference result)

```json
{
  "document_type": "claim_form",
  "claim_type": "Outpatient",
  "diagnosis": null,
  "procedure": null,
  "claim_amount": "1450.00",
  "claim_amount_currency": "USD",
  "admission_date": null,
  "human_approval_status": "pending",
  "review_status": "review_required"
}
```

The actual schema is category-specific and uses richer field observations and evidence references. The example above is a simplified presentation of assignment fields; do not treat it as a substitute for the canonical Pydantic model. Unknown clinical values are deliberately not invented. A real synthetic outpatient fixture yielded USD 1,450 in the reported live functional run.

## 8. Evaluation methodology and results

All numbers below are historical reported results, not new experiments executed for this README. The cohorts, policies and generation modes differ; do not pool their results into a single accuracy number.

### 8.1 Metrics

- Precision = TP / (TP + FP); recall = TP / (TP + FN); F1 = 2 × precision × recall / (precision + recall).
- Strict field F1 counts supported exact matches, including omitted fields as false negatives. Document rejection can penalize fields that might otherwise be independently correct.
- Schema compliance measures structurally valid outputs, not factual accuracy.
- Evidence-supported accuracy measures field support according to the evaluation contract; monetary/date/identifier exact match use their own denominators.
- Explicit review recall measures detection of reference review-required cases; review precision measures the proportion of flagged cases that truly require review. Rejection-inclusive nonvalidation is reported separately.
- Word error rate (WER) and character error rate (CER) use edit distance divided by reference token/character count. Entity accuracy is distinct from speech transcription accuracy.
- Unsafe validated cases, unsupported accepted critical values, false row associations and model calls on withheld controls are safety counters, not ordinary F1 scores.

### 8.2 Voice and hospital evaluation

| Metric | Historical result |
|---|---:|
| Phase 6 hospital retrieval | 39/39 |
| Phase 7 English text | 31/31 |
| Initial fixed human-audio cases | 17/31 |
| Hardened fixed human-audio cases | 25/31 (32 recordings) |
| Raw WER, initial → best | 11.56% → 9.77% |
| Raw CER, best | 2.59% |
| Entity accuracy, initial → best | 60% → 76% |
| Eligibility violations, initial → best | 9 → 0 |
| Expected structured clarifications | 7/7 |
| Emergency control | 1/1 |
| Expected retrievals completed | 15/21 |

Historical file-input measurements with TTS disabled: Whisper CUDA inference p50/p95 207/330 ms; first-turn p50/p95 1.59/2.36 s; full case processing including confirmation 2.36/6.11 s. Later MVP audio-file smoke test reported exact transcription on one known query and roughly 14 seconds for a tested voice path. These are different tests. The operator subsequently demonstrated typed five-turn refinement with area→specialty→insurance counts 3→2→1 and confirmed the Voice Bot working. A comprehensive new microphone/speaker and held-out accent/noise benchmark is still not established. No production STT acceptance is inferred.

### 8.3 V1 — base versus fine-tuned

| Matched clean Stage A (100 documents) | Base | Fine-tuned V1 |
|---|---:|---:|
| Strict extraction field F1 | 0.00% under strict contract | 99.29% |
| Schema-compliant output | Base results failed strict schema on the reported comparison; consult paired artifact for aggregate denominator | 100/100 |
| Evidence-supported accuracy | Not separately reproduced here | 99.01% |
| Monetary exact match | — | 99.73% |
| Date exact match | — | 99.00% |
| Identifier exact match | — | 99.18% |
| Explicit review recall | — | 80.00% (16/20) |

The base's strict failure is not proof it lacks all medical knowledge; the evaluation specifically measures compliance with the project's extraction contract. The fine-tuned model substantially improved that task but failed the required review recall target of 95%. Stage B (500) and Stage C (1,999) were not completed. The clean Stage A results cannot be generalized to OCR or unseen real-world data.

OCR stress exposed a large performance drop: V1 independent OCR evaluation had 35 eligible and 15 withheld documents, 34/35 JSON parse, 16/35 schema compliance and strict F1 44.64%. Later constrained/hybrid diagnostic (30 eligible, 10 withheld) reached F1 73.93%, but 11 rejected documents remained. Phase 9.4G financial pilot had 20 eligible and six withheld, with all 20 strict rejected. These were the rationale for targeted V2 data generation, not additional unfocused epochs.

### 8.4 V2 checkpoint and fresh development inference

| Metric | Step 200 historical dev (100) | Step 250 historical dev (100) | Step 250 fresh reconstructed OCR dev (100), v3 validation |
|---|---:|---:|---:|
| Strict field F1 | 98.79% | 99.06% | 96.49% |
| Evidence-supported accuracy | 98.12% | 98.66% | 93.84% |
| Monetary exact match | 98.54% | 98.54% | 87.86% (181/206) |
| Identifier exact match | 97.39% | 98.26% | 94.78% (109/115) |
| Date exact match | 97.26% | 98.63% | 95.89% (70/73) |
| Explicit review recall | 85.71% | 91.43% | 91.43% (32/35) |
| Unsafe validated cases | 3 | 2 | 1 |
| Schema compliance | Consult checkpoint artifact | Consult checkpoint artifact | 98/100 |

Historical Step 250 had 736 TP, 4 FP and 10 FN (precision 99.46%, recall 98.66%, F1 99.06% after rounding). Step 250 was preferred for further development but not accepted. Later deterministic date routing improved review recall on a replay to 94.29%, without solving silent OCR substitution. Fresh Phase 9.4O generation on reconstructed input documents used fixed Step 250 weights, produced 100 JSON outputs and 98 schema-valid outputs, and had 64 validated, 33 review-required and three rejected. The apparent deterioration is meaningful: reconstructed OCR evidence differs from the original development representation. Compare like-for-like runs only.

### 8.5 Phase 9.4Q/R — same 10-document diagnostic cohort

Reference version: `claims-v2-dev-ocr-eval-v2.1.0`. The six arms compare cached unconstrained or genuinely generated constrained outputs with different postprocessing policies. Arms 1–4 were reproduced in Phase R; Arms 5–6 were CPU replays of constrained output, not additional model generation.

| Arm | Final schema | Field F1 | Evidence | Monetary | IDs | Dates | Rows | Explicit review recall | Unsafe validated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Unconstrained strict v4.1 | 8/10 | 61.11% | 55/124 | 27/63 | 7/16 | 4/7 | 5/12 | 37.5% | 0 |
| 2. Unconstrained repair + partial v4.1 | 9/10 | 89.96% | 103/124 | 50/63 | 14/16 | 6/7 | 10/12 | 87.5% | 0 |
| 3. Constrained strict v4.1 | 10/10 | 74.63% | 75/124 | 39/63 | 9/16 | 5/7 | 5/12 | 62.5% | 0 |
| 4. Constrained partial v4.1 | 10/10 | 95.87% | 116/124 | 58/63 | 15/16 | 7/7 | 10/12 | 100% | 0 |
| 5. Constrained hybrid strict v4.2 | 10/10 | 79.43% | 83/124 | 44/63 | 10/16 | 5/7 | 7/12 | 62.5% | 0 |
| 6. Constrained hybrid separate partial v4.2 | 10/10 | 99.20% | 124/124 | 63/63 | 16/16 | 7/7 | 12/12 | 100% | 0 |

All six arms reported zero false row associations and 100% explicit review precision on this diagnostic. Arm 6 retained two validated and eight review-required records. Arm 5 retained two validated, five review-required, three rejected. Review-only recovery must not be mistaken for full validated output or an independently passing model.

```mermaid
xychart-beta
    title "10-document diagnostic: field F1 (%)"
    x-axis ["1 Strict", "2 Partial", "3 Constrained", "4 Constrained+partial", "5 Hybrid strict", "6 Hybrid partial"]
    y-axis "F1 (%)" 0 --> 100
    bar [61.11, 89.96, 74.63, 95.87, 79.43, 99.20]
```

The diagnostic deliberately targets difficult cases and selected controls; it does not estimate population accuracy. The strongest scores reflect improved deterministic recovery and a different review-aware scoring contract, not retrained model weights.

### 8.6 Mixed cached sensitivity analysis — not a fresh 100-document constrained test

Phase 9.4R combined 90 cached unconstrained predictions and ten constrained predictions, applying the new hybrid validator/recovery offline. It reported the following under the **separate partial-recovery contract**:

| Metric | Mixed cached result |
|---|---:|
| Field F1 | 99.53% |
| Evidence-supported accuracy | 99.73% |
| Monetary exact match | 202/202 (100%) |
| Identifier exact match | 115/115 (100%) |
| Date exact match | 72/73 (98.63%) |
| Explicit review recall | 100% |
| Explicit review precision | 97.30% |
| Unsafe validated / unsupported accepted critical values | 0 / 0 |

The separately proposed partial-recovery contract cleared all 13 reported frozen thresholds in this mixed sensitivity analysis; original strict v4.2 still failed five gates. A fresh full 100-document constrained run was not authorized, nor was any sealed independent confirmation. The sensitivity results must never be marketed as fresh or independently verified accuracy.

### 8.7 Model and release decisions

- `TRAINING_COMPLETE_NO_ACCEPTABLE_CANDIDATE`: completed V2 training did not satisfy original model-only acceptance.
- `NO_GO_CONSTRAINED_DECODING_INSUFFICIENT`: grammar constraints corrected structure but not all semantic errors.
- `GO_FOR_OPERATOR_REVIEW_OF_HYBRID_PIPELINE`: CPU hybrid results justify provisional operator review, not operational release.
- `ORIGINAL_ASSIGNMENT_DEMO_READY_WITH_DOCUMENTED_GAPS`: locally executable synthetic engineering demonstration with known limitations.

Proposed operational targets include JSON ≥99%, schema ≥95%, strict field F1 ≥95%, evidence/monetary/date/identifier exact match ≥98%, explicit review recall ≥95%, precision ≥90%, and zero unsafe validations, unsupported accepted critical values or withheld model invocations. The independent protocol also proposes at least 85% validated-or-review coverage (102/120) and at least 41/43 explicit review detections. These are internal engineering gates, not clinical/regulatory certification. They remain unproven on the independent V2 confirmation cohort.

## 9. Implementation challenges and solutions

| Challenge / failure | Root cause or finding | Implemented response |
|---|---|---|
| PostgreSQL password authentication | Conflicting machine-level environment value | Corrected effective configuration and retested |
| SQL migration syntax | Console banners accidentally embedded in migration | Removed invalid text and reran scoped migration |
| Windows pytest access errors | Inaccessible temporary artifact directories | Scoped test discovery/temporary paths; skipped unsafe cleanup targets |
| STT place and specialty errors | Acoustic ambiguity and vocabulary mismatch | Catalogue normalization, confirmations and optional hints with measured tradeoffs |
| Real hospital data uncertainty | Incomplete rights and coverage evidence | Rights-gated preview; synthetic demo separated; no fabricated coverage |
| Rotated or sparse scanned documents | Orientation/segmentation failure | Deskew, orientation recovery and bounded OCR fallback |
| Memory spikes during QLoRA | Frozen tensor dtype conversion and broad upcasting | Selective casting, streaming records, chunked loss and staged resource checks |
| Interrupted local/cloud training | Resource or deadline constraints | Immutable checkpoint state and exact recovery |
| PEFT README resume failure | Manifest included unpublished optional generated file | Narrow optional-file compatibility and verified payload integrity |
| BF16 hash failure | Unsupported direct NumPy conversion | Dtype-safe tensor hashing |
| Bad JSON | Autoregressive schema violations | Tokenizer-aware constrained decoder and lossless known structural repair |
| Missing EOB rows | Semantic omission even with valid grammar | Labelled table candidate recovery, row/column/role evidence and complete revalidation |
| Silent OCR substitution | Source text itself contained incorrect identifier | Independent deskew pass and disagreement propagation; still cannot detect all shared errors |
| Financial reconciliation bypass | Truthiness of unresolved adjustment list | Status-aware v4.2 classification and passed/failed/not-evaluable separation |
| Streamlit legacy DB error | Index created before new columns | Idempotent versioned SQLite migration and backup |
| Hospital text search error | Unsupported `city_filter` argument | Shared signature correction without dropping required filters |
| Repeated Streamlit state and routing issues | Mixed widget submission paths and query composition | Separate event sources, shared dialogue, deduplication and corrected filter composition |
| Missing spoken reply | Silent/low-volume audio and submission/TTS integration issues investigated | Explicit audio errors, isolated microphone path, fixture tests and manual verification; exact last hardware fix not recorded |
| Offline E5 cache issue | Test shell attempted network access | Pinned cached model and offline environment flags |
| Reproducibility of stripped ZIP | Required test fixtures initially excluded | Restored dependencies and verified exact final extracted archive |

## 10. Current limitations and prioritized improvement plan

### 10.1 Model and evidence limitations

| Limitation | Why it matters | Current mitigation | Proposed improvement / success criterion |
|---|---|---|---|
| Numeric hallucinations under OCR corruption | Model may output plausible but wrong money/lab values | Strict complete-token validation, NULL/unreadable and review | Add targeted hard negatives and source-image alignment; zero unsupported critical values on frozen fresh/independent tests |
| Missing table rows | Correct JSON can still omit payable items | Deterministic labelled table recovery | Layout-aware table parser or document model, row-count completeness and multi-page continuity; measure row recall and false association |
| Silent OCR character substitution | Incorrect OCR may look valid and pass text-only checks | Multi-pass disagreement, confidence and skew checks | Independent OCR engines or vision verification, calibrated field-level confidence; test shared-engine failure and silent substitutions |
| Insufficient strict acceptance | Rejected documents lose field-level utility under strict scoring | Separate partial review contract | Freeze both scoring policies; targeted training only on development errors; fresh matched evaluation with no threshold changes |
| Uncertainty detection gaps | High F1 may coexist with unsafe validation | Prescription and temporal rules; conservative review | Train explicit uncertainty classes, calibrate abstention and monitor review recall/precision plus coverage |
| Financial role ambiguity | Billed, claimed, approved and paid may be confused | Role-specific evidence, schema v3 and Decimal reconciliation | Expand adversarial multi-currency/adjustment fixtures; expert review of financial roles and reconciliation |
| Document and claim classification not fully evaluated as fine-tuned tasks | Assignment asks model-based prediction, while demo uses rules/evidence logic | Explicit method labeling | Train/evaluate a dedicated category head or constrained classification prompt using family-disjoint labelled records; report accuracy, macro F1 and confusion matrices |
| Synthetic-only training and evaluation | Template regularity can inflate scores; limited external validity | Family splits, varied layouts, OCR stress and sealed cohort | Governed, consented/de-identified real documents with independent qualified annotation; compare across sites and layouts |
| Independent V2 confirmation not executed | No reliable unseen operational performance estimate | Synthetic preview only; original failed gate preserved | Freeze complete pipeline, execute 120 eligible and 40 withheld controls once under an approved protocol; retain results even if negative |
| Local generation latency | Long outputs take tens of seconds or longer | 1.5B model, NF4 and resource monitoring | Profile model loading and token generation; optimize safe batching, cache and serving; verify quality parity |
| Grammar overhead | Constrained generation can reduce throughput | Real tokenizer index and measured masking | Optimize mask caching and allowed-token computation; reproduce 10-doc quality while reducing overhead |
| English-only validated scope | Arabic and mixed-language clinical/voice data may fail | Explicit scope and abstention | Build English/Arabic and bilingual labelled OCR and ASR benchmarks; evaluate each language before enabling |

Concrete residual examples (synthetic development identifiers):

- `v2v_medi_00261`: OCR `@.00` was generated as `229.00`; unsupported number rejected rather than accepted.
- `v2v_expl_00289`: `146.e@` became `146.00`; strict numeric validation rejected the incomplete evidence.
- `v2v_labo_00305`: `>= 6@` became `6`; comparator and corrupted token semantics cannot be inferred safely.
- `v2v_expl_00269`: model omitted two EOB rows and a readable reference. Hybrid recovery restored five observable money fields and the reference while keeping corrupted `SAR 211.0@` unreadable and the record under review.
- `v2v_expl_00259`: a not-found adjustment list bypassed the allowed split. After correction the applicable equation correctly failed (295.00 differs from 280.00 + 50.00).

These cases show why the appropriate next improvement is not simply a larger model. First improve input evidence, explicit role alignment, semantic completeness and uncertainty. Only then use a targeted dataset or larger model if a controlled experiment establishes that it solves the residual errors.

### 10.2 Application and operational limitations

| Limitation | Improvement |
|---|---|
| Fictional hospital data; coverage/rating not verified | Obtain licensed, current facility and insurer-network feeds with effective dates, plan-specific coverage and provider verification |
| Geographic coverage limited to Abu Dhabi, Al Ain and Madinat Zayed in the synthetic directory | Add verified regions and area aliases; maintain city/area scope and no-match behavior |
| Straight-line distance, area-reference uncertainty | User-consented GPS or licensed route distance; label origin and distance type clearly |
| Some spoken accents, short greetings and noise may fail | Add microphone calibration, signal diagnostics, diverse human speech and VAD tests; do not simply disable silence protection |
| Browser autoplay restrictions | Explicit playback and manual recording submission fallback; cross-browser acceptance tests |
| Semantic scores are not probabilities of eligibility | Preserve hard constraints and calibrate ranking on labelled search cases |
| SQLite claims demo rather than full PostgreSQL persistence | Implement reviewed migration/persistence against isolated PostgreSQL with proper roles, tenant isolation and transaction/audit tests |
| No production patient intake or authenticated multi-user release | Threat model, authenticated authorization, server-enforced access, encryption, retention policy, secure audit, parser sandbox and malware controls |
| No real clinical/payment authorization | Qualified clinical/financial review, accountable workflow, legal and regulatory review before any real use |
| Private adapter access and external setup dependencies | Supply verified inference adapter separately; reproducible setup with pinned artifacts and clean-environment verification |
| Historical artifact gaps after cleanup | Recover missing historical scratch artifacts from verified archives if available; preserve documented discrepancies |

### 10.3 Recommended order of future work

**Priority 0 — No paid training:** stabilize physical microphone/browser tests, preserve exact source documents, verify adapter access, reproduce local demo and report individual skipped-test reasons. Improve evidence/role checks using CPU-only regression and synthetic fixtures. Do not reopen sealed data.

**Priority 1 — Scientific evaluation:** pre-register fresh 100-document constrained evaluation and compare matched strict versus partial scoring; evaluate classification separately. Freeze model, preprocessing and policy before independent evaluation. Use an independent evaluator for reference adjudication. Any paid evaluation requires separate authorization; it is not required for the current demo submission.

**Priority 2 — Targeted model improvement:** build V3 hard-negative examples for malformed monetary tokens, row omission, ambiguity and exact claim-type classification, with retention examples and source-grounded labels. Compare against V2 on the same fixed development cohort. Test larger or multimodal models only where evidence justifies the extra compute; keep strict gates unchanged.

**Priority 3 — Production engineering:** governed datasets, live network evidence, secure persistence, clinical/financial oversight, deployment, monitoring and independent operational validation. These are future work, not delivered features.

## 11. Project structure and important files

The following is a functional map, not an exhaustive filesystem inventory. It preserves actual source and data paths; do not rename modules to match an illustrative tree.

```text
AI_HOSPITAL_PROJECT/
├── app/
│   ├── streamlit_app.py                 # Three-tab HospFinder AI interface
│   ├── mvp_app.py                       # FastAPI engineering MVP
│   ├── mvp_static/index.html            # Alternative HTML interface
│   ├── database/                       # Connection factories and DB boundary
│   ├── schemas/
│   │   ├── structured_claims.py
│   │   └── claims_json_schemas/v1_0_0/
│   └── services/
│       ├── voice/stt.py
│       ├── voice/tts.py
│       ├── hospital_finder/mvp_rag_voice_service.py
│       └── claim_intelligence/
│           ├── mvp_pipeline.py
│           ├── mvp_claims_db.py
│           ├── mvp_chatbot.py
│           ├── local_v2_step250_worker.py
│           ├── document_text.py
│           ├── image_preprocess.py
│           ├── ocr_agreement.py
│           ├── structured_validation.py
│           ├── structured_evaluation.py
│           ├── hybrid_financial_phase9_4r.py
│           └── qlora_training/
├── migrations/                          # Versioned PostgreSQL migrations
├── scripts/                             # Setup, training, evaluation, launch
├── tests/                               # Regression, safety and integration
├── data/
│   ├── synthetic/                       # Permitted synthetic fixtures and manifests
│   ├── evaluation/
│   └── models/
│       ├── base/Qwen2.5-1.5B-Instruct/
│       └── claims_qlora/v2_step250_frozen/
├── artifacts/                           # Essential evaluation and replay evidence
│   └── huggingface/                     # Active local STT/E5 cache; not bundled
├── logs/mvp_synthetic_claims/            # Local SQLite v3, excluded from release
├── transcripts/                         # Local UTF-8 voice transcripts
├── submission_assets/
│   ├── synthetic_documents/
│   ├── audio_fixtures/
│   └── transcript_examples/
├── docs/                                # Technical and reproducibility documentation
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Historical artifacts and source files can be referenced dynamically by evaluation scripts or UI pages. Do not delete phase-specific modules because they appear old. The final archive deliberately excludes virtual environments, model caches, local secrets, unnecessary optimizer checkpoints, private confirmation data and runtime backups. The full local tree retains active model weights and the two working virtual environments. A historical report archive was created outside the project during cleanup.

### Database boundaries

| Store | Purpose | Rules |
|---|---|---|
| `hospital_ai_test` | Synthetic hospital retrieval | Final voice/text queries target this isolated synthetic database |
| `hospital_ai` | Original PostgreSQL foundation | Do not overwrite during demonstration setup |
| `hospital_ai_real_preview` | Earlier rights-gated real-directory research | Internal preview only; not used as a verified live insurance network |
| `hospital_ai_claims_preview` | Earlier restricted claims persistence foundation | Not the final MVP claims database; no real patient intake |
| `logs/mvp_synthetic_claims/synthetic_claims_mvp.db` | Final local synthetic claims records and audit events | SQLite schema v3; preserve migrations and human review history |

The SQLite `claims_records`, `human_review_audit_log` and `processing_audit_log` tables support synthetic demonstration storage. Schema v2 added `claim_type`, `claim_type_status`, `claim_type_method`, `diagnosis`, `procedure_text`, `claim_amount`, `claim_amount_currency`, `admission_date` and `required_fields_json`. Schema v3 corrected amount-role semantics. Initialization must apply column migrations before dependent indexes and maintain versioned, idempotent behavior. Local databases must never be replaced solely to fix a schema mismatch.

## 12. Installation and reproducibility

### 12.1 Prerequisites

- Windows 11 and Python 3.11.9 for the verified local workflow.
- A compatible NVIDIA GPU/CUDA runtime for the demonstrated live 4-bit Qwen inference. The original machine used RTX 3070 Ti Laptop 8 GB VRAM and 16 GB system RAM. CPU inference is not asserted to match the verified local GPU path.
- PostgreSQL with pgvector and PostGIS installed and enabled in the isolated synthetic database.
- Tesseract OCR with English language data. The original verified installation used Tesseract 5.5.3 and also installed Arabic/OSD data; only English OCR is validated.
- Browser microphone permission, working audio input and speaker output. Windows SAPI is the verified offline TTS backend.
- Sufficient disk space for public pretrained models, the trained adapter, dependencies and synthetic data. The small release ZIP is not a self-contained model or runtime installer.
- Access to the frozen adapter, supplied separately or through authorized Hugging Face access. Do not share an access token.

For a new installation of the current project, follow the setup guide (`docs/SETUP_AND_REPRODUCIBILITY.md`). The root `requirements.txt` in the source project is the single Python dependency file. It includes historical pin profiles and the frozen training lock. Choose the matching PyTorch wheel source before installing. The original machine already has two working environments. Do not recreate or delete them as a routine troubleshooting step.

Example fresh environment creation, only if Python 3.11 is already installed and the environment does not exist:

```powershell
py -3.11 -m venv venv
py -3.11 -m venv .venv-training
```

Install packages from `requirements.txt` using the setup guide. Configure the application's environment from `.env.example` using local credentials; do not commit or distribute `.env`. Use the dedicated synthetic database, and do not point setup scripts at a protected or production database. Apply migrations, synthetic ingestion and embedding generation only on a newly designated isolated test database according to the guide. The cleanup report explicitly recorded the following embedding command, after the model cache and synthetic database have been provisioned:

```powershell
.\venv\Scripts\python.exe scripts/generate_hospital_embeddings.py --test-database hospital_ai_test --cache-dir artifacts/huggingface --local-files-only --commit
```

This is a write operation: use it only for a newly provisioned or explicitly authorized synthetic test database. The working local demo already has embeddings; it does not require reseeding on every launch.

### 12.2 Model artifacts and cache

The release contains retrieval instructions rather than all weight files. Verify the pinned public model revisions and retrieve them using the setup guide. The report records the following base and cache setup commands; run them only if those artifacts are absent and network access is permitted. This does not launch a paid GPU Job.

```powershell
.\.venv-training\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306', local_dir='data/models/base/Qwen2.5-1.5B-Instruct')"
.\venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-small', revision='536b0662742c02347bc0e980a01041f333bce120', cache_dir='artifacts/huggingface'); snapshot_download('intfloat/multilingual-e5-base', revision='d13f1b27baf31030b7fd040960d60d909913633f', cache_dir='artifacts/huggingface')"
```

If supplied with `V2_STEP250_FROZEN_ADAPTER.zip`, inspect the archive and place `adapter_model.safetensors`, `adapter_config.json` and the required inference metadata in `data/models/claims_qlora/v2_step250_frozen/` as documented. Avoid creating an extra nested directory. If retrieving from the private repository instead, use your own authorized access and fetch only the required inference files at the pinned revision. Never fetch optimizer state or other large historical checkpoints just to run the demo. Verify the expected adapter SHA-256:

```powershell
Get-FileHash .\data\models\claims_qlora\v2_step250_frozen\adapter_model.safetensors -Algorithm SHA256
```

Expected: `20d8ca770b1715a90f51236d372d346ef2bc21b441c602e8bef28e5ab770cad3`.

### 12.3 Launch the final local application

Run from the configured project root, once dependencies, database and models are available. These startup commands were reported verified after cleanup.

```powershell
# Optional checks of the existing environments
.\venv\Scripts\python.exe --version
.\.venv-training\Scripts\python.exe --version
.\venv\Scripts\python.exe -m pip check
.\.venv-training\Scripts\python.exe -m pip check

# Use the verified local model caches once populated
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

# Primary assignment interface
.\venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false --server.port 8501
```

Open <http://127.0.0.1:8501>. Keep the terminal running. The application is bound to localhost; do not expose the engineering preview to the public internet. FastAPI is an alternative interface and does not need to run separately for the direct Streamlit demonstration.

```powershell
# Alternative FastAPI + HTML interface with isolated synthetic seeding
.\venv\Scripts\python.exe scripts/run_mvp_app.py --host 127.0.0.1 --seed-demo diag10 --port 8000

# Restart without requesting demo seeding
.\venv\Scripts\python.exe scripts/run_mvp_app.py --host 127.0.0.1 --seed-demo none --port 8000
```

Open <http://127.0.0.1:8000>. The `diag10` mode seeds authentic synthetic recorded predictions, not new live model inference. Use `none` to avoid seeding when preserving an existing demo database.

### 12.4 Troubleshooting

| Symptom | Action |
|---|---|
| `No audible speech signal was found` | Play the recorded audio; check Windows Sound settings, correct input device, input volume, desktop app permission and browser microphone permission. Test Windows Sound Recorder and the known WAV fixture. If audio is clearly audible but still rejected, inspect decoding/RMS/VAD thresholds. Do not globally disable silence checks. |
| Recording produces no turn | Stop recording, check the input-source/action state, use the available explicit submit control if provided, test uploaded WAV and inspect terminal logs. Do not assume the backend is broken if typed input works. |
| No spoken response | Enable TTS checkbox, check WAV generation and manually press Play if autoplay is blocked. |
| E5 model loading ConnectionError | Ensure the pinned cache exists; set offline flags after downloading the required artifacts. Verify cache path and actual database separately. |
| `no such column: claim_type` | Run the current versioned migration through the application; verify schema version and backup. Do not delete SQLite or manually copy unrelated financial amounts. |
| Python interpreter not found in agent shell | Check the actual PowerShell environment and access to the installed Python 3.11 path; do not recreate working virtual environments unnecessarily. |
| Permission denied in historical test folders | Use scoped test paths and dedicated temporary directories; avoid broad ACL changes. |
| Missing adapter or incompatible GPU | Follow setup guide and verify model identity. Report live mode unavailable; only use authentic recorded output when input identity matches. |
| No hospital results | Check the synthetic location, specialty and plan. The directory does not cover every UAE city. Never manufacture an eligible result. |
| Architecture diagram appears as source text | Open the architecture document (`docs/ARCHITECTURE.md`) in a Markdown viewer with Mermaid support. |

## 13. Demonstration walkthrough and application evidence

The current HospFinder AI Streamlit interface has three tabs: **AI Voice Bot**, **Hospital Text Search**, and **Medical Claims Intelligence**. The following workflow demonstrates the assignment without using real personal or medical records.

### AI Voice Bot

Enable spoken response and record an English query. Stop recording and use the current microphone submission workflow (automatic on recording completion in the reported final code; follow the displayed control if a manual action is available). The system should display the actual transcript and downloadable UTF-8 file, preserve dialogue, generate a grounded answer and provide a WAV player. The operator has confirmed the bot works; the exact final individual speaker and full browser test results should be captured in the checklist rather than invented.

Example conversation:

| User | Expected behavior |
|---|---|
| Hi, how are you doing? | Friendly scope-aware greeting; no unnecessary vector query |
| Find the nearest hospital. | Ask for city/area or appropriate location |
| Al Khalidiyah, Abu Dhabi. | Search the requested area |
| I need cardiology. | Retain location, refine specialty |
| Crescent Horizon Platinum Health. | Retain location and specialty, apply insurance provider/plan |
| Thank you. | Polite response |

The typed operator test reported three exact-area hospitals, two cardiology hospitals, then one matching hospital after applying the selected plan. The final synthetic example was Al Khalidiyah Palm Hospital, area-reference distance 9.64 km, vector cosine 0.8097. These are fictional fixture outputs, not real facility facts. Use supplied coordinates only if enabled and valid; the reported typed trace used area-reference distance and explicitly indicated no user coordinates.

Known audio fixture: `submission_assets/audio_fixtures/query_cardiology_crescent_horizon_abu_dhabi.wav`. Upload it if microphone hardware is unavailable, and label the demonstration as an audio-file test rather than a physical microphone test.

### Hospital Text Search

Test a typed area/city search, specialty filter, insurance filter and coordinate-based distance. Show the actual vector retrieval trace, applied constraints, cosine scores and geographical origin. Also demonstrate an out-of-coverage city or missing location and explain the no-match/clarification behavior.

### Medical Claims Intelligence

Under **Upload Document or load synthetic fixture**, confirm the synthetic-document attestation. Upload the [outpatient claim form](submission_assets/synthetic_documents/synthetic_outpatient_claim_form.png), or select the built-in fixture `syn_demo_outpatient_claim_form_1450`. Enable live GPU inference for a fresh extraction. Compare **Claim Amount** against the form?s **Requested Reimbursement: USD 1450.00** line. The dental invoice records USD 620 billed and paid, so its claim amount can correctly show `not_found`.

The summary displays the extracted fields, extraction mode, and review status. Detailed GPU telemetry, financial validation JSON, recovery provenance, raw evidence, and payloads are hidden from the claims view. If the result was saved, compare it with the original document, enter a reviewer ID and notes, then record approval or rejection. Only a result that passed validation and received human approval is eligible for trusted payment totals.

To show a repeatable example, select a document under **Replay Frozen V2 Step 250 Development Corpus (Recorded or Live GPU)**. With live GPU replay unchecked, replay uses a saved prediction and repeats validation.

### Supporting assignment evidence

The optional FastAPI interface provides the read-only claims query workflow, including outpatient counts and claim-amount thresholds. The architecture diagrams (`docs/ARCHITECTURE.md`) and model evaluation (`docs/FINAL_PROJECT_REPORT.md`) are presented in the documentation. The earlier six-section Streamlit interface is part of the historical submission record.

### Screenshot and video evidence

Capture actual final application screenshots during the post-cleanup walkthrough. Suggested evidence filenames (not bundled or claimed to exist):

| Suggested screenshot | Evidence |
|---|---|
| `01_voice_transcription.png` | Physical recording, actual transcription and transcript download |
| `02_voice_response.png` | Grounded reply and playable TTS |
| `03_hospital_rag_trace.png` | SQL constraints, vector scores, distances and synthetic warning |
| `04_live_claim_extraction.png` | Live GPU inference and source-supported structured output |
| `05_claim_review.png` | Saved synthetic claim and recorded human decision |

Record the three-tab workflow with synthetic inputs. Use the report for architecture, model evaluation, and the original assignment evidence.

## 14. Testing, cleanup and submission integrity

### 14.1 Verification history

Two focused Streamlit regression tests passed after the branding and claims-summary updates. The deployment also rendered its three tabs and responded to a typed greeting. These checks are separate from the historical suite totals below.

| Milestone | Reported verification | Interpretation |
|---|---|---|
| Phase 7 developer validation | 262 passed, 1 skipped | Historical voice/retrieval regression |
| Phase 7C.3 | 428 passed, 2 expected skips | Historical real-preview regression |
| Phase 8.4 | 574 passed, 2 skips, 6 deselected | Historical document-classifier regression |
| Phase 8.5 | 609 passed, 2 skips, 6 deselected | Historical schema/validation regression |
| Phase 9.3A | 714 application passed, 2 skipped, 6 deselected; separate 42 training unit tests | Historical suites, potentially overlapping |
| Phase 9.4Q | 239 offline tests passed | Constrained-decoder and diagnostic readiness |
| Phase 9.4R | 369 passed, 1 skipped | Hybrid recovery regression |
| Assignment integration | 376 passed, 1 skipped | Historical integrated suite |
| SQLite migration and AppTest | 380 passed, 1 skipped | Included four new migration/UI tests |
| Later microphone integration | 7 targeted tests passed | Recorder widget event test and related fixes; not full physical speaker proof |
| Final cleanup local selected suite | 195 passed, 19 skipped, 0 failed | Latest scoped verification |
| Exact extracted final ZIP | 195 passed, 19 skipped, 0 failed | Latest packaging verification |

Do not add these counts together or infer that the 195-test suite replaced all historical suites. The final tests use offline flags and read-only database conditions; the complete per-test skip reasons are not reproduced in the available summary and should be consulted in the cleanup manifest/log. Some write-sensitive integration tests are opt-in. Keep sealed confirmation data outside routine tests.

A targeted local verification command using the known tests is:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:PGOPTIONS = "-c default_transaction_read_only=on"
.\venv\Scripts\python.exe -m pytest -p no:cacheprovider -q tests/claims/test_mvp_integration_e2e.py tests/claims/test_mvp_schema_migration_and_streamlit.py
```

This is a targeted test command, not a reproduction claim for the entire 195-test selection. Inspect the tests' fixtures before execution. Use only disposable SQLite test databases and permitted read-only synthetic PostgreSQL paths. Remove the temporary `PGOPTIONS` environment override after testing if normal local workflows need writes; do not relax protected database safeguards.

```powershell
Remove-Item Env:PGOPTIONS -ErrorAction SilentlyContinue
```

Programmatic testing cannot establish physical speaker audibility. An HTTP 200 response also does not establish successful script execution. Earlier startup checks missed schema and interactive widget errors; later AppTest, service-level fixtures and actual operator testing closed those gaps to the extent documented. Final manual walkthrough remains the strongest demonstration of user-facing readiness.

### 14.2 Cleanup and integrity report

The cleanup inventory reported approximately 154.34 GB of logical file size before cleanup, including large temporary artifacts, and 478 inaccessible paths. It removed 157,340 verified disposable files, archived 78 and reported approximately 137.7 GB recovered. The active SQLite v3 checksum and integrity were preserved, along with both virtual environments, all active models and Git history. The inventory skipped inaccessible files rather than taking broad ownership of directories. These size figures are reported measurements, not a new filesystem audit.

Phase 9.4R originally verified 21/21 protected hashes. The final cleanup reported 17 matched at original paths; four historical scratch paths already absent, one of those having a verified byte-identical active replay copy. The remaining absences must stay documented, not silently declared a full 21/21 match. Sealed confirmation contents remained unopened during final cleanup. An earlier historical test-hash access incident is documented in the research history; it does not constitute a completed independent evaluation.

| Final release artifact | Value |
|---|---|
| Filename | `../submission_packages/AI_HOSPITAL_PROJECT_FINAL.zip` |
| Size | 21,419,028 bytes (20.43 MiB) |
| File count | 1,043 |
| SHA-256 | `81b56ef912a0d9fe99f3fc56163f6956160e284362114d329a9fc12fe0c59634` |
| ZIP checks | Integrity, required-file checks and credential scan passed in reported cleanup |
| Final adapter | `V2_STEP250_FROZEN_ADAPTER.zip` supplied separately if permitted; verify actual contents and checksum |

```powershell
Get-FileHash ..\submission_packages\AI_HOSPITAL_PROJECT_FINAL.zip -Algorithm SHA256
```

The checksum identifies the archive produced by the recorded cleanup. **Replacing the README inside that ZIP changes the archive checksum.** The archive is the frozen release. This README reflects later working-tree documentation and UI changes. To submit an updated ZIP, build a separate archive and record its own verification and checksum.

## 15. Documentation and evidence index

The original project contains the following evidence and reproducibility documents. Use the local working tree or historical archive when a detailed phase artifact is not included in the compact release. This index references reported paths; not every historical artifact is asserted present in the final ZIP.

| Reference | Purpose |
|---|---|
| `docs/ARCHITECTURE.md` | Implemented system architecture |
| Phase 7 (`docs/phase7.md`) | Voice, hospital retrieval, geography and release evidence |
| Phase 8 (`docs/phase8.md`) | Claims ingestion, OCR, classification, schemas and datasets |
| Phase 9 (`docs/phase9.md`) | Training, evaluation contracts, diagnostics and validation research |
| `docs/ORIGINAL_ASSIGNMENT_COMPLIANCE.md` | Assignment traceability and remaining gaps |
| `docs/FINAL_PROJECT_REPORT.md` | Existing project report |
| `docs/MODEL_CARD.md` | Model identity, scope and limitations |
| `docs/DATASET_CARD.md` | Synthetic dataset lineage and partitioning |
| `docs/SETUP_AND_REPRODUCIBILITY.md` | Authoritative installation and configuration steps |
| `docs/LIMITATIONS_AND_FUTURE_WORK.md` | Documented future work |
| `docs/DEMO_WALKTHROUGH.md` | Actual application controls and fixtures |
| `docs/FINAL_SUBMISSION_CHECKLIST.md` | Manual and automated acceptance |
| `docs/FINAL_CLEANUP_REPORT.md` | Historical frozen archive cleanup and verification |
| `artifacts/final_assignment_compliance.json` | Assignment status metadata |
| `artifacts/final_mvp_submission_manifest.json` | Historical MVP packaging evidence |
| `artifacts/final_cleanup_manifest.json` | Final cleanup metadata |
| `artifacts/final_cleanup_inventory.json.gz` | Inventory and deletion/archive ledger |
| `data/reports/phase6_hospital_search_evaluation_20261125T081535223864Z.json` | Historical Phase 6 retrieval report |
| `data/reports/phase7_voice_evaluation_20261125T082241585784Z.json` | Fixed human-audio benchmark report |
| `artifacts/phase8_4_classification_evaluation.json` | Document classifier evaluation |
| `artifacts/phase8_4_confusion_matrix.json` | Classifier confusion matrix |
| `artifacts/phase9_3_validation_evaluation.json` | V1 validation metrics |
| `artifacts/phase9_4o_fresh_eval_final_report.json` | Fresh 100-document development inference |
| `artifacts/phase9_4o_fresh_eval_results/predictions.jsonl` | Cached authentic unconstrained replay source |
| `artifacts/mvp_demo_cache/step250_constrained_diag10_predictions.jsonl` | Cached authentic constrained diagnostic source |
| `artifacts/phase9_4q_matched_diagnostic_comparison.json` | Matched four-arm diagnostic |
| `artifacts/phase9_4r_matched_cpu_replay.json` | Six-arm fixed-weight comparison |
| `artifacts/phase9_4r_acceptance_contract_proposal.json` | Separate partial-recovery proposal |
| `artifacts/phase9_4r_protected_artifact_integrity.json` | Historical 21-hash audit |

This extended README was compiled from the project's supplied assignment, development logs and reported phase outcomes, including the November 25 voice evaluation, November 28 OCR/classification/schema reports, November 29–30 local training and independent evaluation outputs, December 1–3 V2 research reports, December 3 assignment compliance, interactive troubleshooting and final cleanup report. Early phase labels/subphases for which complete implementation reports were not supplied are identified as such in Section 5. The original roadmap document is a planning source, not proof of execution. No new source-code audit, live database query, model generation or training was performed while compiling this file.

## 16. Final delivery checklist

- [ ] Confirm final post-cleanup physical microphone input, actual transcript download and audible TTS.
- [ ] Demonstrate typed and spoken multi-turn hospital search with location, specialty and insurance retained.
- [ ] Demonstrate live local inference on synthetic documents and use the optional FastAPI interface for the original claims queries.
- [ ] Inspect diagrams and model evaluation labels; include actual screenshots or video.
- [ ] Confirm custom adapter access and hash; include the separate inference adapter ZIP if allowed.
- [ ] Preserve documented model/classification gaps, original strict failure and unexecuted independent confirmation.
- [ ] Verify updated project ZIP integrity, required files, credential scan and checksum after replacing any documentation.
- [ ] Confirm no unnecessary credentials, real patient information, sealed evaluation data or optimizer checkpoints are distributed.
- [ ] Submit source archive, adapter or authorized access, report and optional demonstration video in accordance with evaluator instructions.

## 17. Conclusion

The project demonstrates an end-to-end, resource-conscious AI engineering workflow: English speech recognition, multi-turn hospital discovery, geospatial and vector retrieval, medical document parsing, domain-specific QLoRA training, resilient checkpointing, constrained generation, hybrid evidence recovery and controlled claims analytics. The final local application is functional as a synthetic engineering demonstration and requires no additional paid compute to run with the existing setup.

The research established meaningful improvements in structured extraction, but also showed the limits of text-only models on corrupted OCR, missing financial rows and uncertainty classification. The correct engineering response is to retain raw evidence, abstain when necessary, isolate provisional data, report failed gates and prioritize further validation before any real deployment. The strongest development results belong to a separate hybrid review-aware policy; they do not establish independent model or clinical acceptance.

**Final scope:** synthetic engineering demonstration with documented gaps; not a production healthcare system.
