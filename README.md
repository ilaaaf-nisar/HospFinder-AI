---
title: HospFinder AI
sdk: docker
app_port: 7860
---

# HospFinder AI

Hospital Finder & Medical Claims Intelligence

Use AI Voice Bot or Hospital Text Search to search a fictional UAE hospital network. Medical Claims Intelligence reads synthetic documents and records provisional extraction and review results. Use synthetic documents only. This app provides a demonstration of retrieval and document review and does not make clinical, coverage, or payment decisions.

## Project report

[Submission README](README_SUBMISSION.md) covers the original assignment, evaluation results, and demonstration walkthrough. [Deployment readiness](DEPLOYMENT_READINESS.md) records verification and hosting requirements.

[HospFinder AI Project Report](HospFinder_AI_Project_Report.docx) covers architecture, NLP and RAG, entity extraction examples, limitations, and enhancements. It describes the full project, including the curated directory and optional local Qwen. This deployment uses the fictional UAE hospital network and synthetic claims workflows.

## Start locally

Use Python 3.11. The deployable directory is independent of the assignment repository. From the deployment root, install the pinned runtime dependencies and populate the model paths below. The Windows verification reused the existing Windows environments.

```powershell
..\AI_HOSPITAL_PROJECT\venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 7860 --server.headless true --browser.gatherUsageStats false
```

```sh
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 7860 --server.headless true --browser.gatherUsageStats false
```

Open `http://127.0.0.1:7860`. Grant browser microphone permission to record. Stopping submits the recording. The upload workflow has a separate submit button, and processed speech can be downloaded as UTF-8 text. The server uses uploaded bytes and needs no microphone hardware.

## Configure runtime

Copy `.env.example` to a local `.env` or use environment variables. Never commit the actual values. Start from the deployment root so relative runtime paths resolve consistently.

| Variable | Configuration |
| --- | --- |
| `DB_HOST`, `DB_PORT`, `DB_SYNTHETIC_NAME`, `DB_USER`, `DB_PASSWORD` | Dedicated synthetic PostgreSQL database and read-only application role. |
| `DB_SSLMODE`, `PGSSLROOTCERT` | Use `verify-full` with the provider's verified CA for a remote connection. |
| `AI_HOSPITAL_HF_CACHE` | Local Hugging Face snapshot cache for E5 and Whisper. |
| `AI_HOSPITAL_QWEN_DIR`, `AI_HOSPITAL_ADAPTER_DIR` | Local read-only base and adapter directories for live claims. |
| `AI_HOSPITAL_CLAIMS_MODE` | `ocr` for CPU OCR and document inspection. `cuda` enables the live adapter option. |
| `AI_HOSPITAL_RETRIEVAL_DEVICE`, `AI_HOSPITAL_WHISPER_DEVICE` | Default `cpu`. Set individually to `cuda` on validated hosts. Whisper uses INT8 on CPU. |
| `AI_HOSPITAL_INFERENCE_PYTHON` | Optional absolute interpreter path. The worker uses the application interpreter by default. |
| `AI_HOSPITAL_TESSERACT`, `AI_HOSPITAL_ESPEAK_EXECUTABLE` | Optional absolute executable paths. Linux uses the tools on PATH by default. |
| `AI_HOSPITAL_STATE_DIR` | Writable deployment state directory. The application creates a schema-v3 SQLite file and audit history per browser session when the first document is saved. |

On Linux install `tesseract-ocr`, `tesseract-ocr-eng`, `tesseract-ocr-osd`, `espeak-ng`, and `libgomp1`. Tesseract handles scanned PDFs and images, and PyMuPDF handles native PDF text and page rendering. The validated OCR scope is English. Linux speech playback uses local eSpeak NG WAV synthesis. A Windows SAPI fallback remains available to local Windows users.

Install the matching PyTorch 2.9.1 CPU or CUDA 12.8 build from its official wheel index first, then run python -m pip install -r requirements.txt. The file includes the pinned adapter libraries and pytest. An OCR-only host still runs in OCR mode. A clean Linux wheel install remains a verification gate.

## Provision synthetic hospital retrieval

Create a new dedicated database such as `hospital_ai_deployment` with the `vector` and `postgis` extensions available. As its provisioning role, configure the `DB_*` values and use the local E5 cache before generating embeddings.

```sh
python -m scripts.validate_synthetic_dataset
python -m scripts.run_migrations --test-database hospital_ai_deployment
python -m scripts.ingest_synthetic_dataset --test-database hospital_ai_deployment --commit
python -m scripts.generate_hospital_embeddings --test-database hospital_ai_deployment --cache-dir models/huggingface --local-files-only --commit
```

The fixture loader uses natural-key upserts, and embedding generation reuses unchanged source hashes. Run these as operator provisioning steps. For serving, use a distinct role with CONNECT, schema USAGE, and SELECT on the required tables, with no write or DDL grants. Hospital retrieval explicitly opens a read-only transaction, applies structured eligibility filters, scores pinned E5 embeddings through pgvector, and ranks by PostGIS distance where applicable. The original database names are blocked by the deployment migration guard.

SQLite files are independent of hospital PostgreSQL. Session identifiers are server generated. Another browser session cannot browse saved claims through the app. Session files remain on the configured volume, but a new browser session does not recover a previous session's UI history. A future hosted service needs a retention policy and a verified durable storage strategy if audit data must survive restarts.

## Provision models offline

See `deployment_manifest.json` for targets, file names, exact revisions and SHA-256 values. Mount or copy approved model files into the configured locations before start. Leave `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` in serving environments. The private frozen adapter requires authorized access or delivery of the existing artifact outside the image. Configure any retrieval credential only in the approved future runtime or provisioning environment.

Whisper and E5 load lazily. The live claims model is loaded by a bounded subprocess on request, with inference serialized per application process. CPU mode has no live Qwen option. OCR-only output is explicitly labeled and never substituted with cached predictions.
