# Deployment readiness

This directory is the Phase 10.1 deployment derivative of AI Hospital. Its three tabs depend on directly audited runtime modules, a synthetic hospital seed, and small synthetic smoke fixtures. The machine-readable manifests list every retained file, the full directory tree, package totals, hardware configuration, external model files, and checksums.

## Platform and service requirements

- Linux target is x86-64 with Python 3.11, English Tesseract and eSpeak NG. Browser recording and playback require a secure browser context on a hosted instance. Streamlit's browser widget supplies audio bytes to the server.
- PostgreSQL needs pgvector and PostGIS in a dedicated synthetic database. Provision separately, serve with a read-only role, and verify TLS connectivity from the container. Hosting, network access and persistence remain future decisions. The database needs a reachable endpoint or an approved proxy compatible with the Space's outbound networking rules.
- CPU hosts support INT8 speech transcription, CPU E5 retrieval and OCR inspection. Qwen's LoRA can in principle be loaded unmerged over a full-precision base without editing the frozen weights. The shipped live pipeline uses CUDA 4-bit NF4 and BF16. CPU claims inference has no validated configuration. An FP32 trial would need roughly 6.2 GB just for the base weights, plus adapter, tokenizer, runtime and KV cache. Benchmark latency and peak memory before enabling it.
- For live claims, prefer an Ampere-or-newer NVIDIA GPU with native BF16 support, a matching CUDA 12.8 PyTorch stack and bitsandbytes. Keep Whisper and E5 on CPU initially to conserve VRAM. The GPU worker verifies base and adapter hashes, freezes all parameters, and checks weight fingerprints around inference.

## Future Docker Space configuration

Use Docker SDK, an unprivileged UID 1000 image user, and Streamlit on `0.0.0.0:7860`. Choose a Python 3.11 Linux base with a matching CUDA runtime if enabling live claims. Validate Linux dependency installation and CPU smoke tests before provisioning GPU hardware. Mount approved model assets as read-only runtime storage and put SQLite in a separately verified writable location. Run the Space directly or verify microphone permissions if it is embedded. Keep deployment private while testing session limits and persistence. [Docker Spaces documentation](https://huggingface.co/docs/hub/spaces-sdks-docker) · [Space configuration](https://huggingface.co/docs/hub/main/spaces-config-reference) · [Networking](https://huggingface.co/docs/hub/en/spaces-overview)

No Docker image or Space was created. No paid compute was used.

## Windows verification and file scope

The source inventory counted 86,446 readable files and 16,816,433,063 logical bytes. It skipped 117 inaccessible, sealed, or reparse paths. The frozen assignment ZIP contains 6 tabs. The working-tree entry point already had 3 tabs at the start of this phase. Both were preserved.

- **Claim** · Passed · {"inference_mode": "live_v2_step250_local_gpu", "schema": 3, "review": "validated", "evidence_entries": 12, "checks": 5, "human_review_persisted": true, "session_isolation": true}
- **Hospital** · Passed · {"database": "hospital_ai_test", "vector_query": true, "postgis_distance": true, "filters": {"speciality": "Cardiology", "provider": "Crescent Horizon Insurance", "city": "Abu Dhabi", "area": "Al Khalidiyah", "plan": "Crescent Horizon Platinum Health", "network": "Crescent Horizon Platinum Network", "requested_area": "Al Khalidiyah", "requested_city": "Abu Dhabi", "user_coordinates_supplied": true}, "turns": 3}
- **Seed** · Passed · {"fixture_validation": true, "original_database_provisioning_blocked": true}
- **Startup** · Passed · 200
- **Tabs** · Passed · ["AI Voice Assistant", "Hospital Finder", "Medical Claims Intelligence"]
- **Voice** · Passed · {"transcript": "Find the nearest hospital in Al-Qalidiya, Abu Dhabi.", "stt_device": "cpu", "tts_backend": "windows_sapi_offline"}

The checks used Windows and existing local assets. Physical microphone and speaker playback were outside the automated deployment verification. Linux execution, a clean Linux wheel installation, and provisioning an isolated new PostgreSQL database remain pre-container gates. See the manifest for the exact deployment file list, per-file hashes, and model file checksums.
