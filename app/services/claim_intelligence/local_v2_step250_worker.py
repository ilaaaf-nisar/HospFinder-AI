"""Bounded Local Live Inference Worker for Frozen V2 Step 250 (Qwen2.5-1.5B-Instruct + NF4 + PEFT + Constrained JSON).

Executed under `.venv-training/Scripts/python.exe` (which provides torch cu128, bitsandbytes, peft, transformers).
STRICT SAFETY INVARIANTS:
  - Inference-only: zero optimizer, zero gradients, zero backward pass, zero weight updates.
  - Verifies base model file size (3,087,467,144 bytes) and Step 250 adapter SHA-256 (20d8ca77...) before loading.
  - Verifies weight fingerprints before and after inference (`weights_unchanged == True`).
  - Reuses existing ArmCConstrainedJsonLogitsProcessor (`claims-armc-constrained-v1.0.0`).
"""
from __future__ import annotations

from hashlib import file_digest, sha256
import os
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BASE_MODEL_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
BASE_MODEL_DIR = Path(os.getenv("AI_HOSPITAL_QWEN_DIR", str(REPO_ROOT / "models/qwen")))
EXPECTED_BASE_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
EXPECTED_BASE_SAFETENSORS_BYTES = 3_087_467_144

ADAPTER_REPO = "Ilaaaf/ai-hospital-claims-qlora-v2-train"
ADAPTER_REVISION = "dba76da63bdf4a98a877a856717661346bcbc644"
ADAPTER_DIR = Path(os.getenv("AI_HOSPITAL_ADAPTER_DIR", str(REPO_ROOT / "models/step250")))
EXPECTED_ADAPTER_SHA256 = "20d8ca770b1715a90f51236d372d346ef2bc21b441c602e8bef28e5ab770cad3"


def verify_local_model_assets() -> dict[str, Any]:
    base_sf = BASE_MODEL_DIR / "model.safetensors"
    adapter_sf = ADAPTER_DIR / "adapter_model.safetensors"
    adapter_cfg = ADAPTER_DIR / "adapter_config.json"

    base_ok = base_sf.is_file() and base_sf.stat().st_size == EXPECTED_BASE_SAFETENSORS_BYTES
    if base_ok:
        with base_sf.open("rb") as weights:
            base_ok = file_digest(weights, "sha256").hexdigest() == EXPECTED_BASE_SHA256
    adapter_sha = sha256(adapter_sf.read_bytes()).hexdigest() if adapter_sf.is_file() else None
    adapter_ok = adapter_cfg.is_file() and adapter_sha == EXPECTED_ADAPTER_SHA256
    return {
        "base_model_repo": BASE_MODEL_REPO,
        "base_model_revision": BASE_MODEL_REVISION,
        "base_model_dir": str(BASE_MODEL_DIR),
        "base_model_bytes": base_sf.stat().st_size if base_sf.is_file() else 0,
        "base_model_verified": base_ok,
        "adapter_repo": ADAPTER_REPO,
        "adapter_revision": ADAPTER_REVISION,
        "adapter_dir": str(ADAPTER_DIR),
        "adapter_safetensors_sha256": adapter_sha,
        "adapter_verified": adapter_ok,
        "ready_for_local_inference": base_ok and adapter_ok,
    }


def run_batch_live_inference(
    requests: list[dict[str, Any]],
    *,
    max_new_tokens: int = 768,
    constrained: bool = True,
) -> dict[str, Any]:
    """Load frozen Qwen2.5-1.5B-Instruct (NF4) + Step 250 adapter once and run inference over `requests`."""
    assets = verify_local_model_assets()
    if not assets["ready_for_local_inference"]:
        raise RuntimeError(f"Local frozen model assets failed verification: {assets}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig, LogitsProcessorList

    from app.services.claim_intelligence.phase9_4d.constrained_decoding import (
        ArmCConstrainedJsonLogitsProcessor,
        get_vocab_constraint_index,
    )
    from app.services.claim_intelligence.deployment_inference import (
        build_clean_greedy_generation_config,
        compute_model_weight_fingerprints,
        freeze_model_for_inference_only,
        generate_with_mixed_precision_alignment,
    )

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with native BF16 support is required for live NF4 claims inference.")

    t_load0 = perf_counter()
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_DIR),
        local_files_only=True,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR), is_trainable=False)
    freeze_model_for_inference_only(model)
    before_fp = compute_model_weight_fingerprints(model)
    if before_fp["any_parameter_requires_grad"]:
        raise RuntimeError("Inference-only invariant violated: trainable parameters found.")

    vocab_index = get_vocab_constraint_index(tokenizer) if constrained else None
    load_seconds = round(perf_counter() - t_load0, 3)

    gen_cfg, _ = build_clean_greedy_generation_config(
        tokenizer,
        max_new_tokens=max_new_tokens,
        repetition_penalty=1.1,
    )

    device = next(model.parameters()).device
    results: list[dict[str, Any]] = []

    for req in requests:
        messages = req["messages"]
        category = str(req["category"])
        allowed_eids = [str(e) for e in (req.get("allowed_evidence_ids") or [])]

        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
        prompt_len = int(encoded["input_ids"].shape[-1])

        proc = None
        logits_processors = None
        if constrained:
            proc = ArmCConstrainedJsonLogitsProcessor(
                tokenizer=tokenizer,
                category=category,
                prompt_length=prompt_len,
                allowed_evidence_ids=allowed_eids,
                vocab_index=vocab_index,
            )
            logits_processors = LogitsProcessorList([proc])

        t0 = perf_counter()
        with torch.inference_mode():
            out_ids = generate_with_mixed_precision_alignment(
                model,
                encoded,
                gen_cfg,
                autocast_dtype=torch.bfloat16,
                logits_processor=logits_processors,
            )
        elapsed = perf_counter() - t0
        gen_ids = out_ids[0][prompt_len:]
        decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
        n_tok = int(gen_ids.shape[-1])

        results.append(
            {
                "request_id": req.get("request_id"),
                "category": category,
                "raw_prediction": decoded,
                "prompt_tokens": prompt_len,
                "generated_tokens": n_tok,
                "generation_seconds": round(elapsed, 3),
                "tokens_per_second": round(n_tok / elapsed, 2) if elapsed > 0 else 0.0,
                "constrained_decoding_enabled": constrained,
                "decoder_telemetry": proc.telemetry() if proc is not None else None,
            }
        )

    after_fp = compute_model_weight_fingerprints(model)
    weights_unchanged = (
        before_fp["base_aggregate_sha256"] == after_fp["base_aggregate_sha256"]
        and before_fp["adapter_aggregate_sha256"] == after_fp["adapter_aggregate_sha256"]
        and not after_fp["any_parameter_requires_grad"]
    )
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    total_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)

    return {
        "inference_mode": "live_v2_step250_local_gpu",
        "is_live_gpu_inference": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "total_vram_gb": total_vram_gb,
        "peak_vram_allocated_mb": peak_vram_mb,
        "model_load_seconds": load_seconds,
        "quantization": "4bit_nf4_double_quant_bf16_compute",
        "weights_unchanged": weights_unchanged,
        "assets": assets,
        "results": results,
    }


def main() -> int:
    payload = json.loads(sys.stdin.read())
    requests = payload.get("requests") or []
    max_new_tokens = int(payload.get("max_new_tokens", 768))
    constrained = bool(payload.get("constrained", True))
    out = run_batch_live_inference(requests, max_new_tokens=max_new_tokens, constrained=constrained)
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
