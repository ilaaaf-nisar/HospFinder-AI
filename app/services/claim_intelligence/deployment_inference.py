"""Inference-only helpers retained from the verified QLoRA implementation."""
from __future__ import annotations

from hashlib import sha256
from typing import Any
from app.schemas.document_extraction import ExtractionResult, OcrAgreementSummary, PageResult


def tensor_sha256(tensor: Any, *, chunk_elements: int = 4_194_304) -> str:
    """Compute a deterministic SHA-256 digest of a dense tensor's exact raw bytes without casting or mutation."""
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(tensor).__name__}")
    if tensor.is_meta:
        raise ValueError("Cannot hash a meta-device tensor (no backing storage).")
    if getattr(tensor, "is_nested", False):
        raise ValueError("Cannot hash a nested tensor layout.")
    if tensor.layout != torch.strided:
        raise ValueError(f"Unsupported tensor layout for raw-byte hashing: {tensor.layout}")
    if tensor.is_quantized:
        raise ValueError("Unsupported native PyTorch quantized tensor; hash int_repr() and scale/zero_point explicitly.")
    if chunk_elements <= 0:
        raise ValueError("chunk_elements must be positive")

    hasher = sha256()
    t_det = tensor.detach()
    numel = t_det.numel()
    if numel == 0:
        return hasher.hexdigest()

    # For small tensors or non-contiguous tensors that fit cleanly in one chunk, convert directly.
    if numel <= chunk_elements:
        t_cpu = t_det.to(device="cpu")
        if not t_cpu.is_contiguous():
            t_cpu = t_cpu.contiguous()
        raw_bytes = t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
        hasher.update(raw_bytes)
        return hasher.hexdigest()

    # Stream large tensors in bounded chunks without copying the entire tensor to CPU at once!
    # If contiguous on GPU/CPU, reshape(-1) is an O(1) view and slicing moves only one chunk (~8-16 MiB).
    if t_det.is_contiguous():
        flat = t_det.reshape(-1)
        for start in range(0, numel, chunk_elements):
            chunk = flat[start : start + chunk_elements].to(device="cpu").contiguous()
            hasher.update(chunk.view(torch.uint8).numpy().tobytes())
        return hasher.hexdigest()

    # Non-contiguous large tensor: iterate along outer dimension chunks so we stay bounded and never mutate input.
    if t_det.ndim == 0:
        t_cpu = t_det.to(device="cpu").contiguous()
        hasher.update(t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
        return hasher.hexdigest()

    row_elems = max(1, numel // max(1, t_det.shape[0]))
    rows_per_chunk = max(1, chunk_elements // row_elems)
    for r0 in range(0, t_det.shape[0], rows_per_chunk):
        sub = t_det[r0 : r0 + rows_per_chunk].to(device="cpu").contiguous()
        hasher.update(sub.reshape(-1).view(torch.uint8).numpy().tobytes())
    return hasher.hexdigest()

def build_clean_greedy_generation_config(
    tokenizer: Any,
    *,
    max_new_tokens: int = 1800,
    repetition_penalty: float = 1.1,
) -> tuple[Any, dict[str, Any]]:
    """Build an explicit greedy GenerationConfig without invalid sampling flags (temperature/top_p/top_k).

    Preserves the checkpoint's exact greedy behavior (do_sample=False, repetition_penalty=1.1) while
    eliminating Transformers' warning about ignored sampling flags from generation_config.json.
    """
    from transformers import GenerationConfig

    gen_cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=int(max_new_tokens),
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        repetition_penalty=float(repetition_penalty),
        temperature=None,
        top_p=None,
        top_k=None,
    )
    recorded = {
        "do_sample": False,
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "repetition_penalty": float(repetition_penalty),
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "rationale": (
            "Qwen2.5-1.5B-Instruct's shipped generation_config.json sets do_sample=true, temperature=0.7, "
            "top_p=0.8, top_k=20, repetition_penalty=1.1. Clearing temperature/top_p/top_k when do_sample=False "
            "removes Transformers' ignored-sampling-flag warnings without altering greedy decoding behavior."
        ),
    }
    return gen_cfg, recorded

def generate_with_mixed_precision_alignment(
    model: Any,
    inputs: dict[str, Any],
    generation_config: Any,
    *,
    autocast_dtype: Any | None = None,
    logits_processor: Any | None = None,
) -> Any:
    """Safely invoke model.generate() for surgically prepared k-bit QLoRA models without weight mutation.

    Root cause addressed (Phase 9.3A):
      prepare_kbit_model_low_memory() upcasts small normalization layers (including final RMSNorm) to FP32
      while preserving tied embed_tokens/lm_head in native BF16. Under CUDA BF16 autocast, F.linear aligns
      hidden states to BF16 automatically; on non-autocast paths (e.g. CPU unit tests), a temporary
      application-owned pre-hook aligns only the transient lm_head input tensor without mutating any weight.
    """
    import torch

    was_training = bool(getattr(model, "training", False))
    base_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    prev_use_cache = getattr(getattr(base_lm, "config", None), "use_cache", None)
    was_gc = bool(getattr(base_lm, "is_gradient_checkpointing", False))

    model.eval()
    if getattr(base_lm, "config", None) is not None:
        base_lm.config.use_cache = True
    if was_gc and hasattr(base_lm, "gradient_checkpointing_disable"):
        base_lm.gradient_checkpointing_disable()

    sample_tensor = next((v for v in inputs.values() if isinstance(v, torch.Tensor)), None)
    device_type = sample_tensor.device.type if sample_tensor is not None else "cpu"
    use_cuda_amp = device_type == "cuda" and torch.cuda.is_available()
    amp_dtype = autocast_dtype if autocast_dtype is not None else torch.bfloat16

    lm_head = getattr(base_lm, "lm_head", None)
    hook_handle = None
    if lm_head is not None and hasattr(lm_head, "register_forward_pre_hook"):
        def _align_lm_head_input(mod: Any, hook_inputs: tuple[Any, ...]) -> tuple[Any, ...] | None:
            if not hook_inputs or not isinstance(hook_inputs[0], torch.Tensor):
                return None
            x = hook_inputs[0]
            w = getattr(mod, "weight", None)
            if (
                isinstance(w, torch.Tensor)
                and x.is_floating_point()
                and w.is_floating_point()
                and x.dtype != w.dtype
                and not torch.is_autocast_enabled(x.device.type)
            ):
                return (x.to(dtype=w.dtype),) + hook_inputs[1:]
            return None

        hook_handle = lm_head.register_forward_pre_hook(_align_lm_head_input)

    try:
        with torch.inference_mode(), torch.amp.autocast(
            device_type if use_cuda_amp else "cpu",
            dtype=amp_dtype,
            enabled=use_cuda_amp,
        ):
            gen_kwargs: dict[str, Any] = {"generation_config": generation_config}
            if logits_processor is not None:
                gen_kwargs["logits_processor"] = logits_processor
            return model.generate(**inputs, **gen_kwargs)
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        if was_gc and hasattr(base_lm, "gradient_checkpointing_enable"):
            base_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if getattr(base_lm, "config", None) is not None and prev_use_cache is not None:
            base_lm.config.use_cache = prev_use_cache
        if was_training:
            model.train()

def compute_model_weight_fingerprints(model: Any) -> dict[str, Any]:
    """Compute aggregate SHA-256 fingerprints of base and adapter tensors to prove zero mutation.

    Uses dtype-safe, bounded-memory raw-byte hashing (tensor_sha256) for real PyTorch tensors
    (including BF16, FP16, FP32, and 4-bit packed Params4bit) and falls back cleanly for tiny mocks.
    """
    base_hasher = sha256()
    adapter_hasher = sha256()
    base_count = 0
    adapter_count = 0
    any_requires_grad = False
    tensor_hash_fn = None
    try:
        import torch
        tensor_hash_fn = (torch.Tensor, tensor_sha256)
    except Exception:
        tensor_hash_fn = None

    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if bool(getattr(param, "requires_grad", False)):
            any_requires_grad = True
        if tensor_hash_fn is not None and isinstance(param, tensor_hash_fn[0]):
            digest_bytes = tensor_hash_fn[1](param).encode("ascii")
        else:
            arr = param.detach().cpu().contiguous()
            digest_bytes = arr.numpy().tobytes() if hasattr(arr, "numpy") else bytes(arr.tolist())
        target = adapter_hasher if "lora_" in name.lower() else base_hasher
        target.update(name.encode("utf-8"))
        target.update(digest_bytes)
        if "lora_" in name.lower():
            adapter_count += 1
        else:
            base_count += 1
    return {
        "base_parameter_count": base_count,
        "adapter_parameter_count": adapter_count,
        "base_aggregate_sha256": base_hasher.hexdigest(),
        "adapter_aggregate_sha256": adapter_hasher.hexdigest(),
        "any_parameter_requires_grad": any_requires_grad,
    }

def freeze_model_for_inference_only(model: Any) -> None:
    """Force eval mode and disable gradients on every parameter so backprop/mutation is impossible."""
    model.eval()
    for _, param in model.named_parameters():
        param.requires_grad_(False)

def _attach_ocr_agreement_to_extraction(
    ext: ExtractionResult,
    ocr_agreement_pages: list[dict[str, Any]],
) -> ExtractionResult:
    if not ocr_agreement_pages:
        return ext
    by_page = {int(item["page_number"]): item for item in ocr_agreement_pages}
    updated_pages: list[PageResult] = []
    for pg in ext.pages:
        if pg.number in by_page:
            raw_item = {k: v for k, v in by_page[pg.number].items() if k != "page_number"}
            agr = OcrAgreementSummary.model_validate(raw_item)
            warns = list(pg.warnings)
            if agr.disagreements and "ocr_pass_disagreement" not in warns:
                warns.append("ocr_pass_disagreement")
            updated_pages.append(
                PageResult.model_validate({**pg.model_dump(), "ocr_agreement": agr.model_dump(), "warnings": warns})
            )
        else:
            updated_pages.append(pg)
    return ExtractionResult.model_validate({**ext.model_dump(), "pages": [p.model_dump() for p in updated_pages]})
