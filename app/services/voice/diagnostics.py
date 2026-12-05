"""Safe structured speech diagnostics with the original exception preserved as a cause."""

import re

from app.services.voice.audio import AudioError

ADVICE = {
    "missing_dll": "Check CUDA 12 cuBLAS and cuDNN 9 in the installed CUDA-enabled PyTorch library directory.",
    "incompatible_cuda": "Check the CUDA 12/cuDNN 9 architecture, versions and NVIDIA driver.",
    "cudnn_initialization": "Verify cuDNN 9 and its dependent DLLs with a real CUDA transcription.",
    "gpu_memory": "Try sequential model loading or explicit CPU int8.",
    "missing_model": "Check the cached Whisper Small snapshot, or enable the initial model download.",
    "invalid_audio": "Use finite, non-empty mono audio from the audio validator.",
    "unsupported_compute": "Use a supported CTranslate2 compute type, or CPU int8.",
    "dependency_unavailable": "Check requirements-voice.txt in the active Python environment.",
    "cuda_unavailable": "Check the NVIDIA driver and CTranslate2 CUDA device probe, or use CPU int8.",
    "speech_runtime": "Review the chained exception locally and check the voice runtime.",
}
RETRYABLE = {"missing_dll", "incompatible_cuda", "cudnn_initialization", "gpu_memory",
             "unsupported_compute", "cuda_unavailable"}


class WhisperError(AudioError):
    def __init__(self, category, stage, device, detail=None, underlying_type=None):
        self.category, self.stage, self.device = category, stage, device
        self.detail = detail
        self.underlying_type = underlying_type
        suffix = f" ({detail})" if detail else ""
        super().__init__(f"Whisper {stage} on {device}: {category}{suffix}. {ADVICE[category]}")

    def report(self):
        return {"category": self.category, "stage": self.stage, "device": self.device,
                "detail": self.detail, "underlying_type": self.underlying_type, "message": str(self)}


def diagnose(error, stage, device):
    value = str(error).casefold()
    code = getattr(error, "winerror", None)
    if any(word in value for word in ("out of memory", "alloc_failed", "memory allocation", "bad allocation")):
        category = "gpu_memory" if device == "cuda" else "speech_runtime"
    elif code in (127, 193, 216) or any(word in value for word in (
        "version mismatch", "undefined symbol", "entry point", "driver version is insufficient",
        "cudnn_status_version_mismatch", "no kernel image",
    )):
        category = "incompatible_cuda"
    elif any(word in value for word in ("compute type", "compute_type", "cudnn_status_not_supported")):
        category = "unsupported_compute"
    elif any(word in value for word in (
        "localentrynotfound", "local entry", "model.bin", "tokenizer.json", "cached snapshot",
        "cached files", "appropriate snapshot", "model files", "config.json",
    )) or type(error).__name__ == "LocalEntryNotFoundError":
        category = "missing_model"
    elif code == 126 or (".dll" in value and any(word in value for word in (
        "not found", "not be loaded", "cannot", "failed",
    ))):
        category = "missing_dll"
    elif "cudnn" in value or "cuDNN".casefold() in type(error).__name__.casefold():
        category = "cudnn_initialization"
    elif any(word in value for word in ("invalid audio", "invalid sample", "empty audio", "waveform")):
        category = "invalid_audio"
    elif "no cuda" in value or "cuda device" in value:
        category = "cuda_unavailable"
    elif isinstance(error, ImportError):
        category = "dependency_unavailable"
    else:
        category = "speech_runtime"
    # Copy only known library basenames and machine error codes into public output.
    detail = re.findall(r"\b(?:cublas(?:lt)?|cudnn(?:_[a-z_]+)?|cudart|nvrtc(?:_builtins)?|nvcuda)(?:64)?(?:_\d+)*\.dll\b"
                        r"|\bcudnn_status_[a-z_]+\b", value)
    if code is not None:
        detail.append(f"WinError {code}")
    return WhisperError(category, stage, device, ", ".join(dict.fromkeys(detail)) or None,
                        type(error).__name__)
