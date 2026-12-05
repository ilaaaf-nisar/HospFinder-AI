"""Local, lazy multilingual Faster Whisper inference."""

import gc
import math
import re
from dataclasses import dataclass
from threading import RLock
from time import perf_counter

import numpy as np
from pydantic import BaseModel

from app.services.hospital_finder.transcript_normalization import normalize_transcript
from app.services.voice.audio import AudioError, resample_mono
from app.services.voice.cuda_runtime import initialize_native_runtime
from app.services.voice.diagnostics import RETRYABLE, WhisperError, diagnose


@dataclass(frozen=True)
class WhisperConfig:
    model: str = "small"
    revision: str | None = None
    device: str = "auto"
    compute_type: str | None = None
    cache_dir: str | None = None
    offline: bool = True
    beam_size: int = 5
    vad: bool = True
    initial_prompt: str | None = None
    hotwords: str | None = None
    allow_cpu_fallback: bool = False
    languages: tuple[str, ...] = ("en", "ar")
    min_logprob: float = -1.0
    max_no_speech: float = 0.6
    min_language_score: float = 0.55

    def __post_init__(self):
        if self.device not in ("auto", "cuda", "cpu") or self.compute_type not in (None, "float16", "int8"):
            raise ValueError("Specify auto/cuda/cpu and float16/int8.")
        if self.device == "cpu" and self.compute_type == "float16":
            raise ValueError("CPU mode requires int8.")
        if not 1 <= self.beam_size <= 20 or not self.languages or not set(self.languages) <= {"en", "ar"}:
            raise ValueError("Invalid beam size or language configuration.")
        if "ar" in self.languages and self.model.rstrip("/").endswith(".en"):
            raise ValueError("Select a multilingual Whisper model to support Arabic.")
        if self.revision and not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Use a full Whisper revision commit SHA.")


class Segment(BaseModel):
    start: float
    end: float
    text: str
    avg_logprob: float | None
    no_speech_prob: float | None


class Transcript(BaseModel):
    original: str
    normalized: str
    language: str
    detected_language_score: float | None
    segments: list[Segment]
    device: str
    compute_type: str
    fallback: str | None = None
    quality_issues: list[str]
    indicators_are_calibrated: bool = False


def optional_score(value):
    return float(value) if value is not None and math.isfinite(value) else None


def validate_transcript(text, language, segments, config, language_score=None):
    issues = []
    if not any(character.isalpha() for character in text):
        issues.append("empty_or_unintelligible")
    if language not in config.languages:
        issues.append("unsupported_language")
    if language_score is not None and language_score < config.min_language_score:
        issues.append("uncertain_language")
    if any(s.avg_logprob is None or s.avg_logprob < config.min_logprob for s in segments):
        issues.append("low_log_probability")
    if any(s.no_speech_prob is not None and s.no_speech_prob >= config.max_no_speech for s in segments):
        issues.append("high_no_speech_indicator")
    if len(text) > 4000:
        issues.append("transcript_too_long")
    if re.search(r"(?i)(?:\b(?:inaudible|unintelligible)\b|غير مفهوم)", text):
        issues.append("empty_or_unintelligible")
    return list(dict.fromkeys(issues))


def cuda_probe(ctranslate2):
    try:
        count = ctranslate2.get_cuda_device_count()
        types = sorted(ctranslate2.get_supported_compute_types("cuda")) if count else []
        return {"device_count": count, "compute_types": types, "error": None}
    except Exception as error:
        return {"device_count": 0, "compute_types": [], "error": diagnose(error, "CUDA probe", "cuda").report()}


class FasterWhisper:
    def __init__(self, config=None):
        self.config = config or WhisperConfig()
        self.model = None
        self.device = None
        self.compute_type = None
        self.fallback = None
        self._cpu_retry = False
        self._fallback_diagnostic = None
        self.runtime = {}
        self._lock = RLock()

    def initialize(self, *, force_cpu=False):
        with self._lock:
            if self.model is not None:
                return
            requested = "cpu" if force_cpu or self._cpu_retry else self.config.device
            native_started = perf_counter()
            native = initialize_native_runtime(requested)
            native_report = self.runtime.get("native_cuda", native.report()) if self._cpu_retry else native.report()
            self.runtime = {"native_cuda": native_report, "model": self.config.model,
                            "requested_revision": self.config.revision, "cuda_transcription_completed": False}
            self.runtime["native_runtime_ms"] = round((perf_counter() - native_started) * 1000, 3)
            if requested != "cpu" and not native.usable:
                kind = "incompatible_cuda" if any(reason == "incompatible_library"
                                                 for _, reason, _ in native.problems) else "missing_dll"
                detail = ", ".join(name + (f" WinError {code}" if code is not None else "")
                                   for name, _, code in native.problems)
                failure = WhisperError(kind, "CUDA preflight", "cuda", detail)
                if requested == "cuda" and not self.config.allow_cpu_fallback:
                    raise failure
                self._choose_cpu(failure)
                requested = "cpu"
            import_started = perf_counter()
            try:
                import ctranslate2
                from faster_whisper import WhisperModel
            except (ImportError, OSError) as error:
                raise diagnose(error, "backend import", requested) from error

            self.runtime["backend_import_ms"] = round((perf_counter() - import_started) * 1000, 3)
            probe_started = perf_counter()
            probe = cuda_probe(ctranslate2) if requested != "cpu" else None
            if requested != "cpu":
                self.runtime["cuda_probe_ms"] = round((perf_counter() - probe_started) * 1000, 3)
            self.runtime.update(ctranslate2_version=ctranslate2.__version__, cuda_probe=probe)
            compute = self.config.compute_type or "float16"
            device = "cpu"
            if requested != "cpu":
                if compute in probe["compute_types"]:
                    device = "cuda"
                else:
                    category = "unsupported_compute" if probe["device_count"] else "cuda_unavailable"
                    if probe["error"] and probe["error"]["category"] in RETRYABLE:
                        category = probe["error"]["category"]
                    failure = WhisperError(category, "CUDA preflight", "cuda",
                                           f"requested {compute}; supported: {', '.join(probe['compute_types']) or 'none'}")
                    if requested == "cuda" and not self.config.allow_cpu_fallback:
                        raise failure
                    self._choose_cpu(failure)
            compute = compute if device == "cuda" else "int8"
            load_started = perf_counter()
            try:
                model = WhisperModel(self.config.model, device=device, compute_type=compute,
                                     download_root=self.config.cache_dir, revision=self.config.revision,
                                     local_files_only=self.config.offline)
            except Exception as error:
                failure = diagnose(error, "initialization", device)
                if device == "cuda" and self.config.allow_cpu_fallback and failure.category in RETRYABLE:
                    self._choose_cpu(failure)
                    self.initialize(force_cpu=True)
                    return
                raise failure from error
            self.model, self.device, self.compute_type = model, device, compute
            self.runtime["model_constructor_ms"] = round((perf_counter() - load_started) * 1000, 3)
            if self._fallback_diagnostic is not None:
                self.runtime["fallback_diagnostic"] = self._fallback_diagnostic

    def _choose_cpu(self, failure):
        self._cpu_retry = True
        self._fallback_diagnostic = failure.report()
        self.fallback = f"{failure.category}; retried or selected CPU int8."

    def unload(self):
        with self._lock:
            if self.model is None:
                return
            model, self.model = self.model, None
            backend = getattr(model, "model", None)
            try:
                if backend is not None and hasattr(backend, "unload_model"):
                    backend.unload_model()
            except Exception:
                pass
            del backend, model
            gc.collect()

    def transcribe(self, audio, language="en"):
        if language is not None and language not in self.config.languages:
            raise AudioError("Select a supported speech language or automatic language detection.")
        samples = audio.samples
        if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all() or audio.sample_rate <= 0:
            raise WhisperError("invalid_audio", "validation", self.config.device)
        if audio.sample_rate != 16000:
            try:
                samples = resample_mono(samples, audio.sample_rate, 16000)
            except Exception as error:
                raise WhisperError("invalid_audio", "resampling", self.config.device) from error
            if not len(samples):
                raise WhisperError("invalid_audio", "resampling", self.config.device)
        with self._lock:
            self.initialize()
            try:
                return self._decode(samples, language)
            except Exception as error:
                failure = diagnose(error, "transcription", self.device)
                if self.device == "cuda" and self.config.allow_cpu_fallback and failure.category in RETRYABLE:
                    self.unload()
                    self._choose_cpu(failure)
                    self.initialize(force_cpu=True)
                    try:
                        return self._decode(samples, language)
                    except Exception as cpu_error:
                        raise diagnose(cpu_error, "CPU retry", "cpu") from cpu_error
                raise failure from error

    def _decode(self, samples, language):
        hints = {}
        if language == "en":
            if self.config.initial_prompt:
                hints["initial_prompt"] = self.config.initial_prompt
            if self.config.hotwords:
                hints["hotwords"] = self.config.hotwords
        stream, info = self.model.transcribe(samples, language=language, task="transcribe",
                                             beam_size=self.config.beam_size, vad_filter=self.config.vad,
                                             condition_on_previous_text=False, **hints)
        segments = [Segment(start=item.start, end=item.end, text=item.text,
                            avg_logprob=optional_score(item.avg_logprob),
                            no_speech_prob=optional_score(item.no_speech_prob)) for item in stream]
        original = "".join(item.text for item in segments).strip()
        normalized = normalize_transcript(original)
        detected = info.language
        score = optional_score(info.language_probability) if language is None else None
        if self.device == "cuda":
            self.runtime["cuda_transcription_completed"] = True
        return Transcript(original=original, normalized=normalized, language=detected,
                          detected_language_score=score, segments=segments, device=self.device,
                          compute_type=self.compute_type, fallback=self.fallback,
                          quality_issues=validate_transcript(original, detected, segments, self.config, score))





