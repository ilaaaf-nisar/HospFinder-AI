"""Bilingual grounded speech and privacy-preserving TTS adapters."""

import base64
import json
import os
import re
import shutil
import subprocess
from time import perf_counter
import sys
import sysconfig
import wave
from pathlib import Path
from typing import Protocol

from app.services.hospital_finder.recommendations import MESSAGES
from app.services.voice.audio import AudioConfig, AudioError, VoiceCancelled, load_audio


NOTICE = {
    "en": "Fictional test data. Do not use for care or insurance decisions.",
    "ar": "المستشفيات ومعلومات التأمين بيانات تجريبية خيالية. لا تستخدمها لاتخاذ قرارات العلاج أو التغطية.",
}
EXTERNAL = {
    "en": NOTICE["en"] + " Please read the on-screen response for details.",
    "ar": NOTICE["ar"] + " اقرأ الرد على الشاشة لمعرفة التفاصيل.",
}


def render(response, max_spoken=2, *, clarification_notice=True, details=False, offset=0,
           result_notice=None, max_options=5):
    lang = response.understanding.language
    ar = lang == "ar"
    notice = result_notice if result_notice and response.status in ("results", "no_results") else NOTICE[lang]
    parts = [response.message, notice] if response.status == "emergency" else [notice]
    if response.status in ("emergency", "unsupported", "no_results"):
        if response.status != "emergency":
            parts.append(response.message)
    elif response.status == "clarification":
        if not clarification_notice:
            parts.clear()
        for issue in response.understanding.clarifications:
            parts.append(issue.question)
            if issue.options:
                if not ar and len(response.understanding.clarifications) == 1:
                    parts.extend(f"Option {index}. {name}." for index, name in enumerate(issue.options[:max_options], 1))
                else:
                    parts.append(("الخيارات: " if ar else "Options: ") + ", ".join(issue.options[:max_options]) + ".")
    else:
        count = response.eligible_hospital_count
        parts.append(f"عدد المستشفيات المطابقة {count}." if ar else f"I found {count} matching hospitals." if count != 1 else "I found one matching hospital.")
        if response.conditional_match_count:
            parts.append(MESSAGES[lang]["conditional"])
        rows = response.recommendations + response.conditional_coverage
        if offset >= len(rows) and not ar:
            parts.append("There are no more hospitals in these results.")
        for row in rows[offset:offset + max_spoken]:
            name = (row.hospital_name_ar if ar else None) or row.hospital_name
            parts.append(f"{name} has a {row.matching_speciality} department." if row.matching_speciality and not ar
                         else f"{name}.")
            if ar and row.matching_speciality:
                parts.append(f"التخصص: {row.matching_speciality}.")
            if row.coverage:
                coverage = row.coverage
                captions = {"accepted": ("التغطية مقبولة في البيانات التجريبية.", "Accepted in the test data."),
                            "conditional": ("التغطية مشروطة في البيانات التجريبية.", "Conditional coverage in the test data.")}
                parts.append(captions[coverage.status][0 if ar else 1])
                if coverage.preauthorization_required is not None:
                    if ar:
                        parts.append("تتطلب موافقة مسبقة." if coverage.preauthorization_required
                                     else "لا تتطلب موافقة مسبقة وفق البيانات التجريبية.")
                    else:
                        parts.append("Preauthorization required." if coverage.preauthorization_required
                                     else "The fixture says preauthorization is not required.")
                elif not ar:
                    parts.append("The fixture does not specify preauthorization.")
                if details:
                    parts.append(f"Plan: {coverage.plan}.")
                    if coverage.network:
                        parts.append(f"Network: {coverage.network}.")
                    parts.extend(coverage.conditions)
                else:
                    parts.extend(item for item in (coverage.coverage_notes, coverage.exclusions) if item)
            if row.straight_line_distance_km is not None:
                km = row.straight_line_distance_km
                parts.append(f"المسافة بخط مستقيم {km:.1f} كيلومتر." if ar
                             else f"{km:.1f} kilometres straight line.")
        if not ar:
            if len(rows) > offset + max_spoken:
                parts.append("You can ask for more results.")
            if not details and any(row.coverage for row in rows):
                parts.append("You can ask for coverage details.")
    return " ".join(parts)


class TTS(Protocol):
    suffix: str

    def synthesize(self, text: str, language: str, output: Path, *,
                   emergency: bool = False) -> dict[str, float] | None: ...


class GoogleTTS:
    suffix = ".mp3"

    def __init__(self, *, consent=False):
        if consent is not True:
            raise ValueError("Online gTTS requires explicit --allow-external-tts consent.")

    def synthesize(self, text, language, output, *, emergency=False):
        # Deliberately ignore the supplied text. Only fixed public notices leave
        # the device; use the Windows backend for detailed spoken results.
        public = EXTERNAL[language]
        if emergency:
            public = MESSAGES[language]["emergency"] + " " + public
        try:
            from gtts import gTTS

            gTTS(text=public, lang=language, timeout=(4, 10), lang_check=False).save(str(output))
        except Exception as error:
            raise AudioError("Online gTTS failed. Check the dependency and network. The text response is available.") from error


SAPI = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
$p = [Console]::In.ReadToEnd() | ConvertFrom-Json
$voice = New-Object -ComObject SAPI.SpVoice
$voice.Rate = [int]$p.rate
$primary = if ($p.language -eq 'ar') { 1 } else { 9 }
$found = $false
$failures = New-Object System.Collections.Generic.List[string]
foreach ($token in $voice.GetVoices()) {
    $matchesLanguage = $false
    foreach ($locale in $token.GetAttribute('Language').Split(';')) {
        if ($locale -and (([Convert]::ToInt32($locale, 16) -band 1023) -eq $primary)) {
            $matchesLanguage = $true
            break
        }
    }
    if (!$matchesLanguage) { continue }
    $found = $true
    $stream = $null
    try {
        $voice.Voice = $token
        $stream = New-Object -ComObject SAPI.SpFileStream
        $stream.Open([string]$p.output, 3, $false)
        $voice.AudioOutputStream = $stream
        [void]$voice.Speak([string]$p.text, 16)
        exit 0
    } catch {
        $failures.Add(("0x{0:X8}" -f $_.Exception.HResult))
    } finally {
        if ($null -ne $stream) { try { $stream.Close() } catch {} }
    }
}
if (!$found) { exit 3 }
throw ("SAPI voice errors: " + ($failures -join ", "))
"""


class WindowsTTS:
    suffix = ".wav"

    def __init__(self, rate=175):
        self.rate = rate

    def synthesize(self, text, language, output, *, emergency=False):
        script = base64.b64encode(SAPI.encode("utf-16-le")).decode("ascii")
        payload = json.dumps({"language": language, "output": str(output.resolve()), "text": text,
                              "rate": max(-10, min(10, round((self.rate - 175) / 15)))},
                             ensure_ascii=False).encode("utf-8")
        try:
            result = run_synthesis(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", script],
                payload, 90,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise AudioError("Offline Windows SAPI is unavailable or timed out.") from error
        if result.returncode == 3:
            raise AudioError(f"No compatible local Windows SAPI voice is installed for {language}.")
        if result.returncode or not output.is_file() or output.stat().st_size <= 44:
            codes = list(dict.fromkeys(
                code.decode("ascii").lower() for code in re.findall(rb"0x[0-9a-fA-F]{8}", result.stderr)
            ))
            labels = {"0x80045040": "invalid SAPI voice registry key", "0x80070005": "access denied"}
            detail = " (" + ", ".join(f"{code}: {labels[code]}" if code in labels else code
                                      for code in codes) + ")" if codes else ""
            raise AudioError(f"Offline Windows audio synthesis failed{detail}.")
        validate_wav(output)


class ESpeakTTS:
    """Optional local bilingual backend using an existing eSpeak NG executable."""

    suffix = ".wav"
    project_executable = Path(__file__).resolve().parents[3] / "artifacts/espeak-ng-local/eSpeak NG/espeak-ng.exe"

    def __init__(self, executable=None, rate=175):
        self.executable = Path(executable).resolve() if executable else None
        self.rate = rate

    def _discover(self):
        if self.executable is not None:
            return self.executable, "explicit"
        if self.project_executable.is_file():
            return self.project_executable, "project"
        system = shutil.which("espeak-ng")
        return (Path(system).resolve() if system else None), "system"

    def resolve_executable(self):
        executable, _ = self._discover()
        return str(executable) if executable and executable.is_file() else None

    def _data_root(self, executable, language):
        roots = [executable.parent]
        configured = os.environ.get("ESPEAK_DATA_PATH")
        if configured:
            roots.append(Path(configured).resolve())
        prefix = executable.parent.parent
        roots.extend((prefix / "share", prefix / "lib"))
        if triplet := sysconfig.get_config_var("MULTIARCH"):
            roots.append(prefix / "lib" / triplet)
        dictionary = f"{language.split('-')[0]}_dict"
        for root in roots:
            data = root / "espeak-ng-data"
            if data.is_dir() and all((data / name).is_file() for name in ("phondata", dictionary)):
                return root.resolve()
        raise AudioError(
            f"eSpeak NG language data for {language} is missing or incomplete. "
            f"Check {executable.parent / 'espeak-ng-data'} for phondata and {dictionary}, "
            "or set ESPEAK_DATA_PATH to the parent of a complete espeak-ng-data directory."
        )

    def runtime_status(self, language="en", *, timings=None):
        started = perf_counter()
        executable, source = self._discover()
        report = {"discovery": source, "executable": str(executable) if executable else None,
                  "inherited_data_path_present": "ESPEAK_DATA_PATH" in os.environ}
        if executable is None or not executable.is_file():
            return {**report, "status": "executable_unavailable", "error": (
                f"Configured eSpeak NG executable was not found at {executable}." if executable else
                "eSpeak NG was not found in the project or on PATH. Use --espeak-executable to specify its path."
            )}
        if timings is not None:
            timings["executable_discovery_ms"] = round((perf_counter() - started) * 1000, 3)
        started = perf_counter()
        try:
            root = self._data_root(executable, language)
        except AudioError as error:
            return {**report, "status": "language_data_unavailable", "error": str(error)}
        if timings is not None:
            timings["language_data_validation_ms"] = round((perf_counter() - started) * 1000, 3)
        return {**report, "status": "configured", "data_path": str(root),
                "working_directory": str(executable.parent)}

    def synthesize(self, text, language, output, *, emergency=False):
        timings = {}
        runtime = self.runtime_status(language, timings=timings)
        if runtime["status"] != "configured":
            raise AudioError(runtime["error"])
        executable = runtime["executable"]
        env = {**os.environ, "ESPEAK_DATA_PATH": runtime["data_path"]}
        try:
            result = run_synthesis([executable, "-b", "1", "-v", language, "-s", str(self.rate),
                                    "-w", str(output.resolve()), "--stdin"], text.encode("utf-8"), 45,
                                   cwd=runtime["working_directory"], env=env, timings=timings)
        except subprocess.TimeoutExpired as error:
            raise AudioError("Offline eSpeak NG exceeded the 45-second synthesis timeout. Try a shorter text.") from error
        except OSError as error:
            raise AudioError(f"Could not launch eSpeak NG at {executable}. Check executable and DLL access ({error}).") from error
        if result.returncode:
            code = result.returncode & 0xFFFFFFFF
            if code == 0xC0000005:
                raise AudioError("eSpeak NG crashed with access violation 0xC0000005. Check that "
                                 "libespeak-ng.dll and the selected language data match the executable.")
            raise AudioError(f"eSpeak NG exited with code {result.returncode} (0x{code:08X}). "
                             f"Check the {language} voice files and matching runtime DLL.")
        started = perf_counter()
        try:
            validate_wav(output)
        except AudioError as error:
            raise AudioError(f"eSpeak NG returned an invalid WAV at {output}. "
                             f"Check the {language} voice data and output directory.") from error
        timings["wav_validation_ms"] = round((perf_counter() - started) * 1000, 3)
        return timings


class PiperTTS:
    suffix = ".wav"

    def __init__(self, model, rate=175):
        self.model = Path(model).resolve() if model else None
        self.rate = rate

    def synthesize(self, text, language, output, *, emergency=False):
        if language != "en":
            raise AudioError("The configured Piper voice is English-only.")
        if self.model is None or not self.model.is_file() or not Path(str(self.model) + ".json").is_file():
            raise AudioError("Piper requires a local English ONNX voice and its matching JSON configuration.")
        try:
            result = run_synthesis(
                [sys.executable, "-X", "utf8", "-m", "piper", "-m", str(self.model), "-f", str(output.resolve()),
                 "--length-scale", str(175 / self.rate)], (text + "\n").encode("utf-8"), 90,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise AudioError("Offline Piper synthesis failed or timed out.") from error
        if result.returncode:
            raise AudioError("Offline Piper failed. Verify the installed piper-tts package and voice files.")
        validate_wav(output)


def run_synthesis(command, payload, timeout, *, cwd=None, env=None, timings=None):
    started = perf_counter()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          cwd=cwd, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        if timings is not None:
            timings["process_start_ms"] = round((perf_counter() - started) * 1000, 3)
        started = perf_counter()
        try:
            stdout, stderr = process.communicate(payload, timeout=timeout)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
            if timings is not None:
                timings["subprocess_ms"] = round((perf_counter() - started) * 1000, 3)
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def validate_wav(path):
    try:
        with wave.open(str(path), "rb") as stream:
            frames = stream.getnframes()
            if frames <= 0 or stream.getframerate() <= 0:
                raise ValueError("Missing PCM frames")
            data = stream.readframes(frames)
            width = stream.getsampwidth()
            silent = all(sample == 128 for sample in data) if width == 1 else not any(data)
            if len(data) != frames * width * stream.getnchannels() or silent:
                raise ValueError("Truncated or silent PCM")
            return {"frames": frames, "sample_rate": stream.getframerate(), "channels": stream.getnchannels()}
    except (OSError, EOFError, ValueError, wave.Error) as error:
        raise AudioError("TTS did not produce a valid nonempty PCM WAV.") from error


def play_audio(path, cancel=None, *, on_started=None):
    if cancel is not None and cancel.is_set():
        raise VoiceCancelled("Playback cancelled.")
    try:
        if path.suffix.casefold() == ".wav":
            import winsound

            from time import sleep

            info = validate_wav(path)
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_NODEFAULT | winsound.SND_ASYNC)
            try:
                if on_started:
                    on_started()
                seconds = info["frames"] / info["sample_rate"]
                if cancel is None:
                    sleep(seconds)
                elif cancel.wait(seconds):
                    raise VoiceCancelled("Playback cancelled.")
            finally:
                winsound.PlaySound(None, 0)
            return seconds
        else:
            import sounddevice as sd

            audio = load_audio(path, AudioConfig(max_duration=180))
            try:
                sd.play(audio.samples, audio.sample_rate, blocking=False)
                if on_started:
                    on_started()
                sd.wait()
            finally:
                sd.stop()
            return audio.duration
    except VoiceCancelled:
        raise
    except Exception as error:
        raise AudioError("Audio playback failed. Check your Windows audio output device.") from error




