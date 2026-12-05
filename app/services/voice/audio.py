"""Bounded local audio decoding and explicitly initiated microphone recording."""

import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event
from time import monotonic

import numpy as np

from app.services.voice.endpoint import VoiceEndpoint


class AudioError(RuntimeError):
    pass


class VoiceCancelled(AudioError):
    pass


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16000
    max_duration: float = 45
    max_bytes: int = 25 * 1024 * 1024
    silence_rms: float = 0.001

    def __post_init__(self):
        if not 8000 <= self.sample_rate <= 48000 or not 0 < self.max_duration <= 300:
            raise ValueError("Require 8–48 kHz and an audio duration limit up to 300 seconds.")
        if not 0 < self.max_bytes <= 256 * 1024 * 1024 or not 0 < self.silence_rms < 1:
            raise ValueError("Invalid audio size or silence threshold.")


@dataclass(frozen=True)
class Audio:
    samples: np.ndarray
    sample_rate: int

    @property
    def duration(self):
        return len(self.samples) / self.sample_rate


def pcm_wav(path, config):
    with wave.open(str(path), "rb") as stream:
        rate, frames = stream.getframerate(), stream.getnframes()
        channels, width = stream.getnchannels(), stream.getsampwidth()
        if rate <= 0 or frames / rate > config.max_duration:
            raise AudioError("Audio exceeds the configured duration limit.")
        if width != 2:
            raise AudioError("Install PyAV to decode WAV samples other than 16-bit PCM.")
        raw = stream.readframes(frames)
        if len(raw) != frames * channels * width:
            raise AudioError("WAV data is truncated.")
    samples = np.frombuffer(raw, dtype="<i2").reshape(-1, channels).mean(axis=1) / 32768
    if len(samples) and rate != config.sample_rate:
        positions = np.arange(round(len(samples) * config.sample_rate / rate)) * rate / config.sample_rate
        samples = np.interp(positions, np.arange(len(samples)), samples)
    return samples.astype(np.float32)


def pyav_decode(av, path, config):
    chunks = []
    size = 0
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=config.sample_rate)

    def append(frames):
        nonlocal size
        for frame in frames:
            samples = frame.to_ndarray().reshape(-1)
            size += len(samples)
            if size > int(config.sample_rate * config.max_duration):
                raise AudioError("Audio exceeds the configured duration limit.")
            chunks.append(samples)

    with av.open(str(path), mode="r", metadata_errors="ignore") as container:
        if not container.streams.audio:
            raise AudioError("File contains no audio stream.")
        stream = container.streams.audio[0]
        if stream.duration is not None and stream.time_base is not None:
            if float(stream.duration * stream.time_base) > config.max_duration:
                raise AudioError("Audio exceeds the configured duration limit.")
        for frame in container.decode(stream):
            append(resampler.resample(frame))
        append(resampler.resample(None))
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


def resample_mono(samples, rate, target_rate):
    """Use the same band-limited conversion as file decoding for raw audio."""
    try:
        import av
    except ImportError:
        positions = np.arange(round(len(samples) * target_rate / rate)) * rate / target_rate
        return np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples, dtype=np.float32)[None, :],
                                       format="fltp", layout="mono")
    frame.sample_rate = rate
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_rate)
    frames = resampler.resample(frame) + resampler.resample(None)
    return np.concatenate([frame.to_ndarray().reshape(-1) for frame in frames]) if frames else np.empty(0, np.float32)


def load_audio(path, config=AudioConfig()):
    path = Path(path)
    try:
        if not path.is_file():
            raise AudioError("Audio file does not exist or is not a regular file.")
        size = path.stat().st_size
        if not 0 < size <= config.max_bytes:
            raise AudioError("Audio file is empty or exceeds the configured size limit.")
        try:
            import av
        except ImportError:
            if path.suffix.casefold() != ".wav":
                raise AudioError("Compressed audio requires PyAV from requirements-voice.txt.")
            samples = pcm_wav(path, config)
        else:
            samples = pyav_decode(av, path, config)
    except AudioError:
        raise
    except Exception as error:
        raise AudioError("Could not decode audio. The file may be corrupt or unsupported.") from error
    return Audio(validate_signal(samples, config), config.sample_rate)


def validate_signal(samples, config):
    if not len(samples) or not np.isfinite(samples).all():
        raise AudioError("Audio is empty or has invalid samples.")
    samples = np.asarray(samples, dtype=np.float32)
    window = max(1, config.sample_rate // 20)
    if max(np.sqrt(np.mean(samples[i:i + window] ** 2)) for i in range(0, len(samples), window)) < config.silence_rms:
        raise AudioError("No audible speech signal was found. Please record again.")
    return samples


def save_wav(path, audio):
    with wave.open(str(path) if isinstance(path, (str, Path)) else path, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(audio.sample_rate)
        stream.writeframes(np.round(np.clip(audio.samples, -1, 32767 / 32768) * 32768).astype("<i2").tobytes())


def microphone_devices():
    try:
        import sounddevice as sd
        return [{"index": index, "name": item["name"], "channels": item["max_input_channels"]}
                for index, item in enumerate(sd.query_devices()) if item["max_input_channels"] > 0]
    except Exception as error:
        raise AudioError("Could not list microphones. Check SoundDevice and Windows input permissions.") from error


def record(seconds, config=AudioConfig(), device=None, cancel=None, *, trailing_silence=None, minimum_speech=0.35,
           onset_duration=0.18, preroll_seconds=0.5, no_speech_timeout=None, speech_rms=None, timings=None):
    """Call only in response to a user's explicit record action."""
    if not 0 < seconds <= config.max_duration:
        raise AudioError("Recording duration exceeds the configured limit.")
    cancel = cancel or Event()
    if cancel.is_set():
        raise VoiceCancelled("Recording cancelled.")
    try:
        endpoint = (VoiceEndpoint(trailing_silence, minimum_speech, onset_duration=onset_duration)
                    if trailing_silence is not None else None)
    except ValueError as error:
        raise AudioError(str(error)) from error
    if endpoint and seconds < minimum_speech:
        raise AudioError("The recording limit is shorter than minimum speech.")
    if endpoint and not onset_duration + .1 <= preroll_seconds <= 2:
        raise AudioError("Use a preroll of at least 0.1 seconds more than speech onset, up to 2 seconds.")
    if endpoint and no_speech_timeout is not None and not max(onset_duration, minimum_speech) <= no_speech_timeout <= seconds:
        raise AudioError("Set the no-speech timeout between the minimum speech requirement and recording limit.")
    if endpoint and speech_rms is not None and not config.silence_rms <= speech_rms <= .2:
        raise AudioError("Set the speech RMS threshold between the silence floor and 0.2.")
    recording_started = monotonic()
    shutdown_started = None
    onset_sample = last_voiced_sample = None
    voiced_run = 0
    discarded_onsets = 0
    count = 0
    capture_status = "error"
    try:
        import sounddevice as sd
        block = max(1, config.sample_rate // 10)
        limit = int(seconds * config.sample_rate)
        chunks = []
        preroll = deque(maxlen=int(np.ceil(preroll_seconds * config.sample_rate / block))) if endpoint else None
        threshold = speech_rms if speech_rms is not None else max(config.silence_rms * 3, .006)
        if not limit:
            raise AudioError("Recording duration is too short.")
        queue = Queue(maxsize=16)
        dropped = Event()

        def receive(indata, frames, time_info, status):
            if status:
                dropped.set()
            try:
                queue.put_nowait(indata[:, 0].copy())
            except Full:
                dropped.set()

        with sd.InputStream(samplerate=config.sample_rate, channels=1, dtype="float32",
                            device=device, blocksize=block, callback=receive):
            if timings is not None:
                timings["initialization_ms"] = round((monotonic() - recording_started) * 1000, 3)
            deadline = monotonic() + seconds + 2
            while count < limit:
                if cancel.is_set():
                    raise VoiceCancelled("Recording cancelled.")
                if dropped.is_set():
                    raise AudioError("Microphone audio was dropped. Please record again.")
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise AudioError("Microphone timed out.")
                try:
                    samples = queue.get(timeout=min(0.1, remaining))[:limit - count]
                except Empty:
                    continue
                count += len(samples)
                voiced = False
                if endpoint is not None or timings is not None:
                    voiced = float(np.sqrt(np.mean(samples ** 2))) >= threshold
                if timings is not None:
                    voiced_run = voiced_run + len(samples) if voiced else 0
                    if voiced:
                        last_voiced_sample = count
                    if onset_sample is None and voiced_run >= onset_duration * config.sample_rate:
                        onset_sample = count - voiced_run
                if endpoint is None:
                    chunks.append(samples)
                    continue
                was_started = endpoint.started
                if not was_started:
                    preroll.append(samples)
                finished = endpoint.observe(voiced, len(samples) / config.sample_rate)
                if endpoint.started and not was_started:
                    chunks.extend(preroll)
                    preroll.clear()
                elif endpoint.started:
                    chunks.append(samples)
                elif was_started:
                    chunks.clear()
                    discarded_onsets += 1
                    onset_sample = None
                if finished:
                    break
                if no_speech_timeout is not None and count / config.sample_rate >= no_speech_timeout and not (
                    endpoint.voiced >= minimum_speech or (voiced and (endpoint.started or endpoint.onset > 0))
                ):
                    capture_status = "no_speech"
                    break
            shutdown_started = monotonic()
    except KeyboardInterrupt as error:
        raise VoiceCancelled("Recording cancelled.") from error
    except AudioError:
        raise
    except Exception as error:
        raise AudioError("Microphone unavailable. Check the device, driver and Windows permissions.") from error
    finally:
        if timings is not None:
            timings.update(capture_status=capture_status, input_audio_ms=count * 1000 / config.sample_rate)
            if endpoint is not None:
                timings["discarded_short_onsets"] = discarded_onsets
            if shutdown_started is not None:
                timings["shutdown_ms"] = round((monotonic() - shutdown_started) * 1000, 3)
            if onset_sample is not None:
                timings["onset_wait_ms"] = onset_sample * 1000 / config.sample_rate
                timings["trailing_silence_ms"] = (count - last_voiced_sample) * 1000 / config.sample_rate
    if endpoint and (capture_status == "no_speech" or not endpoint.started
                     or endpoint.voiced < endpoint.minimum_speech):
        if timings is not None:
            timings["capture_status"] = "no_speech"
        raise AudioError("No sustained speech was detected. Try again or use fixed recording.")
    audio = Audio(validate_signal(np.concatenate(chunks), config), config.sample_rate)
    if timings is not None:
        timings.update(capture_status="recorded", saved_audio_ms=audio.duration * 1000)
    return audio


