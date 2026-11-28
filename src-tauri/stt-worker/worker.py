#!/usr/bin/env python3
"""
Sayra Local STT Worker (faster-whisper)
Reads 16kHz mono PCM chunks via stdin JSONL and emits partial/final transcripts via stdout JSONL.
Zero external audio transmission: all inference runs locally on the user's machine.
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from dataclasses import dataclass
import inspect
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
from typing import Any, Optional


LOCKED_DEVICE = "cpu"
LOCKED_COMPUTE_TYPE = "int8"


def now_epoch_ms() -> int:
    return int(time.time() * 1000)


def configure_stdio_utf8() -> None:
    """Prevent Windows cp1252 encoding crashes when writing UTF-8 JSONL to pipes."""
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


configure_stdio_utf8()


def log_diag(message: str) -> None:
    """Write diagnostic lines to stderr so Rust STT manager captures and logs them."""
    sys.stderr.write(f"[sayra-stt-worker] {message}\n")
    sys.stderr.flush()


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def emit_status(
    status: str,
    message: str,
    model: Optional[str] = None,
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
) -> None:
    payload: dict[str, Any] = {
        "type": "status",
        "status": status,
        "message": message,
    }
    if model:
        payload["model"] = model
    if device:
        payload["device"] = device
    if compute_type:
        payload["computeType"] = compute_type
    emit(payload)


def emit_error(code: str, title: str, message: str, model: Optional[str] = None) -> None:
    log_diag(f"ERROR [{code}] {title}: {message}")
    payload: dict[str, Any] = {
        "type": "error",
        "code": code,
        "title": title,
        "message": message,
    }
    if model:
        payload["model"] = model
    emit(payload)


def check_runtime_dependencies() -> tuple[bool, Optional[str]]:
    try:
        import numpy  # noqa: F401
    except Exception as exc:
        return False, f"numpy tidak dapat dimuat ({type(exc).__name__}: {exc})"

    try:
        import faster_whisper  # noqa: F401
    except Exception as exc:
        return False, f"faster-whisper tidak dapat dimuat ({type(exc).__name__}: {exc})"

    return True, None


def is_model_missing_error(err_str: str) -> bool:
    return (
        "local_files_only" in err_str
        or "not found" in err_str
        or "cannot find" in err_str
        or "entry not found" in err_str
        or "no such file" in err_str
        or "does not appear to have a file" in err_str
        or "unable to open file 'model.bin'" in err_str
    )


def deduplicate_transcript_text(text: str) -> str:
    """Collapse consecutive duplicated words/ngrams like 'halo halo semuanya' -> 'halo semuanya'."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return ""

    words = cleaned.split(" ")
    # Pass 1: collapse immediate repeated 1-to-4 word n-grams
    for n in (4, 3, 2, 1):
        out: list[str] = []
        i = 0
        while i < len(words):
            if (
                i + 2 * n <= len(words)
                and [w.lower().strip(".,!?") for w in words[i : i + n]]
                == [w.lower().strip(".,!?") for w in words[i + n : i + 2 * n]]
            ):
                out.extend(words[i : i + n])
                j = i + n
                target = [w.lower().strip(".,!?") for w in words[i : i + n]]
                while (
                    j + n <= len(words)
                    and [w.lower().strip(".,!?") for w in words[j : j + n]] == target
                ):
                    j += n
                i = j
            else:
                out.append(words[i])
                i += 1
        words = out

    return " ".join(words).strip()


def preprocess_audio_for_whisper(
    audio: Any,
    sample_rate: int = 16000,
    silence_gate: float = 0.004,
) -> tuple[Any, float, float]:
    """
    Prepare 16kHz mono float32 audio for Whisper:
    - Remove DC offset
    - Trim excess leading/trailing silence (preserving 100ms pad)
    - Gently normalize quiet Windows mics without clipping
    Returns (processed_audio, rms, peak).
    """
    import numpy as np

    if audio.size == 0:
        return audio, 0.0, 0.0

    arr = audio.astype(np.float32, copy=True)
    arr -= float(np.mean(arr))

    # Trim leading/trailing pure silence using 20ms frames
    frame_len = max(1, int(0.02 * sample_rate))
    num_frames = arr.size // frame_len
    if num_frames > 10:
        trimmed_view = arr[: num_frames * frame_len].reshape(num_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(trimmed_view), axis=1))
        active = np.where(frame_rms >= silence_gate)[0]
        if active.size > 0:
            pad_frames = 5  # 100ms context pad on both sides
            start_f = max(0, int(active[0]) - pad_frames)
            end_f = min(num_frames, int(active[-1]) + 1 + pad_frames)
            arr = arr[start_f * frame_len : min(arr.size, end_f * frame_len)]

    rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size > 0 else 0.0
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0

    # Gentle gain boost for quiet Windows microphones, peak-capped to avoid clipping
    if 0.0015 < rms < 0.06 and peak > 0.0:
        desired_gain = min(6.0, 0.08 / rms)
        max_safe_gain = 0.90 / peak
        gain = min(desired_gain, max_safe_gain)
        if gain > 1.05:
            arr *= gain
            rms = float(np.sqrt(np.mean(np.square(arr))))
            peak = float(np.max(np.abs(arr)))

    if peak > 0.95:
        arr = np.clip(arr, -0.95, 0.95)
        peak = float(np.max(np.abs(arr)))
        rms = float(np.sqrt(np.mean(np.square(arr))))

    return arr, rms, peak


def download_model_explicitly(model_name: str, models_dir: str) -> int:
    """
    Runs ONLY when the user explicitly requests downloading a missing local model.
    Emits progress updates so downloads never happen silently.
    """
    deps_ok, dep_err = check_runtime_dependencies()
    if not deps_ok:
        emit_error(
            "STT_RUNTIME_MISSING",
            "Engine faster-whisper belum siap",
            f"Dependensi worker lokal bermasalah: {dep_err}.",
            model=model_name,
        )
        return 1

    os.makedirs(models_dir, exist_ok=True)
    emit_status(
        "downloading_model",
        f"Menyiapkan unduhan model lokal \"{model_name}\"...",
        model=model_name,
    )
    emit(
        {
            "type": "download_progress",
            "model": model_name,
            "percent": 5,
            "message": f"Menghubungi repositori model untuk Whisper {model_name}...",
        }
    )

    try:
        from faster_whisper import download_model  # type: ignore

        emit(
            {
                "type": "download_progress",
                "model": model_name,
                "percent": 25,
                "message": f"Mengunduh bobot model Whisper {model_name} ke folder lokal...",
            }
        )
        model_path = download_model(model_name, output_dir=os.path.join(models_dir, model_name))
        emit(
            {
                "type": "download_progress",
                "model": model_name,
                "percent": 100,
                "message": f"Model \"{model_name}\" tersimpan lokal di {model_path}",
            }
        )
        emit_status(
            "ready",
            f"Model \"{model_name}\" siap digunakan secara lokal.",
            model=model_name,
        )
        return 0
    except Exception as exc:
        log_diag(f"Model download traceback:\n{traceback.format_exc()}")
        emit_error(
            "MODEL_DOWNLOAD_FAILED",
            "Gagal mengunduh model Whisper",
            f"Unduhan model \"{model_name}\" gagal ({type(exc).__name__}: {exc}). Periksa koneksi internet lalu coba lagi.",
            model=model_name,
        )
        return 1


@dataclass
class RealtimeTuning:
    partial_interval_ms: int = 300
    min_inference_audio_ms: int = 350
    silence_duration_ms: int = 450
    max_partial_window_ms: int = 2800
    max_utterance_ms: int = 6500
    rms_threshold: float = 0.006

    @classmethod
    def from_init(cls, raw: Optional[dict[str, Any]]) -> "RealtimeTuning":
        raw = raw or {}

        def pick_int(key: str, env_key: str, default: int, lo: int, hi: int) -> int:
            val = raw.get(key)
            if val is None and env_key in os.environ:
                val = os.environ.get(env_key)
            try:
                parsed = int(val) if val is not None else default
            except (TypeError, ValueError):
                parsed = default
            return max(lo, min(hi, parsed))

        rms_val = cls.rms_threshold
        if "SAYRA_STT_RMS_THRESHOLD" in os.environ:
            try:
                rms_val = max(0.002, min(0.05, float(os.environ["SAYRA_STT_RMS_THRESHOLD"])))
            except ValueError:
                pass

        return cls(
            partial_interval_ms=pick_int(
                "partialIntervalMs", "SAYRA_STT_PARTIAL_INTERVAL_MS", 300, 150, 2000
            ),
            min_inference_audio_ms=pick_int(
                "minInferenceAudioMs", "SAYRA_STT_MIN_INFERENCE_MS", 350, 200, 2000
            ),
            silence_duration_ms=pick_int(
                "silenceDurationMs", "SAYRA_STT_SILENCE_MS", 450, 250, 2500
            ),
            max_partial_window_ms=pick_int(
                "maxPartialWindowMs", "SAYRA_STT_MAX_PARTIAL_WINDOW_MS", 2800, 1200, 8000
            ),
            max_utterance_ms=pick_int(
                "maxUtteranceMs", "SAYRA_STT_MAX_UTTERANCE_MS", 6500, 3500, 15000
            ),
            rms_threshold=rms_val,
        )


@dataclass
class PartialTrigger:
    segment_id: str
    audio_capture_ms: int
    rust_sent_at_ms: int
    trigger_at_ms: int


@dataclass
class FinalJob:
    segment_id: str
    audio: Any
    audio_capture_ms: int
    rust_sent_at_ms: int
    trigger_at_ms: int


class StreamingSttSession:
    def __init__(
        self,
        model_name: str,
        language: str,
        models_dir: str,
        mic_sample_rate_hz: int = 16000,
        mic_channels: int = 1,
        tuning: Optional[RealtimeTuning] = None,
    ) -> None:
        self.model_name = model_name
        self.language = language or "id"
        self.models_dir = models_dir
        self.mic_sample_rate_hz = mic_sample_rate_hz
        self.mic_channels = mic_channels
        self.tuning = tuning or RealtimeTuning()
        self.device: str = LOCKED_DEVICE
        self.compute_type: str = LOCKED_COMPUTE_TYPE
        self.sample_rate = 16000

        # Non-blocking decoupled audio buffer + coalescing inference state
        self.buffer_lock = threading.Lock()
        self.wake_event = threading.Event()
        self.stop_event = threading.Event()

        self.pre_roll: deque[Any] = deque(maxlen=3)  # ~150ms pre-roll @ 50ms chunks
        self.speech_chunks: list[Any] = []
        self.speech_samples: int = 0
        self.silence_samples: int = 0
        self.in_speech: bool = False
        self.segment_id: str = uuid.uuid4().hex[:10]
        self.last_partial_scheduled_mono: float = 0.0
        self.last_infer_finished_mono: float = 0.0
        self.newest_audio_capture_ms: int = 50
        self.newest_rust_sent_at_ms: int = 0
        self.partial_trigger: Optional[PartialTrigger] = None
        self.final_queue: deque[FinalJob] = deque(maxlen=2)
        self.finalized_segments: set[str] = set()
        self.last_partial_text: str = ""
        self.model: Any = None
        self.transcribe_supported_params: set[str] = set()

    def _resolve_model_sources(self) -> list[tuple[str, Optional[str]]]:
        sources: list[tuple[str, Optional[str]]] = []
        direct_subdir = os.path.join(self.models_dir, self.model_name)
        if os.path.isdir(direct_subdir) and os.listdir(direct_subdir):
            sources.append((direct_subdir, self.models_dir))
        sources.append((self.model_name, self.models_dir))
        sources.append((self.model_name, None))
        return sources

    def create_model(self, model_ref: str, download_root: Optional[str]) -> Any:
        from faster_whisper import WhisperModel  # type: ignore

        log_diag(f"STT device: {self.device}")
        log_diag(f"STT compute_type: {self.compute_type}")
        log_diag(f"STT model: {self.model_name}")
        log_diag(
            f"STT audio format: mic_sample_rate_hz={self.mic_sample_rate_hz}, "
            f"mic_channels={self.mic_channels}, whisper_input=16000Hz mono float32"
        )
        log_diag(
            "STT realtime tuning: "
            f"partial_interval_ms={self.tuning.partial_interval_ms}, "
            f"min_inference_audio_ms={self.tuning.min_inference_audio_ms}, "
            f"silence_duration_ms={self.tuning.silence_duration_ms}, "
            f"max_partial_window_ms={self.tuning.max_partial_window_ms}, "
            f"max_utterance_ms={self.tuning.max_utterance_ms}, "
            f"rms_threshold={self.tuning.rms_threshold}"
        )

        kwargs: dict[str, Any] = {
            "device": LOCKED_DEVICE,
            "compute_type": LOCKED_COMPUTE_TYPE,
            "local_files_only": True,
        }
        if download_root is not None:
            kwargs["download_root"] = download_root

        return WhisperModel(model_ref, **kwargs)

    def load_model_local_only(self) -> bool:
        deps_ok, dep_err = check_runtime_dependencies()
        if not deps_ok:
            emit_error(
                "STT_RUNTIME_MISSING",
                "Engine faster-whisper belum siap",
                f"Dependensi worker lokal bermasalah: {dep_err}. Pastikan paket di src-tauri/stt-worker/requirements.txt sudah terpasang.",
                model=self.model_name,
            )
            return False

        os.makedirs(self.models_dir, exist_ok=True)
        model_sources = self._resolve_model_sources()

        emit_status(
            "loading_model",
            f"Memuat model lokal Whisper \"{self.model_name}\" (CPU · int8)...",
            model=self.model_name,
            device=LOCKED_DEVICE,
            compute_type=LOCKED_COMPUTE_TYPE,
        )

        last_exc: Optional[Exception] = None
        last_trace: str = ""
        missing_across_sources = True

        for model_ref, download_root in model_sources:
            try:
                self.model = self.create_model(
                    model_ref=model_ref,
                    download_root=download_root,
                )
                self.device = LOCKED_DEVICE
                self.compute_type = LOCKED_COMPUTE_TYPE
                try:
                    self.transcribe_supported_params = set(
                        inspect.signature(self.model.transcribe).parameters.keys()
                    )
                except Exception:
                    self.transcribe_supported_params = set()

                log_diag("STT model loaded successfully")
                log_diag(
                    f"Loaded source={model_ref} root={download_root} device={self.device} compute_type={self.compute_type}"
                )

                emit_status(
                    "ready",
                    f"STT siap ({self.model_name} · CPU · int8)",
                    model=self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                )
                emit_status(
                    "listening",
                    f"Mendengarkan ({self.language}) · {self.model_name} · CPU · int8",
                    model=self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                )
                return True
            except Exception as exc:
                err_str = str(exc).lower()
                if is_model_missing_error(err_str):
                    continue
                missing_across_sources = False
                last_exc = exc
                last_trace = traceback.format_exc()
                log_diag(
                    f"WhisperModel creation failed (device={self.device}, compute_type={self.compute_type}, model={self.model_name}): {type(exc).__name__}: {exc}\n{last_trace}"
                )
                break

        if missing_across_sources:
            emit_error(
                "MODEL_NOT_FOUND",
                f"Model Whisper \"{self.model_name}\" belum tersedia",
                f"Model lokal \"{self.model_name}\" belum ditemukan di \"{self.models_dir}\" maupun cache HuggingFace lokal. Klik Unduh Model Lokal untuk mengunduhnya dengan tampilan progres.",
                model=self.model_name,
            )
            return False

        exc_detail = (
            f"{type(last_exc).__name__}: {last_exc}"
            if last_exc is not None
            else "Kesalahan tidak diketahui"
        )
        emit_error(
            "STT_LOAD_FAILED",
            "Gagal memuat model STT lokal",
            f"Gagal membuat WhisperModel (model={self.model_name}, device={self.device}, compute_type={self.compute_type}): {exc_detail}",
            model=self.model_name,
        )
        return False

    def on_audio_chunk(
        self,
        pcm_f32: Any,
        audio_capture_ms: int,
        rust_sent_at_ms: int,
    ) -> None:
        """
        Called immediately from stdin reader thread; never blocks on Whisper.
        Maintains utterance speech/silence state and coalesces partial triggers.
        """
        import numpy as np

        if pcm_f32.size == 0:
            return

        rms = float(np.sqrt(np.mean(np.square(pcm_f32))))
        min_partial_samples = int((self.tuning.min_inference_audio_ms / 1000.0) * self.sample_rate)
        min_final_samples = int(0.25 * self.sample_rate)
        silence_finalize_samples = int((self.tuning.silence_duration_ms / 1000.0) * self.sample_rate)
        max_utterance_samples = int((self.tuning.max_utterance_ms / 1000.0) * self.sample_rate)
        partial_interval_s = self.tuning.partial_interval_ms / 1000.0

        now_mono = time.monotonic()
        now_ms = now_epoch_ms()
        effective_rust_sent_ms = rust_sent_at_ms if rust_sent_at_ms > 0 else now_ms

        with self.buffer_lock:
            if rms >= self.tuning.rms_threshold:
                if not self.in_speech:
                    self.in_speech = True
                    self.segment_id = uuid.uuid4().hex[:10]
                    self.speech_chunks = list(self.pre_roll)
                    self.speech_samples = sum(c.size for c in self.speech_chunks)
                    self.last_partial_scheduled_mono = 0.0
                    self.last_partial_text = ""
                self.silence_samples = 0
                self.speech_chunks.append(pcm_f32)
                self.speech_samples += pcm_f32.size
                self.newest_audio_capture_ms = max(1, audio_capture_ms)
                self.newest_rust_sent_at_ms = effective_rust_sent_ms
            elif self.in_speech:
                self.speech_chunks.append(pcm_f32)
                self.speech_samples += pcm_f32.size
                self.silence_samples += pcm_f32.size
            else:
                self.pre_roll.append(pcm_f32)
                return

            should_finalize = (
                self.silence_samples >= silence_finalize_samples
                or self.speech_samples >= max_utterance_samples
            )

            if should_finalize:
                if self.speech_samples >= min_final_samples and self.speech_chunks:
                    final_audio = np.concatenate(self.speech_chunks)
                    self.final_queue.append(
                        FinalJob(
                            segment_id=self.segment_id,
                            audio=final_audio,
                            audio_capture_ms=self.newest_audio_capture_ms,
                            rust_sent_at_ms=self.newest_rust_sent_at_ms or effective_rust_sent_ms,
                            trigger_at_ms=now_ms,
                        )
                    )
                    self.finalized_segments.add(self.segment_id)
                self.in_speech = False
                self.speech_chunks = []
                self.speech_samples = 0
                self.silence_samples = 0
                self.partial_trigger = None
                self.pre_roll.clear()
                self.wake_event.set()
            elif (
                self.speech_samples >= min_partial_samples
                and (now_mono - self.last_partial_scheduled_mono) >= partial_interval_s
                and (now_mono - self.last_infer_finished_mono) >= 0.10
            ):
                self.last_partial_scheduled_mono = now_mono
                # Latest-audio coalescing: overwrite older unstarted partial trigger
                self.partial_trigger = PartialTrigger(
                    segment_id=self.segment_id,
                    audio_capture_ms=self.newest_audio_capture_ms,
                    rust_sent_at_ms=self.newest_rust_sent_at_ms or effective_rust_sent_ms,
                    trigger_at_ms=now_ms,
                )
                self.wake_event.set()

    def _run_transcribe(
        self, audio: Any, beam_size: int, use_vad_filter: bool
    ) -> tuple[str, int, int, float, float, int]:
        processed, rms, peak = preprocess_audio_for_whisper(
            audio,
            sample_rate=self.sample_rate,
            silence_gate=self.tuning.rms_threshold * 0.65,
        )
        if processed.size < int(0.20 * self.sample_rate) or rms < 0.0015:
            return "", 0, 0, rms, peak, 0

        kwargs: dict[str, Any] = {
            "language": self.language,  # Explicit language (e.g. 'id'), never auto-detect per chunk
            "task": "transcribe",
            "beam_size": beam_size,
            "best_of": 1,
            "temperature": 0.0,
            "vad_filter": use_vad_filter,
            "condition_on_previous_text": False,
            "without_timestamps": True,
            "word_timestamps": False,
            "initial_prompt": None,
            "patience": 1.0,
        }
        if "repetition_penalty" in self.transcribe_supported_params:
            kwargs["repetition_penalty"] = 1.12
        if "no_repeat_ngram_size" in self.transcribe_supported_params:
            kwargs["no_repeat_ngram_size"] = 3
        if use_vad_filter:
            kwargs["vad_parameters"] = {
                "min_silence_duration_ms": 250,
                "speech_pad_ms": 100,
            }

        segments_iter, _info = self.model.transcribe(processed, **kwargs)
        parts: list[str] = []
        seg_count = 0
        token_count = 0
        for seg in segments_iter:
            seg_count += 1
            tokens = getattr(seg, "tokens", None)
            if tokens is not None:
                token_count += len(tokens)
            txt = (seg.text or "").strip()
            if txt:
                parts.append(txt)

        text = deduplicate_transcript_text(" ".join(parts))
        sent_dur_ms = int((processed.size * 1000) / self.sample_rate)
        return text, seg_count, token_count, rms, peak, sent_dur_ms

    def transcribe_partial(
        self, audio: Any
    ) -> tuple[str, int, int, float, float, int]:
        self.device = LOCKED_DEVICE
        self.compute_type = LOCKED_COMPUTE_TYPE
        log_diag(f"PARTIAL STT device={self.device} compute_type={self.compute_type}")
        return self._run_transcribe(audio, beam_size=1, use_vad_filter=False)

    def transcribe_final(
        self, audio: Any
    ) -> tuple[str, int, int, float, float, int]:
        self.device = LOCKED_DEVICE
        self.compute_type = LOCKED_COMPUTE_TYPE
        log_diag(f"FINAL STT device={self.device} compute_type={self.compute_type}")
        return self._run_transcribe(audio, beam_size=2, use_vad_filter=True)

    def _emit_transcript_with_metrics(
        self,
        segment_id: str,
        text: str,
        is_final: bool,
        audio_capture_ms: int,
        rust_sent_at_ms: int,
        trigger_at_ms: int,
        infer_start_ms: int,
        infer_end_ms: int,
        audio_window_ms: int,
        rms: float,
        peak: float,
        seg_count: int,
        token_count: int,
    ) -> None:
        buffer_wait_ms = max(0, trigger_at_ms - rust_sent_at_ms) if rust_sent_at_ms > 0 else 0
        partial_queue_wait_ms = max(0, infer_start_ms - trigger_at_ms)
        whisper_inference_ms = max(0, infer_end_ms - infer_start_ms)
        worker_total_ms = (
            audio_capture_ms
            + buffer_wait_ms
            + partial_queue_wait_ms
            + whisper_inference_ms
        )

        kind = "final" if is_final else "partial"
        log_diag(
            f"STT latency: {worker_total_ms} ms | kind={kind} | "
            f"model={self.model_name} device={self.device} compute_type={self.compute_type} lang={self.language} | "
            f"audio_capture_ms={audio_capture_ms} buffer_wait_ms={buffer_wait_ms} "
            f"partial_queue_wait_ms={partial_queue_wait_ms} whisper_inference_ms={whisper_inference_ms} | "
            f"mic={self.mic_sample_rate_hz}Hz/{self.mic_channels}ch audio_dur={audio_window_ms}ms "
            f"rms={rms:.4f} peak={peak:.4f} segs={seg_count} tokens={token_count}"
        )

        emit(
            {
                "type": "transcript",
                "segmentId": segment_id,
                "text": text,
                "isFinal": is_final,
                "language": self.language,
                "timestampMs": infer_end_ms,
                "metrics": {
                    "audioCaptureMs": audio_capture_ms,
                    "bufferWaitMs": buffer_wait_ms,
                    "partialQueueWaitMs": partial_queue_wait_ms,
                    "whisperInferenceMs": whisper_inference_ms,
                    "workerTotalMs": worker_total_ms,
                    "workerEmitAtMs": infer_end_ms,
                    "audioWindowMs": audio_window_ms,
                    "rms": round(rms, 4),
                    "peak": round(peak, 4),
                    "segmentCount": seg_count,
                    "tokenCount": token_count,
                    "micSampleRateHz": self.mic_sample_rate_hz,
                    "micChannels": self.mic_channels,
                    "model": self.model_name,
                },
            }
        )

    def run_inference_loop(self) -> None:
        import numpy as np

        max_partial_samples = int((self.tuning.max_partial_window_ms / 1000.0) * self.sample_rate)

        while not self.stop_event.is_set():
            self.wake_event.wait(timeout=0.05)
            self.wake_event.clear()

            while not self.stop_event.is_set():
                final_job: Optional[FinalJob] = None
                partial_job: Optional[PartialTrigger] = None
                partial_audio: Any = None

                with self.buffer_lock:
                    if self.final_queue:
                        final_job = self.final_queue.popleft()
                    elif self.partial_trigger is not None and self.in_speech and self.speech_chunks:
                        partial_job = self.partial_trigger
                        self.partial_trigger = None
                        joined = np.concatenate(self.speech_chunks)
                        if joined.size > max_partial_samples:
                            partial_audio = joined[-max_partial_samples:]
                        else:
                            partial_audio = joined

                if final_job is None and partial_job is None:
                    break

                if final_job is not None:
                    emit_status(
                        "transcribing",
                        "Menyelesaikan transkrip...",
                        model=self.model_name,
                        device=self.device,
                        compute_type=self.compute_type,
                    )
                    infer_start_ms = now_epoch_ms()
                    try:
                        text, seg_count, token_count, rms, peak, sent_dur_ms = (
                            self.transcribe_final(final_job.audio)
                        )
                        infer_end_ms = now_epoch_ms()
                        self.last_infer_finished_mono = time.monotonic()
                        if text:
                            self._emit_transcript_with_metrics(
                                segment_id=final_job.segment_id,
                                text=text,
                                is_final=True,
                                audio_capture_ms=final_job.audio_capture_ms,
                                rust_sent_at_ms=final_job.rust_sent_at_ms,
                                trigger_at_ms=final_job.trigger_at_ms,
                                infer_start_ms=infer_start_ms,
                                infer_end_ms=infer_end_ms,
                                audio_window_ms=sent_dur_ms,
                                rms=rms,
                                peak=peak,
                                seg_count=seg_count,
                                token_count=token_count,
                            )
                    except Exception as exc:
                        log_diag(f"Final inference traceback:\n{traceback.format_exc()}")
                        emit_error(
                            "STT_INFERENCE_FAILED",
                            "Gagal mentranskripsi audio",
                            f"Terjadi kesalahan saat inferensi final ({self.device}/{self.compute_type}, model={self.model_name}): {type(exc).__name__}: {exc}",
                            model=self.model_name,
                        )
                        return

                    emit_status(
                        "listening",
                        f"Mendengarkan ({self.language}) · {self.model_name} · CPU · int8",
                        model=self.model_name,
                        device=self.device,
                        compute_type=self.compute_type,
                    )
                    continue

                if partial_job is not None and partial_audio is not None:
                    emit_status(
                        "transcribing",
                        "Mentranskripsi suara...",
                        model=self.model_name,
                        device=self.device,
                        compute_type=self.compute_type,
                    )
                    infer_start_ms = now_epoch_ms()
                    try:
                        text, seg_count, token_count, rms, peak, sent_dur_ms = (
                            self.transcribe_partial(partial_audio)
                        )
                        infer_end_ms = now_epoch_ms()
                        self.last_infer_finished_mono = time.monotonic()
                        if text:
                            with self.buffer_lock:
                                already_finalized = partial_job.segment_id in self.finalized_segments
                                text_changed = text != self.last_partial_text
                                if not already_finalized and text_changed:
                                    self.last_partial_text = text
                            if not already_finalized and text_changed:
                                self._emit_transcript_with_metrics(
                                    segment_id=partial_job.segment_id,
                                    text=text,
                                    is_final=False,
                                    audio_capture_ms=partial_job.audio_capture_ms,
                                    rust_sent_at_ms=partial_job.rust_sent_at_ms,
                                    trigger_at_ms=partial_job.trigger_at_ms,
                                    infer_start_ms=infer_start_ms,
                                    infer_end_ms=infer_end_ms,
                                    audio_window_ms=sent_dur_ms,
                                    rms=rms,
                                    peak=peak,
                                    seg_count=seg_count,
                                    token_count=token_count,
                                )
                    except Exception as exc:
                        log_diag(f"Partial inference traceback:\n{traceback.format_exc()}")
                        emit_error(
                            "STT_INFERENCE_FAILED",
                            "Gagal mentranskripsi audio",
                            f"Terjadi kesalahan saat inferensi parsial ({self.device}/{self.compute_type}, model={self.model_name}): {type(exc).__name__}: {exc}",
                            model=self.model_name,
                        )
                        return

        # Flush remaining buffered speech cleanly on stop
        remaining_audio = None
        remaining_seg = ""
        remaining_cap = 50
        remaining_sent = 0
        with self.buffer_lock:
            if self.in_speech and self.speech_samples >= int(0.30 * self.sample_rate) and self.speech_chunks:
                remaining_audio = np.concatenate(self.speech_chunks)
                remaining_seg = self.segment_id
                remaining_cap = self.newest_audio_capture_ms
                remaining_sent = self.newest_rust_sent_at_ms
                self.in_speech = False
                self.speech_chunks = []

        if remaining_audio is not None and self.model is not None:
            infer_start_ms = now_epoch_ms()
            try:
                text, seg_count, token_count, rms, peak, sent_dur_ms = (
                    self.transcribe_final(remaining_audio)
                )
                infer_end_ms = now_epoch_ms()
                if text:
                    self._emit_transcript_with_metrics(
                        segment_id=remaining_seg,
                        text=text,
                        is_final=True,
                        audio_capture_ms=remaining_cap,
                        rust_sent_at_ms=remaining_sent,
                        trigger_at_ms=infer_start_ms,
                        infer_start_ms=infer_start_ms,
                        infer_end_ms=infer_end_ms,
                        audio_window_ms=sent_dur_ms,
                        rms=rms,
                        peak=peak,
                        seg_count=seg_count,
                        token_count=token_count,
                    )
            except Exception:
                pass


def run_worker_stdio() -> int:
    log_diag(
        f"STT worker started (python={sys.executable}, device={LOCKED_DEVICE}, compute_type={LOCKED_COMPUTE_TYPE})"
    )
    session: Optional[StreamingSttSession] = None
    worker_thread: Optional[threading.Thread] = None

    try:
        import numpy as np
    except Exception as exc:
        emit_error(
            "STT_RUNTIME_MISSING",
            "Dependensi Python STT tidak lengkap",
            f"Gagal mengimpor numpy ({type(exc).__name__}: {exc}) pada interpreter {sys.executable}.",
        )
        return 1

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue

            try:
                cmd = json.loads(line)
            except json.JSONDecodeError:
                continue

            cmd_type = cmd.get("type")

            if cmd_type == "init":
                model_name = str(cmd.get("model") or "base")
                language = str(cmd.get("language") or "id")
                models_dir = str(cmd.get("modelsDir") or "./models")
                mic_sample_rate_hz = int(cmd.get("micSampleRateHz") or 16000)
                mic_channels = int(cmd.get("micChannels") or 1)
                requested_dev = str(cmd.get("device") or LOCKED_DEVICE).strip().lower()
                requested_ct = str(cmd.get("computeType") or LOCKED_COMPUTE_TYPE).strip().lower()
                if requested_dev != LOCKED_DEVICE or requested_ct != LOCKED_COMPUTE_TYPE:
                    log_diag(
                        f"Ignoring non-CPU-INT8 request ({requested_dev}/{requested_ct}); enforcing device={LOCKED_DEVICE} compute_type={LOCKED_COMPUTE_TYPE}"
                    )

                tuning = RealtimeTuning.from_init(cmd.get("realtimeTuning"))
                session = StreamingSttSession(
                    model_name=model_name,
                    language=language,
                    models_dir=models_dir,
                    mic_sample_rate_hz=mic_sample_rate_hz,
                    mic_channels=mic_channels,
                    tuning=tuning,
                )
                if not session.load_model_local_only():
                    return 1

                worker_thread = threading.Thread(
                    target=session.run_inference_loop,
                    name="faster-whisper-inference",
                    daemon=True,
                )
                worker_thread.start()

            elif cmd_type == "audio" and session is not None:
                b64 = cmd.get("pcmB64")
                if not b64:
                    continue
                raw_bytes = base64.b64decode(b64)
                pcm_i16 = np.frombuffer(raw_bytes, dtype=np.int16)
                pcm_f32 = pcm_i16.astype(np.float32) / 32768.0
                audio_capture_ms = int(cmd.get("audioCaptureMs") or 50)
                rust_sent_at_ms = int(cmd.get("rustSentAtMs") or 0)
                session.on_audio_chunk(pcm_f32, audio_capture_ms, rust_sent_at_ms)

            elif cmd_type == "set_language" and session is not None:
                new_lang = str(cmd.get("language") or "id")
                session.language = new_lang
                emit_status(
                    "listening",
                    f"Mendengarkan ({new_lang}) · {session.model_name} · CPU · int8",
                    model=session.model_name,
                    device=session.device,
                    compute_type=session.compute_type,
                )

            elif cmd_type == "stop":
                log_diag("STT worker stopping cleanly via stop command")
                if session is not None:
                    session.stop_event.set()
                    session.wake_event.set()
                if worker_thread is not None:
                    worker_thread.join(timeout=3.0)
                return 0
    except Exception as exc:
        log_diag(f"Unhandled worker exception: {traceback.format_exc()}")
        emit_error(
            "STT_WORKER_EXITED",
            "Worker faster-whisper mengalami error tak terduga",
            f"Exception di worker STT: {type(exc).__name__}: {exc}",
            model=session.model_name if session else None,
        )
        return 1

    if session is not None:
        session.stop_event.set()
        session.wake_event.set()
    if worker_thread is not None:
        worker_thread.join(timeout=2.0)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sayra faster-whisper local worker")
    parser.add_argument("--download-model", type=str, default="")
    parser.add_argument("--models-dir", type=str, default="./models")
    parser.add_argument("--device", type=str, default=LOCKED_DEVICE)
    parser.add_argument("--compute-type", type=str, default=LOCKED_COMPUTE_TYPE)
    args = parser.parse_args()

    if args.download_model:
        return download_model_explicitly(args.download_model, args.models_dir)

    if args.device.strip().lower() != LOCKED_DEVICE or args.compute_type.strip().lower() != LOCKED_COMPUTE_TYPE:
        log_diag(
            f"CLI override ({args.device}/{args.compute_type}) ignored; enforcing device={LOCKED_DEVICE} compute_type={LOCKED_COMPUTE_TYPE}"
        )

    return run_worker_stdio()


if __name__ == "__main__":
    sys.exit(main())
