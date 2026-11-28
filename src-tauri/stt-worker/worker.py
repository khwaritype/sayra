#!/usr/bin/env python3
"""
Sayra Local STT Worker (faster-whisper)
Reads 16kHz mono PCM chunks via stdin JSONL and emits partial/final transcripts via stdout JSONL.
Zero external audio transmission: all inference runs locally on the user's machine.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import sys
import threading
import time
import uuid
from typing import Any, Optional

import numpy as np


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
    payload: dict[str, Any] = {
        "type": "error",
        "code": code,
        "title": title,
        "message": message,
    }
    if model:
        payload["model"] = model
    emit(payload)


def build_backend_candidates() -> tuple[list[tuple[str, str]], list[str]]:
    """
    Build ordered (device, compute_type) candidates that are genuinely supported
    by CTranslate2 at runtime.
    - Never requests float16 on CPU.
    - Verifies CUDA device count + supported CUDA compute types before proposing CUDA.
    - Falls back safely to CPU (int8 -> int8_float32 -> float32).
    """
    candidates: list[tuple[str, str]] = []
    notes: list[str] = []

    try:
        import ctranslate2  # type: ignore
    except Exception as exc:
        notes.append(f"CTranslate2 tidak dapat diimpor ({exc}); fallback ke CPU default.")
        return [("cpu", "int8"), ("cpu", "float32")], notes

    # 1. Probe CUDA only if device count > 0 and compute types query succeeds
    try:
        cuda_count = ctranslate2.get_cuda_device_count()
    except Exception as exc:
        cuda_count = 0
        notes.append(f"Deteksi CUDA gagal ({exc}); menggunakan CPU.")

    if cuda_count > 0:
        try:
            supported_cuda = set(ctranslate2.get_supported_compute_types("cuda"))
            for ct in ("float16", "int8_float16", "int8", "float32"):
                if ct in supported_cuda:
                    candidates.append(("cuda", ct))
            if not any(dev == "cuda" for dev, _ in candidates):
                notes.append(
                    f"CUDA terdeteksi ({cuda_count} GPU), tetapi tidak ada compute_type kompatibel ({sorted(supported_cuda)})."
                )
        except Exception as exc:
            notes.append(
                f"CUDA terdeteksi ({cuda_count} GPU), tetapi backend CUDA tidak siap ({exc}); beralih ke CPU."
            )
    else:
        notes.append("GPU CUDA tidak terdeteksi; memilih mode CPU.")

    # 2. Always append safe CPU candidates (NEVER float16 / int8_float16)
    try:
        supported_cpu = set(ctranslate2.get_supported_compute_types("cpu"))
        for ct in ("int8", "int8_float32", "float32"):
            if ct in supported_cpu:
                candidates.append(("cpu", ct))
    except Exception as exc:
        notes.append(f"Query compute_type CPU gagal ({exc}); mencoba int8/float32.")

    if not any(dev == "cpu" for dev, _ in candidates):
        candidates.extend([("cpu", "int8"), ("cpu", "float32")])

    # Deduplicate while preserving priority order
    seen: set[tuple[str, str]] = set()
    ordered: list[tuple[str, str]] = []
    for pair in candidates:
        if pair not in seen:
            seen.add(pair)
            ordered.append(pair)

    return ordered, notes


def is_model_missing_error(err_str: str) -> bool:
    return (
        "local_files_only" in err_str
        or "not found" in err_str
        or "cannot find" in err_str
        or "entry not found" in err_str
        or "no such file" in err_str
        or "does not appear to have a file" in err_str
    )


def check_faster_whisper_installed() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def download_model_explicitly(model_name: str, models_dir: str) -> int:
    """
    Runs ONLY when the user explicitly requests downloading a missing local model.
    Emits progress updates so downloads never happen silently.
    """
    if not check_faster_whisper_installed():
        emit_error(
            "STT_RUNTIME_MISSING",
            "Engine faster-whisper belum terpasang",
            "Paket Python faster-whisper belum ditemukan. Jalankan pip install -r src-tauri/stt-worker/requirements.txt terlebih dahulu.",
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
        emit_error(
            "MODEL_DOWNLOAD_FAILED",
            "Gagal mengunduh model Whisper",
            f"Unduhan model \"{model_name}\" gagal: {exc}. Periksa koneksi internet lalu coba lagi.",
            model=model_name,
        )
        return 1


class StreamingSttSession:
    def __init__(self, model_name: str, language: str, models_dir: str) -> None:
        self.model_name = model_name
        self.language = language or "id"
        self.models_dir = models_dir
        self.sample_rate = 16000
        self.audio_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=256)
        self.stop_event = threading.Event()
        self.model: Any = None
        self.device: str = "cpu"
        self.compute_type: str = "int8"

    def load_model_local_only(self) -> bool:
        if not check_faster_whisper_installed():
            emit_error(
                "STT_RUNTIME_MISSING",
                "faster-whisper belum terpasang",
                "Library faster-whisper belum tersedia di environment Python lokal. Install requirements worker atau gunakan binary worker terbundel.",
                model=self.model_name,
            )
            return False

        from faster_whisper import WhisperModel  # type: ignore

        os.makedirs(self.models_dir, exist_ok=True)
        local_subdir = os.path.join(self.models_dir, self.model_name)
        model_ref = local_subdir if os.path.isdir(local_subdir) else self.model_name
        candidates, probe_notes = build_backend_candidates()
        attempt_failures: list[str] = list(probe_notes)

        for device, compute_type in candidates:
            emit_status(
                "loading_model",
                f"Memuat model lokal Whisper \"{self.model_name}\" ({device.upper()} · {compute_type})...",
                model=self.model_name,
                device=device,
                compute_type=compute_type,
            )

            try:
                # Strict local_files_only=True guarantees Sayra NEVER downloads models silently.
                self.model = WhisperModel(
                    model_ref,
                    device=device,
                    compute_type=compute_type,
                    download_root=self.models_dir,
                    local_files_only=True,
                )
                self.device = device
                self.compute_type = compute_type

                backend_tag = f"{device.upper()} · {compute_type}"
                fallback_note = ""
                if device == "cpu":
                    cuda_failure = next(
                        (n for n in attempt_failures if n.startswith("cuda/")),
                        None,
                    )
                    if cuda_failure:
                        fallback_note = f" (Fallback dari CUDA: {cuda_failure})"

                emit_status(
                    "ready",
                    f"STT siap ({self.model_name} · {backend_tag}){fallback_note}",
                    model=self.model_name,
                    device=device,
                    compute_type=compute_type,
                )
                emit_status(
                    "listening",
                    f"Mendengarkan ({self.language}) · {self.model_name} · {backend_tag}",
                    model=self.model_name,
                    device=device,
                    compute_type=compute_type,
                )
                return True
            except Exception as exc:
                err_str = str(exc).lower()
                if is_model_missing_error(err_str):
                    emit_error(
                        "MODEL_NOT_FOUND",
                        f"Model Whisper \"{self.model_name}\" belum tersedia",
                        f"Model lokal \"{self.model_name}\" belum ada di \"{self.models_dir}\". Klik Unduh Model Lokal untuk mengunduhnya dengan tampilan progres.",
                        model=self.model_name,
                    )
                    return False

                attempt_failures.append(f"{device}/{compute_type}: {exc}")

        emit_error(
            "STT_LOAD_FAILED",
            "Gagal memuat model STT lokal",
            f"Model \"{self.model_name}\" gagal dimuat pada semua backend yang dicoba ({'; '.join(attempt_failures)}).",
            model=self.model_name,
        )
        return False

    def transcribe_buffer(self, audio: np.ndarray, is_final: bool) -> str:
        beam_size = 2 if is_final else 1
        segments, _info = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=beam_size,
            best_of=1,
            temperature=0.0,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 350,
                "speech_pad_ms": 150,
            },
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        return " ".join(parts).strip()

    def run_inference_loop(self) -> None:
        speech_chunks: list[np.ndarray] = []
        speech_samples = 0
        in_speech = False
        silence_samples = 0
        segment_id = uuid.uuid4().hex[:10]
        last_partial_at = 0.0
        last_partial_text = ""

        # Tuned thresholds for 16kHz float32 speech detection & chunked streaming
        rms_threshold = 0.012
        min_partial_samples = int(0.65 * self.sample_rate)
        silence_finalize_samples = int(0.65 * self.sample_rate)
        max_utterance_samples = int(12.0 * self.sample_rate)
        partial_interval_s = 0.55

        while not self.stop_event.is_set():
            try:
                chunk = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if chunk is None:
                break

            rms = float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size > 0 else 0.0

            if rms >= rms_threshold:
                if not in_speech:
                    in_speech = True
                    segment_id = uuid.uuid4().hex[:10]
                    last_partial_text = ""
                silence_samples = 0
                speech_chunks.append(chunk)
                speech_samples += chunk.size
            elif in_speech:
                speech_chunks.append(chunk)
                speech_samples += chunk.size
                silence_samples += chunk.size

            if not in_speech:
                continue

            now = time.monotonic()
            should_finalize = (
                silence_samples >= silence_finalize_samples
                or speech_samples >= max_utterance_samples
            )

            if should_finalize:
                if speech_samples >= int(0.35 * self.sample_rate):
                    emit_status(
                        "transcribing",
                        "Menyelesaikan transkrip...",
                        model=self.model_name,
                        device=self.device,
                        compute_type=self.compute_type,
                    )
                    audio_arr = np.concatenate(speech_chunks)
                    try:
                        text = self.transcribe_buffer(audio_arr, is_final=True)
                        if text:
                            emit(
                                {
                                    "type": "transcript",
                                    "segmentId": segment_id,
                                    "text": text,
                                    "isFinal": True,
                                    "language": self.language,
                                    "timestampMs": int(time.time() * 1000),
                                }
                            )
                    except Exception as exc:
                        emit_error(
                            "STT_INFERENCE_FAILED",
                            "Gagal mentranskripsi audio",
                            f"Terjadi kesalahan saat inferensi faster-whisper: {exc}",
                            model=self.model_name,
                        )
                        break

                speech_chunks = []
                speech_samples = 0
                silence_samples = 0
                in_speech = False
                last_partial_text = ""
                emit_status(
                    "listening",
                    f"Mendengarkan ({self.language}) · {self.model_name} · {self.device.upper()} · {self.compute_type}",
                    model=self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            elif (
                speech_samples >= min_partial_samples
                and (now - last_partial_at) >= partial_interval_s
            ):
                last_partial_at = now
                emit_status(
                    "transcribing",
                    "Mentranskripsi suara...",
                    model=self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                )
                audio_arr = np.concatenate(speech_chunks)
                try:
                    text = self.transcribe_buffer(audio_arr, is_final=False)
                    if text and text != last_partial_text:
                        last_partial_text = text
                        emit(
                            {
                                "type": "transcript",
                                "segmentId": segment_id,
                                "text": text,
                                "isFinal": False,
                                "language": self.language,
                                "timestampMs": int(time.time() * 1000),
                            }
                        )
                except Exception as exc:
                    emit_error(
                        "STT_INFERENCE_FAILED",
                        "Gagal mentranskripsi audio",
                        f"Terjadi kesalahan saat inferensi parsial: {exc}",
                        model=self.model_name,
                    )
                    break

        # Flush remaining buffered speech cleanly on stop
        if in_speech and speech_samples >= int(0.4 * self.sample_rate) and self.model is not None:
            audio_arr = np.concatenate(speech_chunks)
            try:
                text = self.transcribe_buffer(audio_arr, is_final=True)
                if text:
                    emit(
                        {
                            "type": "transcript",
                            "segmentId": segment_id,
                            "text": text,
                            "isFinal": True,
                            "language": self.language,
                            "timestampMs": int(time.time() * 1000),
                        }
                    )
            except Exception:
                pass


def run_worker_stdio() -> int:
    session: Optional[StreamingSttSession] = None
    worker_thread: Optional[threading.Thread] = None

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

            session = StreamingSttSession(model_name, language, models_dir)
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
            try:
                session.audio_queue.put_nowait(pcm_f32)
            except queue.Full:
                # Drop oldest frame under extreme CPU load to stay realtime
                try:
                    session.audio_queue.get_nowait()
                    session.audio_queue.put_nowait(pcm_f32)
                except queue.Empty:
                    pass

        elif cmd_type == "set_language" and session is not None:
            new_lang = str(cmd.get("language") or "id")
            session.language = new_lang
            emit_status(
                "listening",
                f"Mendengarkan ({new_lang}) · {session.model_name} · {session.device.upper()} · {session.compute_type}",
                model=session.model_name,
                device=session.device,
                compute_type=session.compute_type,
            )

        elif cmd_type == "stop":
            if session is not None:
                session.stop_event.set()
                try:
                    session.audio_queue.put_nowait(None)
                except queue.Full:
                    pass
            if worker_thread is not None:
                worker_thread.join(timeout=3.0)
            return 0

    if session is not None:
        session.stop_event.set()
        try:
            session.audio_queue.put_nowait(None)
        except queue.Full:
            pass
    if worker_thread is not None:
        worker_thread.join(timeout=2.0)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sayra faster-whisper local worker")
    parser.add_argument("--download-model", type=str, default="")
    parser.add_argument("--models-dir", type=str, default="./models")
    args = parser.parse_args()

    if args.download_model:
        return download_model_explicitly(args.download_model, args.models_dir)

    return run_worker_stdio()


if __name__ == "__main__":
    sys.exit(main())
