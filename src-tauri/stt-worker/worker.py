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
import subprocess
import sys
import threading
import time
import traceback
import uuid
from typing import Any, Optional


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
        return False, f"numpy tidak dapat dimuat ({exc})"

    try:
        import faster_whisper  # noqa: F401
    except Exception as exc:
        return False, f"faster-whisper tidak dapat dimuat ({exc})"

    return True, None


def probe_cuda_safely() -> tuple[bool, list[str], str]:
    """
    Probe CUDA support in an isolated short-lived subprocess so a broken native
    CUDA/cuBLAS/cuDNN DLL on Windows can NEVER crash the main STT worker process.
    """
    probe_code = (
        "import json, ctranslate2\n"
        "cnt = ctranslate2.get_cuda_device_count()\n"
        "types = sorted(list(ctranslate2.get_supported_compute_types('cuda'))) if cnt > 0 else []\n"
        "print(json.dumps({'count': cnt, 'types': types}))\n"
    )
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 5,
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        proc = subprocess.run([sys.executable, "-c", probe_code], **kwargs)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            return False, [], f"CUDA probe exit {proc.returncode}: {err or 'native DLL error'}"

        data = json.loads((proc.stdout or "").strip() or "{}")
        count = int(data.get("count", 0))
        types = [str(t) for t in data.get("types", [])]
        if count <= 0:
            return False, [], "GPU CUDA tidak terdeteksi (count=0)"
        if not types:
            return False, [], "GPU CUDA terdeteksi, tetapi tidak ada compute_type yang didukung"
        return True, types, f"CUDA tersedia ({count} GPU, types={types})"
    except Exception as exc:
        return False, [], f"Deteksi CUDA gagal ({exc})"


def build_backend_candidates(preferred_device: str = "auto") -> tuple[list[tuple[str, str]], list[str]]:
    """
    Build ordered (device, compute_type) candidates safe for runtime:
    - Never requests float16 on CPU.
    - On CPU-only systems, selects ("cpu", "int8") directly, with ("cpu", "float32") fallback.
    - Verifies CUDA in an isolated subprocess before attempting CUDA candidates.
    """
    candidates: list[tuple[str, str]] = []
    notes: list[str] = []

    if preferred_device != "cpu":
        cuda_ok, cuda_types, cuda_note = probe_cuda_safely()
        notes.append(cuda_note)
        log_diag(cuda_note)
        if cuda_ok:
            for ct in ("float16", "int8_float16", "int8", "float32"):
                if ct in cuda_types:
                    candidates.append(("cuda", ct))
    else:
        notes.append("Konfigurasi memilih mode CPU.")

    # Safe CPU candidates (NEVER float16 or int8_float16 on CPU)
    try:
        import ctranslate2  # type: ignore

        supported_cpu = set(ctranslate2.get_supported_compute_types("cpu"))
        for ct in ("int8", "int8_float32", "float32"):
            if ct in supported_cpu:
                candidates.append(("cpu", ct))
    except Exception as exc:
        notes.append(f"Query compute_type CPU fallback ({exc}); menggunakan int8/float32.")

    if not any(dev == "cpu" for dev, _ in candidates):
        candidates.extend([("cpu", "int8"), ("cpu", "float32")])

    # Ensure ("cpu", "int8") is always tried before ("cpu", "float32")
    ordered: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pair in candidates:
        if pair[0] == "cpu" and pair[1] in ("float16", "bfloat16", "int8_float16"):
            continue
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
        or "unable to open file 'model.bin'" in err_str
    )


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
        emit_error(
            "MODEL_DOWNLOAD_FAILED",
            "Gagal mengunduh model Whisper",
            f"Unduhan model \"{model_name}\" gagal: {exc}. Periksa koneksi internet lalu coba lagi.",
            model=model_name,
        )
        return 1


class StreamingSttSession:
    def __init__(
        self,
        model_name: str,
        language: str,
        models_dir: str,
        preferred_device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.language = language or "id"
        self.models_dir = models_dir
        self.preferred_device = preferred_device or "auto"
        self.sample_rate = 16000
        self.audio_queue: queue.Queue[Optional[Any]] = queue.Queue(maxsize=256)
        self.stop_event = threading.Event()
        self.model: Any = None
        self.device: str = "cpu"
        self.compute_type: str = "int8"

    def _resolve_model_sources(self) -> list[tuple[str, Optional[str]]]:
        """
        Check local model locations strictly with local_files_only=True:
        1. Dedicated Sayra models_dir/<model_name>
        2. Sayra models_dir HuggingFace cache
        3. Default system HuggingFace cache (in case model was cached locally before)
        """
        sources: list[tuple[str, Optional[str]]] = []
        direct_subdir = os.path.join(self.models_dir, self.model_name)
        if os.path.isdir(direct_subdir) and os.listdir(direct_subdir):
            sources.append((direct_subdir, self.models_dir))
        sources.append((self.model_name, self.models_dir))
        sources.append((self.model_name, None))
        return sources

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

        from faster_whisper import WhisperModel  # type: ignore

        os.makedirs(self.models_dir, exist_ok=True)
        candidates, probe_notes = build_backend_candidates(self.preferred_device)
        model_sources = self._resolve_model_sources()
        attempt_failures: list[str] = list(probe_notes)

        log_diag(f"STT model: {self.model_name}")
        log_diag(f"STT models_dir: {self.models_dir}")
        log_diag(f"STT backend candidates: {candidates}")

        saw_backend_failure = False

        for device, compute_type in candidates:
            emit_status(
                "loading_model",
                f"Memuat model lokal Whisper \"{self.model_name}\" ({device.upper()} · {compute_type})...",
                model=self.model_name,
                device=device,
                compute_type=compute_type,
            )
            log_diag(f"Trying STT device: {device}, STT compute_type: {compute_type}")

            missing_across_sources = True
            last_backend_exc: Optional[Exception] = None

            for model_ref, download_root in model_sources:
                try:
                    kwargs: dict[str, Any] = {
                        "device": device,
                        "compute_type": compute_type,
                        "local_files_only": True,
                    }
                    if download_root is not None:
                        kwargs["download_root"] = download_root

                    self.model = WhisperModel(model_ref, **kwargs)
                    self.device = device
                    self.compute_type = compute_type

                    log_diag(f"STT device: {device}")
                    log_diag(f"STT compute_type: {compute_type}")
                    log_diag(f"STT model: {self.model_name}")
                    log_diag(f"STT model loaded successfully from: {model_ref} (root={download_root})")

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
                        continue
                    missing_across_sources = False
                    last_backend_exc = exc
                    break

            if missing_across_sources and not saw_backend_failure:
                emit_error(
                    "MODEL_NOT_FOUND",
                    f"Model Whisper \"{self.model_name}\" belum tersedia",
                    f"Model lokal \"{self.model_name}\" belum ditemukan di \"{self.models_dir}\" maupun cache HuggingFace lokal. Klik Unduh Model Lokal untuk mengunduhnya dengan tampilan progres.",
                    model=self.model_name,
                )
                return False

            if last_backend_exc is not None:
                saw_backend_failure = True
                msg = f"{device}/{compute_type}: {last_backend_exc}"
                attempt_failures.append(msg)
                log_diag(f"Backend candidate failed -> {msg}")

        emit_error(
            "STT_LOAD_FAILED",
            "Gagal memuat model STT lokal",
            f"Model \"{self.model_name}\" gagal dimuat pada semua backend yang dicoba ({'; '.join(attempt_failures)}).",
            model=self.model_name,
        )
        return False

    def transcribe_buffer(self, audio: Any, is_final: bool) -> str:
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
        import numpy as np

        speech_chunks: list[np.ndarray] = []
        speech_samples = 0
        in_speech = False
        silence_samples = 0
        segment_id = uuid.uuid4().hex[:10]
        last_partial_at = 0.0
        last_partial_text = ""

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
                            f"Terjadi kesalahan saat inferensi faster-whisper ({self.device}/{self.compute_type}): {exc}",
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
                        f"Terjadi kesalahan saat inferensi parsial ({self.device}/{self.compute_type}): {exc}",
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
    log_diag(f"STT worker started (python={sys.executable})")
    session: Optional[StreamingSttSession] = None
    worker_thread: Optional[threading.Thread] = None

    try:
        import numpy as np
    except Exception as exc:
        emit_error(
            "STT_RUNTIME_MISSING",
            "Dependensi Python STT tidak lengkap",
            f"Gagal mengimpor numpy ({exc}) pada interpreter {sys.executable}.",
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
                preferred_device = str(cmd.get("device") or "auto")

                session = StreamingSttSession(
                    model_name=model_name,
                    language=language,
                    models_dir=models_dir,
                    preferred_device=preferred_device,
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
                try:
                    session.audio_queue.put_nowait(pcm_f32)
                except queue.Full:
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
                log_diag("STT worker stopping cleanly via stop command")
                if session is not None:
                    session.stop_event.set()
                    try:
                        session.audio_queue.put_nowait(None)
                    except queue.Full:
                        pass
                if worker_thread is not None:
                    worker_thread.join(timeout=3.0)
                return 0
    except Exception as exc:
        log_diag(f"Unhandled worker exception: {traceback.format_exc()}")
        emit_error(
            "STT_WORKER_EXITED",
            "Worker faster-whisper mengalami error tak terduga",
            f"Exception di worker STT: {exc}",
            model=session.model_name if session else None,
        )
        return 1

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
