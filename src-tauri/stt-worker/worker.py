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


FORBIDDEN_BACKEND_PAIRS = {
    ("cuda", "float32"),
    ("cuda", "float16"),
    ("cpu", "float16"),
    ("cpu", "bfloat16"),
    ("cpu", "int8_float16"),
}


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


def is_cuda_runtime_error(err_str: str) -> bool:
    lower = err_str.lower()
    return (
        "cublas" in lower
        or "cudnn" in lower
        or "cudart" in lower
        or "cuda" in lower
        or "cannot be loaded" in lower
        or "float16" in lower
    )


def probe_cuda_runtime_safely() -> tuple[bool, list[str], str]:
    """
    Only invoked if CUDA is explicitly requested.
    Verifies CUDA device count AND forces an actual CUDA kernel/StorageView check
    in an isolated subprocess so missing cublas64_12.dll / cudnn DLLs are caught
    before touching WhisperModel.
    """
    probe_code = (
        "import json, ctranslate2\n"
        "cnt = ctranslate2.get_cuda_device_count()\n"
        "if cnt <= 0:\n"
        "    print(json.dumps({'ok': False, 'types': [], 'reason': 'count=0'}))\n"
        "    raise SystemExit(0)\n"
        "supported = set(ctranslate2.get_supported_compute_types('cuda'))\n"
        "allowed = [ct for ct in ('int8_float16', 'int8') if ct in supported]\n"
        "if not allowed:\n"
        "    print(json.dumps({'ok': False, 'types': [], 'reason': 'no allowed compute_type'}))\n"
        "    raise SystemExit(0)\n"
        "arr = ctranslate2.StorageView.from_array(__import__('numpy').zeros((2, 2), dtype='float32')).to('cuda')\n"
        "_ = arr.to('cpu')\n"
        "print(json.dumps({'ok': True, 'types': allowed, 'reason': 'ok'}))\n"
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
            return False, [], f"CUDA runtime probe exit {proc.returncode}: {err or 'native DLL error'}"

        data = json.loads((proc.stdout or "").strip() or "{}")
        if not data.get("ok"):
            return False, [], f"CUDA tidak siap ({data.get('reason', 'unavailable')})"
        types = [str(t) for t in data.get("types", [])]
        return True, types, f"CUDA siap (types={types})"
    except Exception as exc:
        return False, [], f"CUDA probe gagal ({exc})"


def build_backend_candidates(
    preferred_device: str = "cpu",
    preferred_compute_type: str = "int8",
) -> tuple[list[tuple[str, str]], list[str]]:
    """
    Build deterministic backend candidates:
    - Prioritizes ("cpu", "int8") by default without running hidden CUDA auto-detection.
    - Never returns cuda/float32, cuda/float16, or cpu/float16.
    - Never falls back to CUDA once CPU is selected.
    """
    candidates: list[tuple[str, str]] = []
    notes: list[str] = []

    req_device = (preferred_device or "cpu").strip().lower()
    req_compute = (preferred_compute_type or "int8").strip().lower()

    if req_device == "cuda":
        cuda_ok, cuda_types, cuda_note = probe_cuda_runtime_safely()
        notes.append(cuda_note)
        log_diag(cuda_note)
        if cuda_ok:
            for ct in cuda_types:
                if ("cuda", ct) not in FORBIDDEN_BACKEND_PAIRS:
                    candidates.append(("cuda", ct))
        else:
            log_diag("CUDA tidak lengkap/tidak tersedia -> beralih ke CPU INT8")
    else:
        notes.append("Mode CPU INT8 dipilih secara eksplisit.")

    # CPU candidates: strictly prioritize ("cpu", "int8") first, never float16
    cpu_order = [req_compute] if req_device == "cpu" and req_compute in ("int8", "int8_float32", "float32") else []
    for ct in ("int8", "int8_float32", "float32"):
        if ct not in cpu_order:
            cpu_order.append(ct)

    try:
        import ctranslate2  # type: ignore

        supported_cpu = set(ctranslate2.get_supported_compute_types("cpu"))
        for ct in cpu_order:
            if ct in supported_cpu and ("cpu", ct) not in FORBIDDEN_BACKEND_PAIRS:
                candidates.append(("cpu", ct))
    except Exception as exc:
        notes.append(f"Query compute_type CPU fallback ({exc}); menggunakan cpu/int8.")

    if ("cpu", "int8") not in candidates:
        candidates.append(("cpu", "int8"))

    ordered: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pair in candidates:
        if pair in FORBIDDEN_BACKEND_PAIRS:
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
        preferred_device: str = "cpu",
        preferred_compute_type: str = "int8",
    ) -> None:
        self.model_name = model_name
        self.language = language or "id"
        self.models_dir = models_dir
        self.preferred_device = (preferred_device or "cpu").strip().lower()
        self.preferred_compute_type = (preferred_compute_type or "int8").strip().lower()
        self.sample_rate = 16000
        self.audio_queue: queue.Queue[Optional[Any]] = queue.Queue(maxsize=256)
        self.stop_event = threading.Event()
        self.model: Any = None
        self.loaded_model_ref: str = model_name
        self.loaded_download_root: Optional[str] = None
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

    def _instantiate_whisper_model(
        self,
        model_ref: str,
        download_root: Optional[str],
        device: str,
        compute_type: str,
    ) -> Any:
        from faster_whisper import WhisperModel  # type: ignore

        if (device, compute_type) in FORBIDDEN_BACKEND_PAIRS:
            raise ValueError(f"Kombinasi backend terlarang ditolak: {device}/{compute_type}")

        # Explicit logging right before WhisperModel creation
        log_diag(f"STT device: {device}")
        log_diag(f"STT compute_type: {compute_type}")
        log_diag(f"STT model: {self.model_name}")

        kwargs: dict[str, Any] = {
            "device": device,
            "compute_type": compute_type,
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
        candidates, probe_notes = build_backend_candidates(
            self.preferred_device,
            self.preferred_compute_type,
        )
        model_sources = self._resolve_model_sources()
        attempt_failures: list[str] = list(probe_notes)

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

            missing_across_sources = True
            last_backend_exc: Optional[Exception] = None

            for model_ref, download_root in model_sources:
                try:
                    self.model = self._instantiate_whisper_model(
                        model_ref=model_ref,
                        download_root=download_root,
                        device=device,
                        compute_type=compute_type,
                    )
                    self.loaded_model_ref = model_ref
                    self.loaded_download_root = download_root
                    self.device = device
                    self.compute_type = compute_type

                    log_diag("STT model loaded successfully")
                    log_diag(
                        f"Loaded source={model_ref} root={download_root} device={device} compute_type={compute_type}"
                    )

                    backend_tag = f"{device.upper()} · {compute_type}"
                    emit_status(
                        "ready",
                        f"STT siap ({self.model_name} · {backend_tag})",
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
                    log_diag(f"WhisperModel load failed ({device}/{compute_type}): {exc}")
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

        emit_error(
            "STT_LOAD_FAILED",
            "Gagal memuat model STT lokal",
            f"Model \"{self.model_name}\" gagal dimuat pada semua backend yang dicoba ({'; '.join(attempt_failures)}).",
            model=self.model_name,
        )
        return False

    def fallback_to_cpu_int8(self, reason: str) -> bool:
        """Emergency runtime fallback if a non-CPU backend fails mid-inference."""
        log_diag(f"Runtime fallback ke CPU INT8 dipicu karena: {reason}")
        emit_status(
            "loading_model",
            f"Mengalihkan STT lokal \"{self.model_name}\" ke CPU · int8...",
            model=self.model_name,
            device="cpu",
            compute_type="int8",
        )
        try:
            self.model = self._instantiate_whisper_model(
                model_ref=self.loaded_model_ref,
                download_root=self.loaded_download_root,
                device="cpu",
                compute_type="int8",
            )
            self.device = "cpu"
            self.compute_type = "int8"
            log_diag("STT model loaded successfully")
            return True
        except Exception as exc:
            log_diag(f"CPU INT8 fallback load gagal: {traceback.format_exc()}")
            emit_error(
                "STT_LOAD_FAILED",
                "Gagal beralih ke CPU INT8",
                f"Fallback CPU INT8 gagal setelah error ({reason}): {exc}",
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

    def transcribe_with_guard(self, audio: Any, is_final: bool) -> str:
        """
        Shared inference path for BOTH partial and final transcription.
        Uses the exact same self.model (CPU INT8), and recovers to CPU INT8
        if any non-CPU runtime DLL error ever surfaces during transcribe().
        """
        try:
            return self.transcribe_buffer(audio, is_final=is_final)
        except Exception as exc:
            if self.device != "cpu" and is_cuda_runtime_error(str(exc)):
                if self.fallback_to_cpu_int8(str(exc)):
                    return self.transcribe_buffer(audio, is_final=is_final)
            raise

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
                        text = self.transcribe_with_guard(audio_arr, is_final=True)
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
                        log_diag(f"Final inference traceback:\n{traceback.format_exc()}")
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
                    text = self.transcribe_with_guard(audio_arr, is_final=False)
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
                    log_diag(f"Partial inference traceback:\n{traceback.format_exc()}")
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
                text = self.transcribe_with_guard(audio_arr, is_final=True)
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


def run_worker_stdio(
    default_device: str = "cpu",
    default_compute_type: str = "int8",
) -> int:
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
                req_device = str(
                    cmd.get("device")
                    or os.environ.get("SAYRA_STT_DEVICE")
                    or default_device
                    or "cpu"
                ).strip().lower()
                if req_device == "auto":
                    req_device = "cpu"
                req_compute = str(
                    cmd.get("computeType")
                    or os.environ.get("SAYRA_STT_COMPUTE_TYPE")
                    or default_compute_type
                    or "int8"
                ).strip().lower()

                session = StreamingSttSession(
                    model_name=model_name,
                    language=language,
                    models_dir=models_dir,
                    preferred_device=req_device,
                    preferred_compute_type=req_compute,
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
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--compute-type", type=str, default="int8")
    args = parser.parse_args()

    if args.download_model:
        return download_model_explicitly(args.download_model, args.models_dir)

    return run_worker_stdio(
        default_device=args.device,
        default_compute_type=args.compute_type,
    )


if __name__ == "__main__":
    sys.exit(main())
