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
import traceback
import uuid
from typing import Any, Optional


LOCKED_DEVICE = "cpu"
LOCKED_COMPUTE_TYPE = "int8"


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


class StreamingSttSession:
    def __init__(
        self,
        model_name: str,
        language: str,
        models_dir: str,
    ) -> None:
        self.model_name = model_name
        self.language = language or "id"
        self.models_dir = models_dir
        self.device: str = LOCKED_DEVICE
        self.compute_type: str = LOCKED_COMPUTE_TYPE
        self.sample_rate = 16000
        self.audio_queue: queue.Queue[Optional[Any]] = queue.Queue(maxsize=256)
        self.stop_event = threading.Event()
        self.model: Any = None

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

    def create_model(self, model_ref: str, download_root: Optional[str]) -> Any:
        from faster_whisper import WhisperModel  # type: ignore

        log_diag(f"STT device: {self.device}")
        log_diag(f"STT compute_type: {self.compute_type}")
        log_diag(f"STT model: {self.model_name}")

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

    def _run_transcribe(self, audio: Any, beam_size: int) -> str:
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

    def transcribe_partial(self, audio: Any) -> str:
        self.device = LOCKED_DEVICE
        self.compute_type = LOCKED_COMPUTE_TYPE
        log_diag(f"PARTIAL STT device={self.device} compute_type={self.compute_type}")
        return self._run_transcribe(audio, beam_size=1)

    def transcribe_final(self, audio: Any) -> str:
        self.device = LOCKED_DEVICE
        self.compute_type = LOCKED_COMPUTE_TYPE
        log_diag(f"FINAL STT device={self.device} compute_type={self.compute_type}")
        return self._run_transcribe(audio, beam_size=2)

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
                        text = self.transcribe_final(audio_arr)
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
                            f"Terjadi kesalahan saat inferensi final ({self.device}/{self.compute_type}, model={self.model_name}): {type(exc).__name__}: {exc}",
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
                    f"Mendengarkan ({self.language}) · {self.model_name} · CPU · int8",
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
                    text = self.transcribe_partial(audio_arr)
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
                        f"Terjadi kesalahan saat inferensi parsial ({self.device}/{self.compute_type}, model={self.model_name}): {type(exc).__name__}: {exc}",
                        model=self.model_name,
                    )
                    break

        # Flush remaining buffered speech cleanly on stop
        if in_speech and speech_samples >= int(0.4 * self.sample_rate) and self.model is not None:
            audio_arr = np.concatenate(speech_chunks)
            try:
                text = self.transcribe_final(audio_arr)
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
    log_diag(f"STT worker started (python={sys.executable}, device={LOCKED_DEVICE}, compute_type={LOCKED_COMPUTE_TYPE})")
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
                requested_dev = str(cmd.get("device") or LOCKED_DEVICE).strip().lower()
                requested_ct = str(cmd.get("computeType") or LOCKED_COMPUTE_TYPE).strip().lower()
                if requested_dev != LOCKED_DEVICE or requested_ct != LOCKED_COMPUTE_TYPE:
                    log_diag(
                        f"Ignoring non-CPU-INT8 request ({requested_dev}/{requested_ct}); enforcing device={LOCKED_DEVICE} compute_type={LOCKED_COMPUTE_TYPE}"
                    )

                session = StreamingSttSession(
                    model_name=model_name,
                    language=language,
                    models_dir=models_dir,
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
                    f"Mendengarkan ({new_lang}) · {session.model_name} · CPU · int8",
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
            f"Exception di worker STT: {type(exc).__name__}: {exc}",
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
