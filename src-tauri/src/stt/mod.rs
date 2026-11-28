pub mod config;

use config::{build_stt_config, SttConfig};
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SttStatusPayload {
    pub status: String,
    pub message: String,
    pub model: Option<String>,
    pub device: Option<String>,
    pub compute_type: Option<String>,
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SttLatencyMetrics {
    pub audio_capture_ms: u64,
    pub buffer_wait_ms: u64,
    pub partial_queue_wait_ms: u64,
    pub whisper_inference_ms: u64,
    pub worker_total_ms: u64,
    pub worker_emit_at_ms: u64,
    pub audio_window_ms: u64,
    pub rms: f32,
    pub peak: f32,
    pub segment_count: u32,
    pub token_count: u32,
    pub mic_sample_rate_hz: u32,
    pub mic_channels: u16,
    pub model: String,
    pub rust_emitted_at_ms: Option<u64>,
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SttTranscriptPayload {
    pub segment_id: String,
    pub text: String,
    pub is_final: bool,
    pub language: String,
    pub timestamp_ms: u64,
    pub metrics: Option<SttLatencyMetrics>,
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SttErrorPayload {
    pub code: String,
    pub title: String,
    pub message: String,
    pub model: Option<String>,
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SttDownloadProgressPayload {
    pub model: String,
    pub percent: u8,
    pub message: String,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum WorkerEvent {
    #[serde(rename = "status")]
    Status {
        status: String,
        message: String,
        model: Option<String>,
        device: Option<String>,
        #[serde(rename = "computeType")]
        compute_type: Option<String>,
    },
    #[serde(rename = "transcript")]
    Transcript {
        #[serde(rename = "segmentId")]
        segment_id: String,
        text: String,
        #[serde(rename = "isFinal")]
        is_final: bool,
        language: String,
        #[serde(rename = "timestampMs")]
        timestamp_ms: u64,
        metrics: Option<SttLatencyMetrics>,
    },
    #[serde(rename = "error")]
    Error {
        code: String,
        title: String,
        message: String,
        model: Option<String>,
    },
    #[serde(rename = "download_progress")]
    DownloadProgress {
        model: String,
        percent: u8,
        message: String,
    },
}

enum WorkerCommand {
    Standalone(PathBuf),
    Python {
        program: String,
        prefix_args: Vec<String>,
        script: PathBuf,
    },
}

impl WorkerCommand {
    fn describe(&self) -> String {
        match self {
            WorkerCommand::Standalone(exe) => exe.to_string_lossy().to_string(),
            WorkerCommand::Python {
                program,
                prefix_args,
                script,
            } => {
                if prefix_args.is_empty() {
                    format!("{} -u {}", program, script.to_string_lossy())
                } else {
                    format!(
                        "{} {} -u {}",
                        program,
                        prefix_args.join(" "),
                        script.to_string_lossy()
                    )
                }
            }
        }
    }
}

struct ActiveSttWorker {
    stop_flag: Arc<AtomicBool>,
    stdin: Arc<Mutex<Option<ChildStdin>>>,
    child: Arc<Mutex<Option<Child>>>,
    pcm_thread: Option<JoinHandle<()>>,
    stdout_thread: Option<JoinHandle<()>>,
}

pub struct SttManager {
    active_model: Mutex<String>,
    default_language: Mutex<String>,
    worker: Mutex<Option<ActiveSttWorker>>,
    is_downloading: AtomicBool,
}

fn append_stt_log(log_path: &PathBuf, line: &str) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let formatted = format!("[{}] {}", ts, line);
    eprintln!("[sayra-stt] {}", line);

    if let Some(parent) = log_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(file, "{}", formatted);
    }
}

impl SttManager {
    pub fn new() -> Self {
        Self {
            active_model: Mutex::new("base".to_string()),
            default_language: Mutex::new("id".to_string()),
            worker: Mutex::new(None),
            is_downloading: AtomicBool::new(false),
        }
    }

    pub fn resolve_models_dir(&self, app: &AppHandle) -> PathBuf {
        if let Ok(local_dir) = app.path().app_local_data_dir() {
            return local_dir.join("models");
        }
        PathBuf::from("./models")
    }

    pub fn resolve_stt_log_path(&self, app: &AppHandle) -> PathBuf {
        if let Ok(local_dir) = app.path().app_local_data_dir() {
            return local_dir.join("logs").join("stt.log");
        }
        PathBuf::from("./logs/stt.log")
    }

    pub fn get_config(&self, app: &AppHandle) -> SttConfig {
        let model = self
            .active_model
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let lang = self
            .default_language
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let models_dir = self.resolve_models_dir(app);
        build_stt_config(&model, &lang, &models_dir)
    }

    pub fn set_model(&self, app: &AppHandle, model_id: String) -> Result<SttConfig, String> {
        let allowed = ["tiny", "base", "small"];
        if !allowed.contains(&model_id.as_str()) {
            return Err(format!("Model \"{}\" tidak dikenal.", model_id));
        }

        {
            let mut guard = self.active_model.lock().unwrap_or_else(|e| e.into_inner());
            *guard = model_id;
        }
        Ok(self.get_config(app))
    }

    pub fn set_language(&self, language: &str) {
        {
            let mut guard = self
                .default_language
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *guard = language.to_string();
        }

        let stdin_arc = {
            let guard = self.worker.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map(|w| Arc::clone(&w.stdin))
        };

        if let Some(stdin_mutex) = stdin_arc {
            if let Ok(mut guard) = stdin_mutex.lock() {
                if let Some(stdin) = guard.as_mut() {
                    let msg = serde_json::json!({
                        "type": "set_language",
                        "language": language
                    });
                    let _ = writeln!(stdin, "{}", msg);
                    let _ = stdin.flush();
                }
            }
        }
    }

    pub fn stop(&self) {
        let active = {
            let mut guard = self.worker.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };

        if let Some(mut worker) = active {
            worker.stop_flag.store(true, Ordering::SeqCst);

            if let Ok(mut stdin_guard) = worker.stdin.lock() {
                if let Some(mut stdin) = stdin_guard.take() {
                    let _ = writeln!(stdin, "{{\"type\":\"stop\"}}");
                    let _ = stdin.flush();
                }
            }

            if let Some(handle) = worker.pcm_thread.take() {
                let _ = handle.join();
            }

            if let Ok(mut child_guard) = worker.child.lock() {
                if let Some(mut child) = child_guard.take() {
                    for _ in 0..8 {
                        if let Ok(Some(_)) = child.try_wait() {
                            break;
                        }
                        thread::sleep(std::time::Duration::from_millis(50));
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }

            if let Some(handle) = worker.stdout_thread.take() {
                let _ = handle.join();
            }
        }
    }

    pub fn start(
        &self,
        app: AppHandle,
        language: String,
        mic_sample_rate_hz: u32,
        mic_channels: u16,
        pcm_rx: mpsc::Receiver<Vec<f32>>,
    ) -> Result<(), String> {
        self.stop();

        let model_name = self
            .active_model
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let models_dir = self.resolve_models_dir(&app);
        let log_path = self.resolve_stt_log_path(&app);

        {
            let mut lang_guard = self
                .default_language
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *lang_guard = language.clone();
        }

        let target_device = "cpu";
        let target_compute_type = "int8";

        let worker_cmd = resolve_worker_command(&app, &log_path)?;
        append_stt_log(
            &log_path,
            &format!("Starting STT worker: {}", worker_cmd.describe()),
        );
        append_stt_log(&log_path, &format!("STT device: {}", target_device));
        append_stt_log(
            &log_path,
            &format!("STT compute_type: {}", target_compute_type),
        );
        append_stt_log(&log_path, &format!("STT model: {}", model_name));
        append_stt_log(&log_path, &format!("STT language: {}", language));
        append_stt_log(
            &log_path,
            &format!(
                "STT mic format: {} Hz, {} ch -> 16000 Hz mono float32",
                mic_sample_rate_hz, mic_channels
            ),
        );

        let extra_args = [
            "--device",
            target_device,
            "--compute-type",
            target_compute_type,
        ];
        let mut cmd = build_os_command(&worker_cmd, &extra_args);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|err| {
            let msg = format!(
                "Gagal menjalankan engine faster-whisper lokal ({}).",
                err
            );
            append_stt_log(&log_path, &msg);
            msg
        })?;

        let pid = child.id();
        append_stt_log(&log_path, &format!("STT worker started (pid={})", pid));

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Gagal membuka kanal komunikasi stdin STT worker.".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Gagal membuka kanal komunikasi stdout STT worker.".to_string())?;
        let stderr = child.stderr.take();

        let tuning = config::default_realtime_tuning();
        let init_payload = serde_json::json!({
            "type": "init",
            "model": model_name,
            "language": language,
            "device": target_device,
            "computeType": target_compute_type,
            "micSampleRateHz": mic_sample_rate_hz,
            "micChannels": mic_channels,
            "modelsDir": models_dir.to_string_lossy().to_string(),
            "realtimeTuning": {
                "partialIntervalMs": tuning.partial_interval_ms,
                "minInferenceAudioMs": tuning.min_inference_audio_ms,
                "silenceDurationMs": tuning.silence_duration_ms,
                "maxPartialWindowMs": tuning.max_partial_window_ms,
                "maxUtteranceMs": tuning.max_utterance_ms,
            },
        });
        writeln!(stdin, "{}", init_payload)
            .and_then(|_| stdin.flush())
            .map_err(|err| {
                let msg = format!("Gagal menginisialisasi worker STT: {}", err);
                append_stt_log(&log_path, &msg);
                msg
            })?;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stdin_arc = Arc::new(Mutex::new(Some(stdin)));
        let child_arc = Arc::new(Mutex::new(Some(child)));

        // Capture stderr diagnostics cleanly and join stderr before emitting exit errors
        let stderr_tail: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let stderr_thread = if let Some(err_stream) = stderr {
            let tail_clone = Arc::clone(&stderr_tail);
            let err_log_path = log_path.clone();
            thread::Builder::new()
                .name("sayra-stt-stderr".to_string())
                .spawn(move || {
                    let reader = BufReader::new(err_stream);
                    for line in reader.lines().map_while(Result::ok) {
                        let trimmed = line.trim().to_string();
                        if trimmed.is_empty() {
                            continue;
                        }
                        append_stt_log(&err_log_path, &trimmed);
                        if let Ok(mut buf) = tail_clone.lock() {
                            buf.push(trimmed);
                            if buf.len() > 12 {
                                buf.remove(0);
                            }
                        }
                    }
                })
                .ok()
        } else {
            None
        };

        // Thread 1: Read JSONL events from faster-whisper stdout
        let stdout_app = app.clone();
        let stdout_stop = Arc::clone(&stop_flag);
        let stdout_stderr_tail = Arc::clone(&stderr_tail);
        let stdout_child_arc = Arc::clone(&child_arc);
        let stdout_log_path = log_path.clone();
        let stdout_model_name = model_name.clone();
        let stdout_thread = thread::Builder::new()
            .name("sayra-stt-stdout".to_string())
            .spawn(move || {
                let reader = BufReader::new(stdout);
                let mut saw_explicit_error = false;
                let mut stderr_handle = stderr_thread;

                for line in reader.lines().map_while(Result::ok) {
                    if let Ok(event) = serde_json::from_str::<WorkerEvent>(&line) {
                        match event {
                            WorkerEvent::Status {
                                status,
                                message,
                                model,
                                device,
                                compute_type,
                            } => {
                                if let Some(ref dev) = device {
                                    append_stt_log(
                                        &stdout_log_path,
                                        &format!(
                                            "STT status={} device={} compute_type={} msg={}",
                                            status,
                                            dev,
                                            compute_type.as_deref().unwrap_or("unknown"),
                                            message
                                        ),
                                    );
                                }
                                let _ = stdout_app.emit(
                                    "stt-status",
                                    SttStatusPayload {
                                        status,
                                        message,
                                        model,
                                        device,
                                        compute_type,
                                    },
                                );
                            }
                            WorkerEvent::Transcript {
                                segment_id,
                                text,
                                is_final,
                                language,
                                timestamp_ms,
                                mut metrics,
                            } => {
                                let rust_now_ms = SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .map(|d| d.as_millis() as u64)
                                    .unwrap_or(0);
                                if let Some(ref mut m) = metrics {
                                    m.rust_emitted_at_ms = Some(rust_now_ms);
                                }
                                let _ = stdout_app.emit(
                                    "stt-transcript",
                                    SttTranscriptPayload {
                                        segment_id,
                                        text,
                                        is_final,
                                        language,
                                        timestamp_ms,
                                        metrics,
                                    },
                                );
                            }
                            WorkerEvent::Error {
                                code,
                                title,
                                message,
                                model,
                            } => {
                                saw_explicit_error = true;
                                let stderr_context = stdout_stderr_tail
                                    .lock()
                                    .ok()
                                    .filter(|lines| !lines.is_empty())
                                    .map(|lines| lines.join(" | "))
                                    .unwrap_or_default();
                                let full_message = if stderr_context.is_empty()
                                    || message.contains(&stderr_context)
                                {
                                    message
                                } else {
                                    format!("{} | Detail stderr: {}", message, stderr_context)
                                };
                                append_stt_log(
                                    &stdout_log_path,
                                    &format!(
                                        "STT worker error [{}]: {} - {}",
                                        code, title, full_message
                                    ),
                                );
                                let _ = stdout_app.emit(
                                    "stt-error",
                                    SttErrorPayload {
                                        code,
                                        title,
                                        message: full_message,
                                        model,
                                    },
                                );
                            }
                            WorkerEvent::DownloadProgress {
                                model,
                                percent,
                                message,
                            } => {
                                let _ = stdout_app.emit(
                                    "stt-download-progress",
                                    SttDownloadProgressPayload {
                                        model,
                                        percent,
                                        message,
                                    },
                                );
                            }
                        }
                    } else if !line.trim().is_empty() {
                        append_stt_log(
                            &stdout_log_path,
                            &format!("STT stdout (non-JSON): {}", line.trim()),
                        );
                    }
                }

                // Wait for stderr thread to finish draining before building exit diagnostics
                if let Some(handle) = stderr_handle.take() {
                    let _ = handle.join();
                }

                if !stdout_stop.load(Ordering::SeqCst) {
                    let exit_info = if let Ok(mut guard) = stdout_child_arc.try_lock() {
                        if let Some(child) = guard.as_mut() {
                            match child.wait() {
                                Ok(status) => match status.code() {
                                    Some(code) => format!("exit code {}", code),
                                    None => "terminated by signal".to_string(),
                                },
                                Err(e) => format!("wait error: {}", e),
                            }
                        } else {
                            "unknown exit".to_string()
                        }
                    } else {
                        "stopping".to_string()
                    };

                    let stderr_summary = stdout_stderr_tail
                        .lock()
                        .ok()
                        .filter(|lines| !lines.is_empty())
                        .map(|lines| format!(" Stderr: {}", lines.join(" | ")))
                        .unwrap_or_default();

                    let detail_msg = format!(
                        "Worker faster-whisper berhenti (model={}, device=cpu, compute_type=int8, {}).{} Log: {}",
                        stdout_model_name,
                        exit_info,
                        stderr_summary,
                        stdout_log_path.to_string_lossy()
                    );
                    append_stt_log(&stdout_log_path, &detail_msg);

                    if !saw_explicit_error {
                        let _ = stdout_app.emit(
                            "stt-error",
                            SttErrorPayload {
                                code: "STT_WORKER_EXITED".to_string(),
                                title: "Engine STT lokal berhenti".to_string(),
                                message: detail_msg,
                                model: Some(stdout_model_name),
                            },
                        );
                    }
                }
            })
            .map_err(|e| format!("Gagal membuat thread pembaca STT: {}", e))?;

        // Thread 2: Forward 16kHz mono PCM f32 chunks from AudioCapture to STT stdin
        let pcm_stop = Arc::clone(&stop_flag);
        let pcm_stdin = Arc::clone(&stdin_arc);
        let pcm_thread = thread::Builder::new()
            .name("sayra-stt-pcm-pipe".to_string())
            .spawn(move || {
                while !pcm_stop.load(Ordering::SeqCst) {
                    match pcm_rx.recv_timeout(std::time::Duration::from_millis(50)) {
                        Ok(samples) => {
                            if samples.is_empty() {
                                continue;
                            }
                            let rust_sent_at_ms = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .map(|d| d.as_millis() as u64)
                                .unwrap_or(0);
                            let audio_capture_ms =
                                ((samples.len() as u64).saturating_mul(1000) / 16000).max(1);
                            let b64 = encode_f32_as_i16_base64(&samples);
                            let payload = serde_json::json!({
                                "type": "audio",
                                "pcmB64": b64,
                                "sampleRate": 16000,
                                "audioCaptureMs": audio_capture_ms,
                                "rustSentAtMs": rust_sent_at_ms
                            });

                            let write_ok = if let Ok(mut guard) = pcm_stdin.lock() {
                                if let Some(writer) = guard.as_mut() {
                                    writeln!(writer, "{}", payload).is_ok()
                                        && writer.flush().is_ok()
                                } else {
                                    false
                                }
                            } else {
                                false
                            };

                            if !write_ok {
                                break;
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })
            .map_err(|e| format!("Gagal membuat thread pipe audio-ke-STT: {}", e))?;

        let mut guard = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(ActiveSttWorker {
            stop_flag,
            stdin: stdin_arc,
            child: child_arc,
            pcm_thread: Some(pcm_thread),
            stdout_thread: Some(stdout_thread),
        });

        Ok(())
    }

    pub fn download_model(&self, app: AppHandle, model_id: Option<String>) -> Result<(), String> {
        if self.is_downloading.swap(true, Ordering::SeqCst) {
            return Err("Proses unduhan model lain sedang berjalan.".to_string());
        }

        let target_model = model_id.unwrap_or_else(|| {
            self.active_model
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        });
        let models_dir = self.resolve_models_dir(&app);
        let log_path = self.resolve_stt_log_path(&app);

        let worker_cmd = match resolve_worker_command(&app, &log_path) {
            Ok(cmd) => cmd,
            Err(err) => {
                self.is_downloading.store(false, Ordering::SeqCst);
                return Err(err);
            }
        };

        let models_dir_str = models_dir.to_string_lossy().to_string();
        thread::Builder::new()
            .name("sayra-model-download".to_string())
            .spawn(move || {
                let extra_args = [
                    "--download-model",
                    target_model.as_str(),
                    "--models-dir",
                    models_dir_str.as_str(),
                ];
                let mut cmd = build_os_command(&worker_cmd, &extra_args);
                cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

                match cmd.spawn() {
                    Ok(mut child) => {
                        if let Some(stdout) = child.stdout.take() {
                            let reader = BufReader::new(stdout);
                            for line in reader.lines().map_while(Result::ok) {
                                if let Ok(event) = serde_json::from_str::<WorkerEvent>(&line) {
                                    match event {
                                        WorkerEvent::Status {
                                            status,
                                            message,
                                            model,
                                            device,
                                            compute_type,
                                        } => {
                                            let _ = app.emit(
                                                "stt-status",
                                                SttStatusPayload {
                                                    status,
                                                    message,
                                                    model,
                                                    device,
                                                    compute_type,
                                                },
                                            );
                                        }
                                        WorkerEvent::DownloadProgress {
                                            model,
                                            percent,
                                            message,
                                        } => {
                                            let _ = app.emit(
                                                "stt-download-progress",
                                                SttDownloadProgressPayload {
                                                    model,
                                                    percent,
                                                    message,
                                                },
                                            );
                                        }
                                        WorkerEvent::Error {
                                            code,
                                            title,
                                            message,
                                            model,
                                        } => {
                                            let _ = app.emit(
                                                "stt-error",
                                                SttErrorPayload {
                                                    code,
                                                    title,
                                                    message,
                                                    model,
                                                },
                                            );
                                        }
                                        WorkerEvent::Transcript { .. } => {}
                                    }
                                }
                            }
                        }
                        let _ = child.wait();
                    }
                    Err(err) => {
                        let _ = app.emit(
                            "stt-error",
                            SttErrorPayload {
                                code: "MODEL_DOWNLOAD_FAILED".to_string(),
                                title: "Gagal memulai pengunduh model".to_string(),
                                message: format!("Tidak dapat menjalankan unduhan model ({}).", err),
                                model: Some(target_model),
                            },
                        );
                    }
                }

                let state = app.state::<SttManager>();
                state.is_downloading.store(false, Ordering::SeqCst);
            })
            .map_err(|e| {
                self.is_downloading.store(false, Ordering::SeqCst);
                format!("Gagal memulai thread unduhan model: {}", e)
            })?;

        Ok(())
    }
}

fn build_os_command(worker_cmd: &WorkerCommand, extra_args: &[&str]) -> Command {
    let mut cmd = match worker_cmd {
        WorkerCommand::Standalone(exe) => Command::new(exe),
        WorkerCommand::Python {
            program,
            prefix_args,
            script,
        } => {
            let mut c = Command::new(program);
            for arg in prefix_args {
                c.arg(arg);
            }
            c.arg("-u").arg(script);
            c
        }
    };

    cmd.env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1")
        .env("SAYRA_STT_DEVICE", "cpu")
        .env("SAYRA_STT_COMPUTE_TYPE", "int8")
        .env("CUDA_VISIBLE_DEVICES", "")
        .env_remove("CT2_USE_CUDA");

    for arg in extra_args {
        cmd.arg(arg);
    }

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    cmd
}

fn probe_python_faster_whisper(program: &str, prefix_args: &[String]) -> Result<(), String> {
    let mut probe = Command::new(program);
    for arg in prefix_args {
        probe.arg(arg);
    }
    probe
        .arg("-c")
        .arg("import numpy, faster_whisper; print('OK')")
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8");

    #[cfg(target_os = "windows")]
    probe.creation_flags(CREATE_NO_WINDOW);

    match probe.output() {
        Ok(output) if output.status.success() => Ok(()),
        Ok(output) => {
            let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let out = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let detail = if !err.is_empty() {
                err
            } else if !out.is_empty() {
                out
            } else {
                format!("exit code {:?}", output.status.code())
            };
            Err(detail)
        }
        Err(e) => Err(e.to_string()),
    }
}

fn resolve_worker_command(app: &AppHandle, log_path: &PathBuf) -> Result<WorkerCommand, String> {
    // 1. Check bundled standalone binary next to executable
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            let bin_name = if cfg!(target_os = "windows") {
                "sayra-stt-worker.exe"
            } else {
                "sayra-stt-worker"
            };
            let direct = exe_dir.join(bin_name);
            if direct.is_file() {
                return Ok(WorkerCommand::Standalone(direct));
            }
            let binaries_sub = exe_dir.join("binaries").join(bin_name);
            if binaries_sub.is_file() {
                return Ok(WorkerCommand::Standalone(binaries_sub));
            }
        }
    }

    // 2. Locate worker.py for development / local Python environment
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut script_candidates = vec![
        manifest_dir.join("stt-worker").join("worker.py"),
        PathBuf::from("stt-worker/worker.py"),
        PathBuf::from("src-tauri/stt-worker/worker.py"),
    ];

    if let Ok(res_dir) = app.path().resource_dir() {
        script_candidates.push(res_dir.join("stt-worker").join("worker.py"));
    }

    let script = script_candidates.into_iter().find(|p| p.is_file()).ok_or_else(|| {
        "File worker.py tidak ditemukan di src-tauri/stt-worker/worker.py.".to_string()
    })?;

    // 3. Build prioritized list of Python environments (worker .venv -> project root .venv -> active VIRTUAL_ENV/CONDA -> system)
    let mut python_candidates: Vec<(String, Vec<String>)> = Vec::new();

    let push_venv_dir = |list: &mut Vec<(String, Vec<String>)>, venv_dir: PathBuf| {
        let py = if cfg!(target_os = "windows") {
            venv_dir.join("Scripts").join("python.exe")
        } else {
            venv_dir.join("bin").join("python")
        };
        if py.is_file() {
            list.push((py.to_string_lossy().to_string(), Vec::new()));
        }
    };

    if let Some(worker_dir) = script.parent() {
        push_venv_dir(&mut python_candidates, worker_dir.join(".venv"));
        push_venv_dir(&mut python_candidates, worker_dir.join("venv"));
    }

    if let Some(project_root) = manifest_dir.parent() {
        push_venv_dir(&mut python_candidates, project_root.join(".venv"));
        push_venv_dir(&mut python_candidates, project_root.join("venv"));
    }

    if let Ok(venv) = std::env::var("VIRTUAL_ENV") {
        if !venv.trim().is_empty() {
            push_venv_dir(&mut python_candidates, PathBuf::from(venv));
        }
    }

    if let Ok(conda) = std::env::var("CONDA_PREFIX") {
        if !conda.trim().is_empty() {
            let conda_py = if cfg!(target_os = "windows") {
                PathBuf::from(&conda).join("python.exe")
            } else {
                PathBuf::from(&conda).join("bin").join("python")
            };
            if conda_py.is_file() {
                python_candidates.push((conda_py.to_string_lossy().to_string(), Vec::new()));
            }
        }
    }

    if cfg!(target_os = "windows") {
        python_candidates.push(("python".to_string(), Vec::new()));
        python_candidates.push(("py".to_string(), vec!["-3".to_string()]));
        python_candidates.push(("python3".to_string(), Vec::new()));
    } else {
        python_candidates.push(("python3".to_string(), Vec::new()));
        python_candidates.push(("python".to_string(), Vec::new()));
    }

    let mut probe_errors: Vec<String> = Vec::new();
    for (program, prefix_args) in python_candidates {
        match probe_python_faster_whisper(&program, &prefix_args) {
            Ok(()) => {
                append_stt_log(
                    log_path,
                    &format!("Resolved faster-whisper Python: {} {:?}", program, prefix_args),
                );
                return Ok(WorkerCommand::Python {
                    program,
                    prefix_args,
                    script,
                });
            }
            Err(err) => {
                probe_errors.push(format!("{} -> {}", program, err));
            }
        }
    }

    let full_err = format!(
        "Runtime faster-whisper lokal tidak ditemukan pada Python mana pun ({}). Jalankan pip install -r src-tauri/stt-worker/requirements.txt pada venv yang aktif.",
        probe_errors.join("; ")
    );
    append_stt_log(log_path, &full_err);
    Err(full_err)
}

fn encode_f32_as_i16_base64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let i16_val = (clamped * 32767.0).round() as i16;
        bytes.extend_from_slice(&i16_val.to_le_bytes());
    }
    base64_encode(&bytes)
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = if chunk.len() > 1 { chunk[1] as usize } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as usize } else { 0 };

        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((b1 & 0x0f) << 2) | (b2 >> 6)] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[b2 & 0x3f] as char);
        } else {
            out.push('=');
        }
    }
    out
}
