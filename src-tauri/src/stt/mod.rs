pub mod config;

use config::{build_stt_config, SttConfig};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Mutex,
};
use std::thread::{self, JoinHandle};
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
pub struct SttTranscriptPayload {
    pub segment_id: String,
    pub text: String,
    pub is_final: bool,
    pub language: String,
    pub timestamp_ms: u64,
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
    Python { program: String, script: PathBuf },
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
                    // Give worker brief moment to flush, then terminate cleanly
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
        pcm_rx: mpsc::Receiver<Vec<f32>>,
    ) -> Result<(), String> {
        self.stop();

        let model_name = self
            .active_model
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let models_dir = self.resolve_models_dir(&app);

        {
            let mut lang_guard = self
                .default_language
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *lang_guard = language.clone();
        }

        let worker_cmd = resolve_worker_command(&app).ok_or_else(|| {
            "Runtime faster-whisper lokal belum ditemukan. Pastikan Python dan paket faster-whisper sudah terpasang di src-tauri/stt-worker.".to_string()
        })?;

        let mut cmd = build_os_command(&worker_cmd, &[]);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|err| {
            format!(
                "Gagal menjalankan engine faster-whisper lokal ({}).",
                err
            )
        })?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Gagal membuka kanal komunikasi stdin STT worker.".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Gagal membuka kanal komunikasi stdout STT worker.".to_string())?;
        let stderr = child.stderr.take();

        let init_payload = serde_json::json!({
            "type": "init",
            "model": model_name,
            "language": language,
            "modelsDir": models_dir.to_string_lossy().to_string(),
        });
        writeln!(stdin, "{}", init_payload)
            .and_then(|_| stdin.flush())
            .map_err(|err| format!("Gagal menginisialisasi worker STT: {}", err))?;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stdin_arc = Arc::new(Mutex::new(Some(stdin)));
        let child_arc = Arc::new(Mutex::new(Some(child)));

        // Buffer recent stderr lines so unexpected native crashes include diagnostics
        let stderr_tail: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        if let Some(err_stream) = stderr {
            let tail_clone = Arc::clone(&stderr_tail);
            thread::Builder::new()
                .name("sayra-stt-stderr".to_string())
                .spawn(move || {
                    let reader = BufReader::new(err_stream);
                    for line in reader.lines().map_while(Result::ok) {
                        let trimmed = line.trim().to_string();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if let Ok(mut buf) = tail_clone.lock() {
                            buf.push(trimmed);
                            if buf.len() > 8 {
                                buf.remove(0);
                            }
                        }
                    }
                })
                .ok();
        }

        // Thread 1: Read JSONL events from faster-whisper stdout
        let stdout_app = app.clone();
        let stdout_stop = Arc::clone(&stop_flag);
        let stdout_stderr_tail = Arc::clone(&stderr_tail);
        let stdout_thread = thread::Builder::new()
            .name("sayra-stt-stdout".to_string())
            .spawn(move || {
                let reader = BufReader::new(stdout);
                let mut saw_explicit_error = false;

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
                            } => {
                                let _ = stdout_app.emit(
                                    "stt-transcript",
                                    SttTranscriptPayload {
                                        segment_id,
                                        text,
                                        is_final,
                                        language,
                                        timestamp_ms,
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
                                let _ = stdout_app.emit(
                                    "stt-error",
                                    SttErrorPayload {
                                        code,
                                        title,
                                        message,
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
                    }
                }

                if !stdout_stop.load(Ordering::SeqCst) && !saw_explicit_error {
                    let stderr_summary = stdout_stderr_tail
                        .lock()
                        .ok()
                        .filter(|lines| !lines.is_empty())
                        .map(|lines| format!(" Detail: {}", lines.join(" | ")))
                        .unwrap_or_default();
                    let _ = stdout_app.emit(
                        "stt-error",
                        SttErrorPayload {
                            code: "STT_WORKER_EXITED".to_string(),
                            title: "Engine STT lokal berhenti".to_string(),
                            message: format!(
                                "Worker faster-whisper berhenti mendadak. Pastikan paket faster-whisper terpasang dengan benar.{}",
                                stderr_summary
                            ),
                            model: None,
                        },
                    );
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
                    match pcm_rx.recv_timeout(std::time::Duration::from_millis(120)) {
                        Ok(samples) => {
                            if samples.is_empty() {
                                continue;
                            }
                            let b64 = encode_f32_as_i16_base64(&samples);
                            let payload = serde_json::json!({
                                "type": "audio",
                                "pcmB64": b64,
                                "sampleRate": 16000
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

        let worker_cmd = match resolve_worker_command(&app) {
            Some(cmd) => cmd,
            None => {
                self.is_downloading.store(false, Ordering::SeqCst);
                return Err(
                    "Runtime faster-whisper lokal belum ditemukan untuk mengunduh model."
                        .to_string(),
                );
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
        WorkerCommand::Python { program, script } => {
            let mut c = Command::new(program);
            c.arg("-u").arg(script);
            c
        }
    };

    for arg in extra_args {
        cmd.arg(arg);
    }

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    cmd
}

fn resolve_worker_command(app: &AppHandle) -> Option<WorkerCommand> {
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
                return Some(WorkerCommand::Standalone(direct));
            }
            let binaries_sub = exe_dir.join("binaries").join(bin_name);
            if binaries_sub.is_file() {
                return Some(WorkerCommand::Standalone(binaries_sub));
            }
        }
    }

    // 2. Locate worker.py for development / local Python environment
    let mut script_candidates = vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("stt-worker")
            .join("worker.py"),
        PathBuf::from("stt-worker/worker.py"),
        PathBuf::from("src-tauri/stt-worker/worker.py"),
    ];

    if let Ok(res_dir) = app.path().resource_dir() {
        script_candidates.push(res_dir.join("stt-worker").join("worker.py"));
    }

    let script = script_candidates.into_iter().find(|p| p.is_file())?;

    // Check dedicated .venv inside stt-worker first
    if let Some(worker_dir) = script.parent() {
        let venv_python = if cfg!(target_os = "windows") {
            worker_dir.join(".venv").join("Scripts").join("python.exe")
        } else {
            worker_dir.join(".venv").join("bin").join("python")
        };
        if venv_python.is_file() {
            return Some(WorkerCommand::Python {
                program: venv_python.to_string_lossy().to_string(),
                script,
            });
        }
    }

    let python_candidates = if cfg!(target_os = "windows") {
        vec!["python", "python3"]
    } else {
        vec!["python3", "python"]
    };

    for prog in python_candidates {
        let mut probe = Command::new(prog);
        probe.arg("--version").stdout(Stdio::null()).stderr(Stdio::null());
        #[cfg(target_os = "windows")]
        probe.creation_flags(CREATE_NO_WINDOW);

        if let Ok(status) = probe.status() {
            if status.success() {
                return Some(WorkerCommand::Python {
                    program: prog.to_string(),
                    script,
                });
            }
        }
    }

    None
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
