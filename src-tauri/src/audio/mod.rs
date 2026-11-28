use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::Serialize;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::SyncSender,
    Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct MicrophoneDevice {
    pub id: String,
    pub name: String,
    pub channel_info: String,
    pub sample_rate_hz: u32,
    pub is_default: bool,
    pub is_available: bool,
    pub source: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct AudioLevelPayload {
    pub level: u8,
    pub peak_level: u8,
    pub db: f32,
    pub clipping: bool,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct AudioErrorPayload {
    pub code: String,
    pub title: String,
    pub message: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct BridgeSessionResult {
    pub started_at: u64,
    pub runtime: String,
    pub message: String,
    pub device_name: String,
    pub sample_rate_hz: u32,
    pub channels: u16,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct StopSessionResult {
    pub runtime: String,
}

struct CaptureWorker {
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

pub struct AudioCaptureState {
    worker: Mutex<Option<CaptureWorker>>,
}

impl AudioCaptureState {
    pub fn new() -> Self {
        Self {
            worker: Mutex::new(None),
        }
    }

    pub fn stop_active(&self) {
        let existing = {
            let mut guard = self.worker.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };

        if let Some(mut worker) = existing {
            worker.stop_flag.store(true, Ordering::SeqCst);
            if let Some(handle) = worker.handle.take() {
                let _ = handle.join();
            }
        }
    }
}

/// Converts multi-channel interleaved PCM frames to anti-aliased mono 16kHz f32 chunks (~50ms = 800 samples)
/// in a single pass and forwards them non-blockingly to the decoupled STT channel.
struct Pcm16kConverter {
    channels: usize,
    in_rate: u32,
    phase: f64,
    prev_sample: f32,
    has_prev: bool,
    // 2nd-order Butterworth anti-aliasing lowpass state (Direct Form II Transposed)
    use_lowpass: bool,
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
    pending_16k: Vec<f32>,
    tx: Option<SyncSender<Vec<f32>>>,
}

impl Pcm16kConverter {
    fn new(channels: usize, in_rate: u32, tx: Option<SyncSender<Vec<f32>>>) -> Self {
        let rate = in_rate.max(8000);
        let use_lowpass = rate > 16000;
        let (b0, b1, b2, a1, a2) = if use_lowpass {
            let fc = 7000.0_f64.min(0.42 * rate as f64);
            let k = (std::f64::consts::PI * fc / rate as f64).tan();
            let norm = 1.0 / (1.0 + std::f64::consts::SQRT_2 * k + k * k);
            let b0 = k * k * norm;
            let b1 = 2.0 * b0;
            let b2 = b0;
            let a1 = 2.0 * (k * k - 1.0) * norm;
            let a2 = (1.0 - std::f64::consts::SQRT_2 * k + k * k) * norm;
            (b0, b1, b2, a1, a2)
        } else {
            (1.0, 0.0, 0.0, 0.0, 0.0)
        };

        Self {
            channels: channels.max(1),
            in_rate: rate,
            phase: 0.0,
            prev_sample: 0.0,
            has_prev: false,
            use_lowpass,
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
            pending_16k: Vec::with_capacity(1024),
            tx,
        }
    }

    #[inline]
    fn filter_sample(&mut self, sample: f32) -> f32 {
        if !self.use_lowpass {
            return sample;
        }
        let x = sample as f64;
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y as f32
    }

    fn push_mono_sample(&mut self, raw_sample: f32) {
        let sample = self.filter_sample(raw_sample);
        if self.in_rate == 16000 {
            self.pending_16k.push(sample);
        } else {
            if !self.has_prev {
                self.prev_sample = sample;
                self.has_prev = true;
                self.pending_16k.push(sample);
                return;
            }
            let step = 16000.0_f64 / (self.in_rate as f64);
            self.phase += step;
            while self.phase >= 1.0 {
                self.phase -= 1.0;
                // Exact fractional crossing within [prev_sample, sample]
                let frac = (1.0 - (self.phase / step)).clamp(0.0, 1.0) as f32;
                let interp = self.prev_sample + (sample - self.prev_sample) * frac;
                self.pending_16k.push(interp);
            }
            self.prev_sample = sample;
        }

        if self.pending_16k.len() >= 800 {
            if let Some(tx) = &self.tx {
                let chunk = std::mem::replace(&mut self.pending_16k, Vec::with_capacity(1024));
                let _ = tx.try_send(chunk);
            } else {
                self.pending_16k.clear();
            }
        }
    }

    fn push_f32_interleaved(&mut self, data: &[f32]) {
        if self.tx.is_none() {
            return;
        }
        let ch = self.channels;
        for frame in data.chunks(ch) {
            let sum: f32 = frame.iter().copied().sum();
            self.push_mono_sample(sum / frame.len() as f32);
        }
    }

    fn push_i16_interleaved(&mut self, data: &[i16]) {
        if self.tx.is_none() {
            return;
        }
        let ch = self.channels;
        for frame in data.chunks(ch) {
            let sum: f32 = frame.iter().map(|&v| v as f32 / i16::MAX as f32).sum();
            self.push_mono_sample(sum / frame.len() as f32);
        }
    }

    fn push_u16_interleaved(&mut self, data: &[u16]) {
        if self.tx.is_none() {
            return;
        }
        let ch = self.channels;
        for frame in data.chunks(ch) {
            let sum: f32 = frame
                .iter()
                .map(|&v| (v as f32 / u16::MAX as f32) * 2.0 - 1.0)
                .sum();
            self.push_mono_sample(sum / frame.len() as f32);
        }
    }
}

pub fn list_input_devices() -> Result<Vec<MicrophoneDevice>, String> {
    let host = cpal::default_host();
    let default_name = host.default_input_device().and_then(|dev| dev.name().ok());

    let devices = host.input_devices().map_err(|err| {
        format!(
            "Gagal membaca daftar perangkat audio sistem ({}). Pastikan layanan audio OS aktif.",
            err
        )
    })?;

    let mut result = Vec::new();
    for (idx, device) in devices.enumerate() {
        let name = device
            .name()
            .unwrap_or_else(|_| format!("Microphone {}", idx + 1));

        let (channel_info, sample_rate_hz, is_available) = match device.default_input_config() {
            Ok(cfg) => {
                let ch_label = match cfg.channels() {
                    1 => "Mono".to_string(),
                    2 => "Stereo".to_string(),
                    n => format!("{} ch", n),
                };
                let rate_hz = cfg.sample_rate().0;
                let rate_khz = (rate_hz as f32) / 1000.0;
                let formatted_rate = if (rate_khz.fract()).abs() < 0.05 {
                    format!("{:.0} kHz", rate_khz)
                } else {
                    format!("{:.1} kHz", rate_khz)
                };
                (format!("{} · {}", ch_label, formatted_rate), rate_hz, true)
            }
            Err(_) => ("Format audio tidak tersedia".to_string(), 0, false),
        };

        let is_default = default_name
            .as_ref()
            .map(|d| d == &name)
            .unwrap_or(idx == 0);

        result.push(MicrophoneDevice {
            id: name.clone(),
            name,
            channel_info,
            sample_rate_hz,
            is_default,
            is_available,
            source: "tauri-cpal".to_string(),
        });
    }

    if result.is_empty() {
        return Err(
            "Tidak ada perangkat mikrofon yang terdeteksi di komputer ini. Hubungkan mikrofon lalu klik Muat ulang."
                .to_string(),
        );
    }

    result.sort_by(|a, b| b.is_default.cmp(&a.is_default).then(a.name.cmp(&b.name)));
    Ok(result)
}

fn find_input_device(device_id: &str) -> Result<cpal::Device, String> {
    let host = cpal::default_host();

    if device_id.is_empty() || device_id == "default" {
        return host.default_input_device().ok_or_else(|| {
            "Mikrofon default tidak ditemukan. Pastikan mikrofon sudah terpasang dan aktif di pengaturan suara."
                .to_string()
        });
    }

    let devices = host
        .input_devices()
        .map_err(|_| "Tidak dapat mengakses perangkat input audio sistem saat ini.".to_string())?;

    for device in devices {
        if let Ok(name) = device.name() {
            if name == device_id {
                return Ok(device);
            }
        }
    }

    Err(format!(
        "Mikrofon \"{}\" tidak ditemukan atau sudah terputus. Muat ulang daftar mikrofon dan coba lagi.",
        device_id
    ))
}

fn compute_level_metrics(rms: f32, peak: f32) -> AudioLevelPayload {
    let clamped_rms = rms.max(1e-6);
    let db = (20.0 * clamped_rms.log10()).clamp(-60.0, 0.0);
    let normalized = ((db + 60.0) / 60.0 * 100.0).clamp(0.0, 100.0).round() as u8;

    let clamped_peak = peak.max(1e-6);
    let peak_db = (20.0 * clamped_peak.log10()).clamp(-60.0, 0.0);
    let peak_normalized = ((peak_db + 60.0) / 60.0 * 100.0)
        .clamp(0.0, 100.0)
        .round() as u8;

    AudioLevelPayload {
        level: normalized,
        peak_level: peak_normalized,
        db: (db * 10.0).round() / 10.0,
        clipping: peak >= 0.98,
    }
}

pub fn start_capture(
    app: AppHandle,
    state: &AudioCaptureState,
    device_id: String,
    language: String,
    pcm_tx: Option<SyncSender<Vec<f32>>>,
) -> Result<BridgeSessionResult, String> {
    state.stop_active();

    let device = find_input_device(&device_id)?;
    let device_name = device
        .name()
        .unwrap_or_else(|_| "Microphone Sistem".to_string());

    let supported_config = device.default_input_config().map_err(|_| {
        format!(
            "Mikrofon \"{}\" sedang digunakan aplikasi lain secara eksklusif atau aksesnya diblokir oleh pengaturan privasi sistem.",
            device_name
        )
    })?;

    let sample_format = supported_config.sample_format();
    let config: cpal::StreamConfig = supported_config.into();
    let channels = config.channels as usize;
    let in_rate = config.sample_rate.0;

    let stop_flag = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop_flag);
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();
    let thread_device_name = device_name.clone();

    let handle = thread::Builder::new()
        .name("sayra-audio-capture".to_string())
        .spawn(move || {
            let last_emit = Arc::new(Mutex::new(Instant::now() - Duration::from_millis(100)));
            let peak_hold = Arc::new(Mutex::new(0.0_f32));
            let mut converter = Pcm16kConverter::new(channels, in_rate, pcm_tx);

            let err_app = app.clone();
            let err_stop = Arc::clone(&thread_stop);
            let err_device = thread_device_name.clone();
            let err_fn = move |err: cpal::StreamError| {
                if !err_stop.swap(true, Ordering::SeqCst) {
                    let _ = err_app.emit(
                        "audio-error",
                        AudioErrorPayload {
                            code: "DEVICE_DISCONNECTED".to_string(),
                            title: "Koneksi mikrofon terputus".to_string(),
                            message: format!(
                                "Stream audio dari \"{}\" terhenti ({}). Periksa kabel atau izin mikrofon lalu mulai ulang.",
                                err_device, err
                            ),
                        },
                    );
                }
            };

            let build_result = match sample_format {
                cpal::SampleFormat::F32 => {
                    let emit_app = app.clone();
                    let emit_clock = Arc::clone(&last_emit);
                    let emit_peak = Arc::clone(&peak_hold);
                    device.build_input_stream(
                        &config,
                        move |data: &[f32], _| {
                            if data.is_empty() {
                                return;
                            }
                            converter.push_f32_interleaved(data);

                            let mut sum_sq = 0.0_f32;
                            let mut peak = 0.0_f32;
                            for &sample in data {
                                let abs = sample.abs();
                                if abs > peak {
                                    peak = abs;
                                }
                                sum_sq += sample * sample;
                            }
                            let rms = (sum_sq / data.len() as f32).sqrt();
                            emit_if_due(&emit_app, &emit_clock, &emit_peak, rms, peak);
                        },
                        err_fn,
                        None,
                    )
                }
                cpal::SampleFormat::I16 => {
                    let emit_app = app.clone();
                    let emit_clock = Arc::clone(&last_emit);
                    let emit_peak = Arc::clone(&peak_hold);
                    device.build_input_stream(
                        &config,
                        move |data: &[i16], _| {
                            if data.is_empty() {
                                return;
                            }
                            converter.push_i16_interleaved(data);

                            let mut sum_sq = 0.0_f32;
                            let mut peak = 0.0_f32;
                            for &raw in data {
                                let sample = raw as f32 / i16::MAX as f32;
                                let abs = sample.abs();
                                if abs > peak {
                                    peak = abs;
                                }
                                sum_sq += sample * sample;
                            }
                            let rms = (sum_sq / data.len() as f32).sqrt();
                            emit_if_due(&emit_app, &emit_clock, &emit_peak, rms, peak);
                        },
                        err_fn,
                        None,
                    )
                }
                cpal::SampleFormat::U16 => {
                    let emit_app = app.clone();
                    let emit_clock = Arc::clone(&last_emit);
                    let emit_peak = Arc::clone(&peak_hold);
                    device.build_input_stream(
                        &config,
                        move |data: &[u16], _| {
                            if data.is_empty() {
                                return;
                            }
                            converter.push_u16_interleaved(data);

                            let mut sum_sq = 0.0_f32;
                            let mut peak = 0.0_f32;
                            for &raw in data {
                                let sample = (raw as f32 / u16::MAX as f32) * 2.0 - 1.0;
                                let abs = sample.abs();
                                if abs > peak {
                                    peak = abs;
                                }
                                sum_sq += sample * sample;
                            }
                            let rms = (sum_sq / data.len() as f32).sqrt();
                            emit_if_due(&emit_app, &emit_clock, &emit_peak, rms, peak);
                        },
                        err_fn,
                        None,
                    )
                }
                unsupported => {
                    let _ = ready_tx.send(Err(format!(
                        "Format audio perangkat tidak didukung ({:?}).",
                        unsupported
                    )));
                    return;
                }
            };

            let stream = match build_result {
                Ok(s) => s,
                Err(err) => {
                    let _ = ready_tx.send(Err(format!(
                        "Gagal membuka stream mikrofon \"{}\": {}",
                        thread_device_name, err
                    )));
                    return;
                }
            };

            if let Err(err) = stream.play() {
                let _ = ready_tx.send(Err(format!(
                    "Mikrofon \"{}\" gagal mulai merekam ({}). Periksa izin mikrofon Windows.",
                    thread_device_name, err
                )));
                return;
            }

            let _ = ready_tx.send(Ok(()));

            while !thread_stop.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(25));
            }

            drop(stream);
        })
        .map_err(|err| format!("Gagal membuat thread audio capture: {}", err))?;

    match ready_rx.recv_timeout(Duration::from_secs(4)) {
        Ok(Ok(())) => {
            let mut guard = state.worker.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(CaptureWorker {
                stop_flag,
                handle: Some(handle),
            });

            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);

            Ok(BridgeSessionResult {
                started_at: now,
                runtime: "tauri".to_string(),
                message: format!(
                    "Audio capture aktif pada \"{}\" ({} Hz · {} ch · target: {}).",
                    device_name, in_rate, channels, language
                ),
                device_name,
                sample_rate_hz: in_rate,
                channels: channels as u16,
            })
        }
        Ok(Err(err_msg)) => {
            stop_flag.store(true, Ordering::SeqCst);
            let _ = handle.join();
            Err(err_msg)
        }
        Err(_) => {
            stop_flag.store(true, Ordering::SeqCst);
            let _ = handle.join();
            Err(format!(
                "Waktu habis saat membuka mikrofon \"{}\". Pastikan perangkat merespons.",
                device_name
            ))
        }
    }
}

fn emit_if_due(
    app: &AppHandle,
    last_emit: &Mutex<Instant>,
    peak_hold: &Mutex<f32>,
    rms: f32,
    peak: f32,
) {
    if let Ok(mut held) = peak_hold.lock() {
        *held = (*held * 0.85).max(peak);
    }

    let should_emit = match last_emit.try_lock() {
        Ok(mut ts) => {
            if ts.elapsed() >= Duration::from_millis(40) {
                *ts = Instant::now();
                true
            } else {
                false
            }
        }
        Err(_) => false,
    };

    if should_emit {
        let held_peak = peak_hold.lock().map(|g| *g).unwrap_or(peak);
        let payload = compute_level_metrics(rms, held_peak);
        let _ = app.emit("audio-level", payload);
    }
}
