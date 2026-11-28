mod audio;
mod stt;

use audio::{AudioCaptureState, BridgeSessionResult, MicrophoneDevice, StopSessionResult};
use std::sync::mpsc;
use stt::{config::SttConfig, SttManager};
use tauri::{AppHandle, Manager, State, WindowEvent};

#[tauri::command]
fn list_microphones() -> Result<Vec<MicrophoneDevice>, String> {
    audio::list_input_devices()
}

#[tauri::command]
fn get_stt_config(app: AppHandle, stt_state: State<'_, SttManager>) -> SttConfig {
    stt_state.get_config(&app)
}

#[tauri::command]
fn set_stt_model(
    app: AppHandle,
    stt_state: State<'_, SttManager>,
    model_id: String,
) -> Result<SttConfig, String> {
    stt_state.set_model(&app, model_id)
}

#[tauri::command]
fn set_session_language(stt_state: State<'_, SttManager>, language: String) {
    stt_state.set_language(&language);
}

#[tauri::command]
fn download_stt_model(
    app: AppHandle,
    stt_state: State<'_, SttManager>,
    model_id: Option<String>,
) -> Result<(), String> {
    stt_state.download_model(app, model_id)
}

#[tauri::command]
fn start_session(
    app: AppHandle,
    audio_state: State<'_, AudioCaptureState>,
    stt_state: State<'_, SttManager>,
    microphone_id: String,
    language: String,
) -> Result<BridgeSessionResult, String> {
    // Bounded channel decoupling Phase 2 audio capture from Phase 3 local STT (50ms chunks)
    let (pcm_tx, pcm_rx) = mpsc::sync_channel::<Vec<f32>>(128);

    let capture_result = audio::start_capture(
        app.clone(),
        &audio_state,
        microphone_id,
        language.clone(),
        Some(pcm_tx),
    )?;

    if let Err(err) = stt_state.start(
        app,
        language,
        capture_result.sample_rate_hz,
        capture_result.channels,
        pcm_rx,
    ) {
        audio_state.stop_active();
        return Err(err);
    }

    Ok(capture_result)
}

#[tauri::command]
fn stop_session(
    audio_state: State<'_, AudioCaptureState>,
    stt_state: State<'_, SttManager>,
) -> StopSessionResult {
    audio_state.stop_active();
    stt_state.stop();
    StopSessionResult {
        runtime: "tauri".to_string(),
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(AudioCaptureState::new())
        .manage(SttManager::new())
        .on_window_event(|window, event| {
            if let WindowEvent::Destroyed = event {
                window.state::<AudioCaptureState>().stop_active();
                window.state::<SttManager>().stop();
            }
        })
        .invoke_handler(tauri::generate_handler![
            list_microphones,
            get_stt_config,
            set_stt_model,
            set_session_language,
            download_stt_model,
            start_session,
            stop_session
        ])
        .run(tauri::generate_context!())
        .expect("error while running Sayra Tauri application");
}
