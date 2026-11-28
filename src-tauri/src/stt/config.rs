use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SttModelOption {
    pub id: String,
    pub label: String,
    pub approx_size_mb: u32,
    pub description: String,
    pub is_installed: bool,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SttConfig {
    pub engine: String,
    pub active_model: String,
    pub default_language: String,
    pub models_dir: String,
    pub available_models: Vec<SttModelOption>,
}

pub fn is_model_installed(models_dir: &Path, model_id: &str) -> bool {
    let direct_dir = models_dir.join(model_id);
    if direct_dir.is_dir() {
        // Check that model directory is non-empty (contains config.json / model.bin)
        if let Ok(mut entries) = std::fs::read_dir(&direct_dir) {
            if entries.next().is_some() {
                return true;
            }
        }
    }

    // Also detect HuggingFace cache layout if created by faster-whisper
    let hf_cache_dir = models_dir.join(format!("models--Systran--faster-whisper-{}", model_id));
    hf_cache_dir.is_dir()
}

pub fn build_stt_config(active_model: &str, default_language: &str, models_dir: &PathBuf) -> SttConfig {
    let catalog = vec![
        ("tiny", "Whisper Tiny", 75, "Paling ringan untuk CPU spesifikasi rendah"),
        ("base", "Whisper Base", 145, "Seimbang & cepat untuk development realtime (Default)"),
        ("small", "Whisper Small", 465, "Akurasi Bahasa Indonesia lebih tinggi"),
    ];

    let available_models = catalog
        .into_iter()
        .map(|(id, label, approx_size_mb, description)| SttModelOption {
            id: id.to_string(),
            label: label.to_string(),
            approx_size_mb,
            description: description.to_string(),
            is_installed: is_model_installed(models_dir, id),
        })
        .collect();

    SttConfig {
        engine: "faster-whisper".to_string(),
        active_model: active_model.to_string(),
        default_language: default_language.to_string(),
        models_dir: models_dir.to_string_lossy().to_string(),
        available_models,
    }
}
