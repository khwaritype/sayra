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
    pub preferred_device: String,
    pub cpu_compute_type: String,
    pub models_dir: String,
    pub available_models: Vec<SttModelOption>,
}

fn default_hf_hub_dir() -> Option<PathBuf> {
    if let Ok(hf_hub) = std::env::var("HUGGINGFACE_HUB_CACHE") {
        if !hf_hub.trim().is_empty() {
            return Some(PathBuf::from(hf_hub));
        }
    }
    if let Ok(hf_home) = std::env::var("HF_HOME") {
        if !hf_home.trim().is_empty() {
            return Some(PathBuf::from(hf_home).join("hub"));
        }
    }
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .ok()?;
    Some(
        PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("hub"),
    )
}

fn dir_has_snapshot_model(hf_repo_dir: &Path) -> bool {
    let snapshots = hf_repo_dir.join("snapshots");
    if let Ok(entries) = std::fs::read_dir(&snapshots) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() && p.join("model.bin").is_file() {
                return true;
            }
        }
    }
    false
}

pub fn is_model_installed(models_dir: &Path, model_id: &str) -> bool {
    let direct_dir = models_dir.join(model_id);
    if direct_dir.is_dir() {
        if let Ok(mut entries) = std::fs::read_dir(&direct_dir) {
            if entries.next().is_some() {
                return true;
            }
        }
    }

    let repo_folder = format!("models--Systran--faster-whisper-{}", model_id);
    let local_hf_dir = models_dir.join(&repo_folder);
    if dir_has_snapshot_model(&local_hf_dir) || local_hf_dir.is_dir() {
        return true;
    }

    if let Some(hub_dir) = default_hf_hub_dir() {
        let global_hf_dir = hub_dir.join(&repo_folder);
        if dir_has_snapshot_model(&global_hf_dir) {
            return true;
        }
    }

    false
}

pub fn build_stt_config(
    active_model: &str,
    default_language: &str,
    models_dir: &PathBuf,
) -> SttConfig {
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
        preferred_device: "auto".to_string(),
        cpu_compute_type: "int8".to_string(),
        models_dir: models_dir.to_string_lossy().to_string(),
        available_models,
    }
}
