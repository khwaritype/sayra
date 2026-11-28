import { invoke, isTauri } from '@tauri-apps/api/core';
import { listen, type UnlistenFn } from '@tauri-apps/api/event';
import type {
  AppErrorCode,
  AppErrorState,
  AudioLevelPayload,
  LanguageOption,
  MicrophoneDevice,
  SttConfig,
  SttDownloadProgressPayload,
  SttStatusPayload,
  SttTranscriptPayload,
} from '../types/sayra';
import {
  listWebMicrophones,
  mapWebAudioError,
  requestWebMicrophonePermission,
  startWebAudioCapture,
  stopWebAudioCapture,
} from './webAudioCapture';

export interface BridgeSessionResult {
  startedAt: number;
  runtime: 'tauri' | 'web-audio';
  message: string;
  deviceName: string;
}

export interface MicrophoneScanResult {
  devices: MicrophoneDevice[];
  needsPermissionForLabels: boolean;
}

interface TauriAudioErrorPayload {
  code: string;
  title: string;
  message: string;
}

interface TauriSttErrorPayload {
  code: string;
  title: string;
  message: string;
  model?: string | null;
}

export interface SessionEventHandlers {
  onLevel: (payload: AudioLevelPayload) => void;
  onAudioError: (err: AppErrorState) => void;
  onSttStatus: (payload: SttStatusPayload) => void;
  onSttTranscript: (payload: SttTranscriptPayload) => void;
  onSttError: (err: AppErrorState) => void;
}

const BROWSER_STT_CONFIG: SttConfig = {
  engine: 'faster-whisper',
  activeModel: 'base',
  defaultLanguage: 'id',
  preferredDevice: 'cpu',
  cpuComputeType: 'int8',
  modelsDir: 'AppData/Local/Sayra/models (Desktop Tauri)',
  realtimeTuning: {
    pcmChunkMs: 50,
    partialIntervalMs: 300,
    minInferenceAudioMs: 350,
    silenceDurationMs: 450,
    maxPartialWindowMs: 2800,
    maxUtteranceMs: 6500,
  },
  availableModels: [
    {
      id: 'tiny',
      label: 'Whisper Tiny',
      approxSizeMb: 75,
      description: 'Paling ringan untuk CPU spesifikasi rendah',
      isInstalled: false,
    },
    {
      id: 'base',
      label: 'Whisper Base',
      approxSizeMb: 145,
      description: 'Seimbang & cepat untuk development realtime (Default)',
      isInstalled: false,
    },
    {
      id: 'small',
      label: 'Whisper Small',
      approxSizeMb: 465,
      description: 'Akurasi Bahasa Indonesia lebih tinggi',
      isInstalled: false,
    },
  ],
};

let activeUnlisteners: UnlistenFn[] = [];
let browserSelectedModel = 'base';

export function isTauriRuntime(): boolean {
  return isTauri();
}

function mapCode(rawCode: string, fallback: AppErrorCode): AppErrorCode {
  const valid: AppErrorCode[] = [
    'NO_DEVICES',
    'PERMISSION_DENIED',
    'DEVICE_NOT_FOUND',
    'DEVICE_DISCONNECTED',
    'DEVICE_BUSY',
    'UNSUPPORTED',
    'CAPTURE_FAILED',
    'MODEL_NOT_FOUND',
    'STT_RUNTIME_MISSING',
    'STT_LOAD_FAILED',
    'STT_INFERENCE_FAILED',
    'STT_WORKER_EXITED',
    'MODEL_DOWNLOAD_FAILED',
  ];
  return valid.includes(rawCode as AppErrorCode)
    ? (rawCode as AppErrorCode)
    : fallback;
}

function normalizeTauriError(err: unknown): AppErrorState {
  const raw =
    typeof err === 'string'
      ? err
      : err instanceof Error
        ? err.message
        : String(err);
  const lower = raw.toLowerCase();

  if (lower.includes('faster-whisper') || lower.includes('runtime')) {
    return {
      code: 'STT_RUNTIME_MISSING',
      title: 'Runtime faster-whisper lokal belum tersedia',
      message: raw,
      recoverable: true,
    };
  }

  if (lower.includes('tidak ada perangkat') || lower.includes('tidak ditemukan')) {
    return {
      code: 'NO_DEVICES',
      title: 'Mikrofon tidak tersedia',
      message: raw,
      recoverable: true,
    };
  }

  if (lower.includes('izin') || lower.includes('privasi') || lower.includes('diblokir')) {
    return {
      code: 'PERMISSION_DENIED',
      title: 'Akses mikrofon ditolak',
      message: raw,
      recoverable: true,
    };
  }

  if (lower.includes('digunakan aplikasi lain') || lower.includes('eksklusif')) {
    return {
      code: 'DEVICE_BUSY',
      title: 'Mikrofon sedang digunakan',
      message: raw,
      recoverable: true,
    };
  }

  return {
    code: 'CAPTURE_FAILED',
    title: 'Gagal memulai sesi audio & STT',
    message: raw,
    recoverable: true,
  };
}

function clearTauriListeners(): void {
  activeUnlisteners.forEach((unlisten) => {
    try {
      unlisten();
    } catch {
      // ignore cleanup error
    }
  });
  activeUnlisteners = [];
}

export const sayraBridge = {
  async listMicrophones(): Promise<MicrophoneScanResult> {
    if (isTauriRuntime()) {
      try {
        const devices = await invoke<MicrophoneDevice[]>('list_microphones');
        return { devices, needsPermissionForLabels: false };
      } catch (err) {
        throw normalizeTauriError(err);
      }
    }

    try {
      return await listWebMicrophones();
    } catch (err) {
      throw mapWebAudioError(err);
    }
  },

  async requestMicrophonePermission(): Promise<MicrophoneScanResult> {
    if (isTauriRuntime()) {
      return this.listMicrophones();
    }
    try {
      return await requestWebMicrophonePermission();
    } catch (err) {
      throw mapWebAudioError(err);
    }
  },

  async getSttConfig(): Promise<SttConfig> {
    if (isTauriRuntime()) {
      return invoke<SttConfig>('get_stt_config');
    }
    return {
      ...BROWSER_STT_CONFIG,
      activeModel: browserSelectedModel,
    };
  },

  async setSttModel(modelId: string): Promise<SttConfig> {
    if (isTauriRuntime()) {
      return invoke<SttConfig>('set_stt_model', { modelId });
    }
    browserSelectedModel = modelId;
    return {
      ...BROWSER_STT_CONFIG,
      activeModel: modelId,
    };
  },

  async setSessionLanguage(language: LanguageOption['code']): Promise<void> {
    if (isTauriRuntime()) {
      await invoke('set_session_language', { language });
    }
  },

  async downloadSttModel(
    modelId: string,
    handlers: {
      onProgress: (payload: SttDownloadProgressPayload) => void;
      onStatus: (payload: SttStatusPayload) => void;
      onError: (err: AppErrorState) => void;
    },
  ): Promise<void> {
    if (!isTauriRuntime()) {
      throw {
        code: 'STT_RUNTIME_MISSING',
        title: 'Unduhan model hanya tersedia di aplikasi desktop',
        message:
          'Model Whisper lokal disimpan di komputer melalui aplikasi desktop Tauri, bukan di browser.',
        recoverable: false,
      } satisfies AppErrorState;
    }

    const unlisteners: UnlistenFn[] = [];
    const cleanup = () => {
      unlisteners.forEach((u) => {
        try {
          u();
        } catch {
          // ignore
        }
      });
    };

    const uProg = await listen<SttDownloadProgressPayload>(
      'stt-download-progress',
      (ev) => handlers.onProgress(ev.payload),
    );
    unlisteners.push(uProg);

    const uStatus = await listen<SttStatusPayload>('stt-status', (ev) => {
      handlers.onStatus(ev.payload);
      if (ev.payload.status === 'ready') {
        cleanup();
      }
    });
    unlisteners.push(uStatus);

    const uErr = await listen<TauriSttErrorPayload>('stt-error', (ev) => {
      cleanup();
      handlers.onError({
        code: mapCode(ev.payload.code, 'MODEL_DOWNLOAD_FAILED'),
        title: ev.payload.title,
        message: ev.payload.message,
        recoverable: true,
        model: ev.payload.model,
      });
    });
    unlisteners.push(uErr);

    try {
      await invoke('download_stt_model', { modelId });
    } catch (err) {
      cleanup();
      throw normalizeTauriError(err);
    }
  },

  async startSession(
    microphoneId: string,
    language: LanguageOption['code'],
    handlers: SessionEventHandlers,
  ): Promise<BridgeSessionResult> {
    if (isTauriRuntime()) {
      clearTauriListeners();

      const uLevel = await listen<AudioLevelPayload>('audio-level', (event) => {
        handlers.onLevel(event.payload);
      });
      const uAudioErr = await listen<TauriAudioErrorPayload>(
        'audio-error',
        (event) => {
          clearTauriListeners();
          handlers.onAudioError({
            code: mapCode(event.payload.code, 'DEVICE_DISCONNECTED'),
            title: event.payload.title,
            message: event.payload.message,
            recoverable: true,
          });
        },
      );
      const uSttStatus = await listen<SttStatusPayload>(
        'stt-status',
        (event) => {
          handlers.onSttStatus(event.payload);
        },
      );
      const uSttTranscript = await listen<SttTranscriptPayload>(
        'stt-transcript',
        (event) => {
          handlers.onSttTranscript(event.payload);
        },
      );
      const uSttErr = await listen<TauriSttErrorPayload>(
        'stt-error',
        (event) => {
          handlers.onSttError({
            code: mapCode(event.payload.code, 'STT_LOAD_FAILED'),
            title: event.payload.title,
            message: event.payload.message,
            recoverable: true,
            model: event.payload.model,
          });
        },
      );

      activeUnlisteners = [
        uLevel,
        uAudioErr,
        uSttStatus,
        uSttTranscript,
        uSttErr,
      ];

      try {
        return await invoke<BridgeSessionResult>('start_session', {
          microphoneId,
          language,
        });
      } catch (err) {
        clearTauriListeners();
        throw normalizeTauriError(err);
      }
    }

    try {
      const info = await startWebAudioCapture(
        microphoneId,
        handlers.onLevel,
        handlers.onAudioError,
      );
      handlers.onSttStatus({
        status: 'unavailable_in_browser',
        message:
          'Audio aktif, tetapi faster-whisper lokal hanya berjalan di aplikasi desktop Tauri.',
      });
      return {
        startedAt: Date.now(),
        runtime: 'web-audio',
        message: `Audio capture aktif (${info.deviceName})`,
        deviceName: info.deviceName,
      };
    } catch (err) {
      throw mapWebAudioError(err);
    }
  },

  async stopSession(): Promise<{ runtime: 'tauri' | 'web-audio' }> {
    if (isTauriRuntime()) {
      clearTauriListeners();
      try {
        return await invoke<{ runtime: 'tauri' | 'web-audio' }>('stop_session');
      } catch {
        return { runtime: 'tauri' };
      }
    }

    await stopWebAudioCapture();
    return { runtime: 'web-audio' };
  },
};
