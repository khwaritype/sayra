export type NavigationTab =
  | 'dashboard'
  | 'captions'
  | 'styles'
  | 'audio'
  | 'ai'
  | 'obs'
  | 'tiktok'
  | 'settings';

export type SessionLifecycleState =
  | 'ready'
  | 'starting'
  | 'live'
  | 'stopping'
  | 'error';

export type SubsystemHealth =
  | 'idle'
  | 'loading'
  | 'active'
  | 'warning'
  | 'error';

export interface SubsystemStatusItem {
  id: 'microphone' | 'stt' | 'subtitle';
  label: string;
  stateLabel: string;
  detail: string;
  health: SubsystemHealth;
}

export interface MicrophoneDevice {
  id: string;
  name: string;
  channelInfo: string;
  sampleRateHz: number;
  isDefault: boolean;
  isAvailable: boolean;
  source: 'tauri-cpal' | 'web-media';
}

export interface AudioLevelPayload {
  level: number;
  peakLevel: number;
  db: number;
  clipping: boolean;
}

export type SttStatusCode =
  | 'idle'
  | 'ready'
  | 'loading_model'
  | 'downloading_model'
  | 'listening'
  | 'transcribing'
  | 'error'
  | 'unavailable_in_browser';

export interface SttStatusPayload {
  status: SttStatusCode;
  message: string;
  model?: string | null;
  device?: string | null;
  computeType?: string | null;
}

export interface SttLatencyMetrics {
  audioCaptureMs: number;
  bufferWaitMs: number;
  partialQueueWaitMs: number;
  whisperInferenceMs: number;
  workerTotalMs: number;
  workerEmitAtMs: number;
  audioWindowMs: number;
  rms: number;
  peak: number;
  segmentCount: number;
  tokenCount: number;
  micSampleRateHz: number;
  micChannels: number;
  model: string;
  rustEmittedAtMs?: number | null;
}

export interface SttLatencySnapshot extends SttLatencyMetrics {
  uiUpdateMs: number;
  totalLatencyMs: number;
  isFinal: boolean;
  language: string;
  recordedAtLabel: string;
}

export interface AbBenchmarkStats {
  model: 'tiny' | 'base';
  samples: number;
  lastTotalMs: number;
  avgTotalMs: number;
  lastWhisperMs: number;
  avgWhisperMs: number;
  lastAudioDurationMs: number;
  lastText: string;
}

export interface SttTranscriptPayload {
  segmentId: string;
  text: string;
  isFinal: boolean;
  language: string;
  timestampMs: number;
  metrics?: SttLatencyMetrics | null;
}

export interface SttDownloadProgressPayload {
  model: string;
  percent: number;
  message: string;
}

export interface SttModelOption {
  id: string;
  label: string;
  approxSizeMb: number;
  description: string;
  isInstalled: boolean;
}

export interface RealtimeSttConfig {
  pcmChunkMs: number;
  partialIntervalMs: number;
  minInferenceAudioMs: number;
  silenceDurationMs: number;
  maxPartialWindowMs: number;
  maxUtteranceMs: number;
}

export interface SttConfig {
  engine: string;
  activeModel: string;
  defaultLanguage: string;
  preferredDevice?: string;
  cpuComputeType?: string;
  modelsDir: string;
  realtimeTuning?: RealtimeSttConfig;
  availableModels: SttModelOption[];
}

export type AppErrorCode =
  | 'NO_DEVICES'
  | 'PERMISSION_DENIED'
  | 'DEVICE_NOT_FOUND'
  | 'DEVICE_DISCONNECTED'
  | 'DEVICE_BUSY'
  | 'UNSUPPORTED'
  | 'CAPTURE_FAILED'
  | 'MODEL_NOT_FOUND'
  | 'STT_RUNTIME_MISSING'
  | 'STT_LOAD_FAILED'
  | 'STT_INFERENCE_FAILED'
  | 'STT_WORKER_EXITED'
  | 'MODEL_DOWNLOAD_FAILED';

export interface AppErrorState {
  code: AppErrorCode;
  title: string;
  message: string;
  recoverable: boolean;
  model?: string | null;
}

export interface LanguageOption {
  code: 'id' | 'en' | 'ms';
  name: string;
  nativeLabel: string;
  regionHint: string;
}

export interface SubtitleLine {
  id: string;
  text: string;
  isFinal: boolean;
  language: LanguageOption['code'];
  timestampLabel: string;
}

export interface FuturePhaseSpec {
  tab: Exclude<NavigationTab, 'dashboard'>;
  title: string;
  phaseNumber: number;
  summary: string;
  plannedItems: string[];
}
