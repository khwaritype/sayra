import {
  AlertTriangle,
  Cpu,
  Download,
  Globe,
  Loader2,
  Mic,
  Play,
  RefreshCw,
  ShieldCheck,
  Square,
  X,
} from 'lucide-react';
import { SUPPORTED_LANGUAGES } from '../data/mockData';
import type {
  AppErrorState,
  LanguageOption,
  MicrophoneDevice,
  SessionLifecycleState,
  SttConfig,
  SttDownloadProgressPayload,
  SttStatusCode,
  SubsystemStatusItem,
  SubtitleLine,
} from '../types/sayra';
import { StatusPanel } from '../components/StatusPanel';
import { SubtitlePreview } from '../components/SubtitlePreview';

interface DashboardPageProps {
  microphones: MicrophoneDevice[];
  isRefreshingMics: boolean;
  needsPermissionForLabels: boolean;
  selectedMicId: string;
  onSelectMic: (id: string) => void;
  onRefreshMics: () => void;
  onRequestMicPermission: () => void;
  selectedLanguage: LanguageOption['code'];
  onSelectLanguage: (code: LanguageOption['code']) => void;
  selectedLanguageMeta: LanguageOption;
  sttConfig: SttConfig | null;
  sttStatus: SttStatusCode;
  downloadProgress: SttDownloadProgressPayload | null;
  onSelectModel: (modelId: string) => void;
  onDownloadModel: (modelId?: string) => void;
  runtimeMode: 'tauri' | 'web-audio';
  lifecycle: SessionLifecycleState;
  errorState: AppErrorState | null;
  onDismissError: () => void;
  micLevel: number;
  peakLevel: number;
  micDb: number;
  isClipping: boolean;
  subsystems: SubsystemStatusItem[];
  partialSubtitle: SubtitleLine | null;
  latestFinalSubtitle: SubtitleLine | null;
  historySubtitles: SubtitleLine[];
  onToggleSession: () => void;
  onTriggerSample: (customText?: string) => void;
  onClearPreview: () => void;
}

export function DashboardPage({
  microphones,
  isRefreshingMics,
  needsPermissionForLabels,
  selectedMicId,
  onSelectMic,
  onRefreshMics,
  onRequestMicPermission,
  selectedLanguage,
  onSelectLanguage,
  selectedLanguageMeta,
  sttConfig,
  sttStatus,
  downloadProgress,
  onSelectModel,
  onDownloadModel,
  runtimeMode,
  lifecycle,
  errorState,
  onDismissError,
  micLevel,
  peakLevel,
  micDb,
  isClipping,
  subsystems,
  partialSubtitle,
  latestFinalSubtitle,
  historySubtitles,
  onToggleSession,
  onTriggerSample,
  onClearPreview,
}: DashboardPageProps) {
  const isLive = lifecycle === 'live';
  const isBusy =
    lifecycle === 'starting' ||
    lifecycle === 'stopping' ||
    downloadProgress !== null;
  const hasMicrophones = microphones.length > 0;

  const activeModelOption = sttConfig?.availableModels.find(
    (m) => m.id === sttConfig.activeModel,
  );
  const activeModelName = activeModelOption?.label ?? 'Whisper Base';

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      {/* Explicit Model Download Progress Banner */}
      {downloadProgress && (
        <div
          role="status"
          className="rounded-xl border border-amber-500/40 bg-amber-950/25 p-4"
        >
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-2.5">
              <Loader2 className="h-4 w-4 shrink-0 animate-spin text-amber-400" />
              <span className="text-sm font-medium text-amber-100">
                {downloadProgress.message}
              </span>
            </div>
            <span className="font-mono-tabular text-xs font-semibold text-amber-300">
              {downloadProgress.percent}%
            </span>
          </div>
          <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-amber-400 transition-[width] duration-200"
              style={{ width: `${downloadProgress.percent}%` }}
            />
          </div>
        </div>
      )}

      {/* Real Audio / STT Error Callout */}
      {errorState && (
        <div
          role="alert"
          className="flex flex-col gap-3 rounded-xl border border-rose-500/40 bg-rose-950/30 p-4 sm:flex-row sm:items-start sm:justify-between"
        >
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
            <div>
              <h2 className="font-display text-sm font-semibold text-rose-200">
                {errorState.title}
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-rose-200/80">
                {errorState.message}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0 pl-8 sm:pl-0">
            {errorState.code === 'MODEL_NOT_FOUND' && runtimeMode === 'tauri' && (
              <button
                type="button"
                onClick={() => onDownloadModel(errorState.model ?? undefined)}
                disabled={downloadProgress !== null}
                className="inline-flex min-h-[36px] items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-emerald-500 disabled:opacity-50 whitespace-nowrap shrink-0"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Unduh Model Lokal</span>
              </button>
            )}
            {errorState.code === 'PERMISSION_DENIED' && (
              <button
                type="button"
                onClick={onRequestMicPermission}
                className="inline-flex min-h-[36px] items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-rose-500 whitespace-nowrap shrink-0"
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                <span>Coba Izinkan Lagi</span>
              </button>
            )}
            <button
              type="button"
              onClick={onRefreshMics}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-lg border border-rose-400/30 bg-rose-950/60 px-3 py-1.5 text-xs font-medium text-rose-100 transition-colors hover:bg-rose-900/60 whitespace-nowrap shrink-0"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Muat Ulang</span>
            </button>
            <button
              type="button"
              onClick={onDismissError}
              aria-label="Tutup pesan error"
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg text-rose-300 transition-colors hover:bg-rose-900/50 hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}

      {/* Main 2-Column Studio Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:items-start">
        {/* Left Column: Primary Controls & Subsystem Status */}
        <div className="space-y-6 lg:col-span-5">
          <section
            aria-label="Kontrol Live Caption"
            className="rounded-xl border border-slate-800/80 bg-[#121824] p-5"
          >
            <div className="pb-4 border-b border-slate-800/70">
              <h1 className="font-display text-lg font-bold text-slate-50">
                Live Caption
              </h1>
              <p className="mt-1 text-xs text-slate-400">
                Pilih mikrofon, bahasa, dan model Whisper lokal, lalu tekan
                Start untuk memulai.
              </p>
            </div>

            {/* Primary Start / Stop Action */}
            <div className="py-5 border-b border-slate-800/70">
              <button
                type="button"
                onClick={onToggleSession}
                disabled={isBusy || (!isLive && !hasMicrophones)}
                className={`flex min-h-[48px] w-full items-center justify-center gap-2.5 rounded-xl px-5 py-3 font-display text-sm font-semibold transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-offset-2 focus-visible:ring-offset-[#121824] disabled:cursor-not-allowed disabled:opacity-50 whitespace-nowrap ${
                  isLive
                    ? 'bg-rose-600 text-white hover:bg-rose-500 focus-visible:ring-rose-400'
                    : 'bg-emerald-600 text-white hover:bg-emerald-500 focus-visible:ring-emerald-400'
                }`}
              >
                {isBusy ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>
                      {lifecycle === 'starting'
                        ? 'Menyiapkan Engine...'
                        : downloadProgress
                          ? 'Mengunduh Model...'
                          : 'Menghentikan...'}
                    </span>
                  </>
                ) : isLive ? (
                  <>
                    <Square className="h-4 w-4 fill-current" />
                    <span>STOP CAPTION</span>
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4 fill-current" />
                    <span>START CAPTION</span>
                  </>
                )}
              </button>
            </div>

            {/* Microphone, Language & Local Model Selectors */}
            <div className="space-y-4 pt-5">
              {/* Microphone Selector */}
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label
                    htmlFor="mic-select"
                    className="flex items-center gap-1.5 text-xs font-medium text-slate-300"
                  >
                    <Mic className="h-3.5 w-3.5 text-slate-400" />
                    <span>Microphone</span>
                  </label>

                  <button
                    type="button"
                    onClick={onRefreshMics}
                    disabled={isRefreshingMics || isLive || isBusy}
                    className="inline-flex items-center gap-1 text-xs text-slate-400 transition-colors hover:text-slate-200 disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-none focus-visible:underline whitespace-nowrap"
                  >
                    <RefreshCw
                      className={`h-3 w-3 ${isRefreshingMics ? 'animate-spin' : ''}`}
                    />
                    <span>Muat ulang</span>
                  </button>
                </div>

                <select
                  id="mic-select"
                  value={selectedMicId}
                  disabled={
                    isLive || isBusy || isRefreshingMics || !hasMicrophones
                  }
                  onChange={(e) => onSelectMic(e.target.value)}
                  className="h-10 w-full rounded-lg border border-slate-700/80 bg-[#0B0F17] px-3 text-sm text-slate-100 transition-colors focus:border-emerald-500/60 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {isRefreshingMics && !hasMicrophones ? (
                    <option value="">Mendeteksi perangkat mikrofon...</option>
                  ) : !hasMicrophones ? (
                    <option value="">
                      Tidak ada mikrofon yang tersedia
                    </option>
                  ) : (
                    microphones.map((mic) => (
                      <option key={mic.id} value={mic.id}>
                        {mic.isDefault ? `Default — ${mic.name}` : mic.name}
                      </option>
                    ))
                  )}
                </select>

                {needsPermissionForLabels && !isLive && (
                  <div className="mt-2 flex items-center justify-between gap-2">
                    <span className="text-[11px] text-slate-400">
                      Nama perangkat masih disembunyikan browser.
                    </span>
                    <button
                      type="button"
                      onClick={onRequestMicPermission}
                      disabled={isRefreshingMics}
                      className="text-xs font-medium text-emerald-400 hover:text-emerald-300 hover:underline whitespace-nowrap shrink-0"
                    >
                      Izinkan & Deteksi Nama
                    </button>
                  </div>
                )}
              </div>

              {/* Language Selector */}
              <div>
                <label
                  htmlFor="language-select"
                  className="flex items-center gap-1.5 text-xs font-medium text-slate-300 mb-1.5"
                >
                  <Globe className="h-3.5 w-3.5 text-slate-400" />
                  <span>Bahasa Pengenalan Suara</span>
                </label>

                <select
                  id="language-select"
                  value={selectedLanguage}
                  onChange={(e) =>
                    onSelectLanguage(e.target.value as LanguageOption['code'])
                  }
                  className="h-10 w-full rounded-lg border border-slate-700/80 bg-[#0B0F17] px-3 text-sm text-slate-100 transition-colors focus:border-emerald-500/60 focus:outline-none focus:ring-2 focus:ring-emerald-500/20"
                >
                  {SUPPORTED_LANGUAGES.map((lang) => (
                    <option key={lang.code} value={lang.code}>
                      {lang.name} ({lang.nativeLabel})
                    </option>
                  ))}
                </select>
              </div>

              {/* Local STT Model Selector */}
              {sttConfig && (
                <div>
                  <div className="flex items-center justify-between mb-1.5">
                    <label
                      htmlFor="model-select"
                      className="flex items-center gap-1.5 text-xs font-medium text-slate-300"
                    >
                      <Cpu className="h-3.5 w-3.5 text-slate-400" />
                      <span>Model AI Lokal (faster-whisper)</span>
                    </label>
                    {runtimeMode === 'tauri' &&
                      activeModelOption &&
                      !activeModelOption.isInstalled && (
                        <button
                          type="button"
                          onClick={() => onDownloadModel(activeModelOption.id)}
                          disabled={isLive || isBusy}
                          className="inline-flex items-center gap-1 text-xs font-medium text-emerald-400 hover:text-emerald-300 hover:underline disabled:opacity-40 whitespace-nowrap"
                        >
                          <Download className="h-3 w-3" />
                          <span>Unduh Model</span>
                        </button>
                      )}
                  </div>

                  <select
                    id="model-select"
                    value={sttConfig.activeModel}
                    disabled={isLive || isBusy}
                    onChange={(e) => onSelectModel(e.target.value)}
                    className="h-10 w-full rounded-lg border border-slate-700/80 bg-[#0B0F17] px-3 text-sm text-slate-100 transition-colors focus:border-emerald-500/60 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 disabled:cursor-not-allowed disabled:opacity-60"
                  >
                    {sttConfig.availableModels.map((model) => (
                      <option key={model.id} value={model.id}>
                        {model.label} (~{model.approxSizeMb} MB)
                        {runtimeMode === 'tauri'
                          ? model.isInstalled
                            ? ' · Tersimpan Lokal'
                            : ' · Belum Diunduh'
                          : ''}
                      </option>
                    ))}
                  </select>
                  <p className="mt-1.5 text-[11px] text-slate-500">
                    {activeModelOption?.description}
                  </p>
                </div>
              )}
            </div>
          </section>

          {/* 3-Subsystem Status Panel (Microphone, AI/STT, Subtitle) */}
          <StatusPanel
            subsystems={subsystems}
            micLevel={micLevel}
            peakLevel={peakLevel}
            micDb={micDb}
            isClipping={isClipping}
            isLive={isLive}
            activeModelName={activeModelName}
          />
        </div>

        {/* Right Column: Live Subtitle Preview Stage & Transcript Feed */}
        <div className="lg:col-span-7">
          <SubtitlePreview
            isLive={isLive}
            runtimeMode={runtimeMode}
            sttStatus={sttStatus}
            language={selectedLanguageMeta}
            partialSubtitle={partialSubtitle}
            latestFinalSubtitle={latestFinalSubtitle}
            historySubtitles={historySubtitles}
            onTriggerSample={onTriggerSample}
            onClearPreview={onClearPreview}
          />
        </div>
      </div>
    </div>
  );
}
