import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  PREVIEW_SAMPLE_SENTENCES,
  SUPPORTED_LANGUAGES,
} from '../data/mockData';
import { isTauriRuntime, sayraBridge } from '../services/sayraBridge';
import type {
  AbBenchmarkStats,
  AppErrorState,
  AudioLevelPayload,
  LanguageOption,
  MicrophoneDevice,
  SessionLifecycleState,
  SttConfig,
  SttDownloadProgressPayload,
  SttLatencySnapshot,
  SttStatusCode,
  SttStatusPayload,
  SttTranscriptPayload,
  SubsystemStatusItem,
  SubtitleLine,
} from '../types/sayra';

function reconcileTranscriptText(raw: string): string {
  let words = raw.trim().replace(/\s+/g, ' ').split(' ').filter(Boolean);
  if (words.length <= 1) return words.join(' ');

  const normalize = (w: string) => w.toLowerCase().replace(/[.,!?]+$/g, '');
  for (const n of [3, 2, 1]) {
    const out: string[] = [];
    let i = 0;
    while (i < words.length) {
      const canCompare = i + 2 * n <= words.length;
      let isDup = false;
      if (canCompare) {
        isDup = true;
        for (let k = 0; k < n; k++) {
          if (normalize(words[i + k]) !== normalize(words[i + n + k])) {
            isDup = false;
            break;
          }
        }
      }
      if (isDup) {
        for (let k = 0; k < n; k++) {
          out.push(words[i + k]);
        }
        let j = i + n;
        while (j + n <= words.length) {
          let nextDup = true;
          for (let k = 0; k < n; k++) {
            if (normalize(words[j + k]) !== normalize(words[i + k])) {
              nextDup = false;
              break;
            }
          }
          if (!nextDup) break;
          j += n;
        }
        i = j;
      } else {
        out.push(words[i]);
        i += 1;
      }
    }
    words = out;
  }
  return words.join(' ');
}

function formatTimestamp(date = new Date()): string {
  return date.toLocaleTimeString('id-ID', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function mapSttStateLabel(
  status: SttStatusCode,
  isTauriEnv: boolean,
): string {
  if (!isTauriEnv && status === 'unavailable_in_browser') {
    return 'Perlu Tauri Desktop';
  }
  switch (status) {
    case 'ready':
      return 'STT siap';
    case 'loading_model':
    case 'downloading_model':
      return 'Memuat model';
    case 'listening':
      return 'Mendengarkan';
    case 'transcribing':
      return 'Mentranskripsi';
    case 'error':
      return 'Error';
    case 'idle':
    default:
      return isTauriEnv ? 'STT siap' : 'Mode Browser';
  }
}

export function useSayraSession() {
  const [microphones, setMicrophones] = useState<MicrophoneDevice[]>([]);
  const [isRefreshingMics, setIsRefreshingMics] = useState(true);
  const [needsPermissionForLabels, setNeedsPermissionForLabels] =
    useState(false);
  const [selectedMicId, setSelectedMicId] = useState<string>('');
  const [selectedLanguage, setSelectedLanguage] =
    useState<LanguageOption['code']>('id');

  const [lifecycle, setLifecycle] = useState<SessionLifecycleState>('ready');
  const [errorState, setErrorState] = useState<AppErrorState | null>(null);

  const [micLevel, setMicLevel] = useState<number>(0);
  const [peakLevel, setPeakLevel] = useState<number>(0);
  const [micDb, setMicDb] = useState<number>(-60);
  const [isClipping, setIsClipping] = useState<boolean>(false);

  const [sttConfig, setSttConfig] = useState<SttConfig | null>(null);
  const [sttStatus, setSttStatus] = useState<SttStatusCode>('idle');
  const [sttDetail, setSttDetail] = useState<string>(
    'Siap menggunakan faster-whisper lokal',
  );
  const [sttBackendLabel, setSttBackendLabel] = useState<string | null>(null);
  const [downloadProgress, setDownloadProgress] =
    useState<SttDownloadProgressPayload | null>(null);

  const [elapsedSeconds, setElapsedSeconds] = useState<number>(0);
  const [partialSubtitle, setPartialSubtitle] = useState<SubtitleLine | null>(
    null,
  );
  const [historySubtitles, setHistorySubtitles] = useState<SubtitleLine[]>([]);
  const [runtimeMode] = useState<'tauri' | 'web-audio'>(() =>
    isTauriRuntime() ? 'tauri' : 'web-audio',
  );
  const [diagnosticModeOpen, setDiagnosticModeOpen] = useState<boolean>(false);
  const [latestLatency, setLatestLatency] = useState<SttLatencySnapshot | null>(
    null,
  );
  const [abBenchmarks, setAbBenchmarks] = useState<{
    tiny: AbBenchmarkStats | null;
    base: AbBenchmarkStats | null;
  }>({ tiny: null, base: null });

  const elapsedTimerRef = useRef<number | null>(null);
  const lifecycleRef = useRef<SessionLifecycleState>(lifecycle);
  const pendingRestartAfterStopRef = useRef<boolean>(false);

  useEffect(() => {
    lifecycleRef.current = lifecycle;
  }, [lifecycle]);

  const clearTimers = useCallback(() => {
    if (elapsedTimerRef.current !== null) {
      window.clearInterval(elapsedTimerRef.current);
      elapsedTimerRef.current = null;
    }
  }, []);

  const resetAudioMeters = useCallback(() => {
    setMicLevel(0);
    setPeakLevel(0);
    setMicDb(-60);
    setIsClipping(false);
  }, []);

  const loadSttConfig = useCallback(async () => {
    try {
      const cfg = await sayraBridge.getSttConfig();
      setSttConfig(cfg);
    } catch {
      // ignore non-fatal config read error
    }
  }, []);

  const refreshMicrophones = useCallback(async () => {
    setIsRefreshingMics(true);
    try {
      const result = await sayraBridge.listMicrophones();
      setMicrophones(result.devices);
      setNeedsPermissionForLabels(result.needsPermissionForLabels);
      setErrorState((prev) =>
        prev?.code === 'NO_DEVICES' || prev?.code === 'UNSUPPORTED'
          ? null
          : prev,
      );

      setSelectedMicId((currentId) => {
        if (currentId && result.devices.some((m) => m.id === currentId)) {
          return currentId;
        }
        const defaultMic =
          result.devices.find((m) => m.isDefault) ?? result.devices[0];
        return defaultMic?.id ?? '';
      });
    } catch (err) {
      setMicrophones([]);
      setSelectedMicId('');
      setErrorState(err as AppErrorState);
    } finally {
      setIsRefreshingMics(false);
    }
  }, []);

  const requestMicPermission = useCallback(async () => {
    setIsRefreshingMics(true);
    setErrorState(null);
    try {
      const result = await sayraBridge.requestMicrophonePermission();
      setMicrophones(result.devices);
      setNeedsPermissionForLabels(result.needsPermissionForLabels);
      setSelectedMicId((currentId) => {
        if (currentId && result.devices.some((m) => m.id === currentId)) {
          return currentId;
        }
        const defaultMic =
          result.devices.find((m) => m.isDefault) ?? result.devices[0];
        return defaultMic?.id ?? '';
      });
    } catch (err) {
      setErrorState(err as AppErrorState);
    } finally {
      setIsRefreshingMics(false);
    }
  }, []);

  useEffect(() => {
    void refreshMicrophones();
    void loadSttConfig();

    if (
      !isTauriRuntime() &&
      typeof navigator !== 'undefined' &&
      navigator.mediaDevices &&
      typeof navigator.mediaDevices.addEventListener === 'function'
    ) {
      const handleDeviceChange = () => {
        if (lifecycleRef.current !== 'live') {
          void refreshMicrophones();
        }
      };
      navigator.mediaDevices.addEventListener(
        'devicechange',
        handleDeviceChange,
      );
      return () => {
        navigator.mediaDevices.removeEventListener(
          'devicechange',
          handleDeviceChange,
        );
      };
    }
    return undefined;
  }, [loadSttConfig, refreshMicrophones]);

  useEffect(() => {
    return () => {
      clearTimers();
      void sayraBridge.stopSession();
    };
  }, [clearTimers]);

  const selectedMic = useMemo(
    () =>
      microphones.find((mic) => mic.id === selectedMicId) ??
      microphones[0] ??
      null,
    [microphones, selectedMicId],
  );

  const selectedLanguageMeta = useMemo(
    () =>
      SUPPORTED_LANGUAGES.find((lang) => lang.code === selectedLanguage) ??
      SUPPORTED_LANGUAGES[0],
    [selectedLanguage],
  );

  const handleLanguageChange = useCallback(
    (code: LanguageOption['code']) => {
      setSelectedLanguage(code);
      if (lifecycleRef.current === 'live' && isTauriRuntime()) {
        void sayraBridge.setSessionLanguage(code);
      }
    },
    [],
  );

  const handleModelChange = useCallback(async (modelId: string) => {
    try {
      const updated = await sayraBridge.setSttModel(modelId);
      setSttConfig(updated);
      setErrorState((prev) =>
        prev?.code === 'MODEL_NOT_FOUND' ? null : prev,
      );
    } catch (err) {
      setErrorState(err as AppErrorState);
    }
  }, []);

  const handleAudioLevel = useCallback((payload: AudioLevelPayload) => {
    setMicLevel(payload.level);
    setPeakLevel(payload.peakLevel);
    setMicDb(payload.db);
    setIsClipping(payload.clipping);
  }, []);

  const handleRuntimeAudioError = useCallback(
    (err: AppErrorState) => {
      clearTimers();
      resetAudioMeters();
      setPartialSubtitle(null);
      setSttStatus('idle');
      setLifecycle('error');
      setErrorState(err);
      void sayraBridge.stopSession();
      void refreshMicrophones();
    },
    [clearTimers, refreshMicrophones, resetAudioMeters],
  );

  const handleSttStatus = useCallback((payload: SttStatusPayload) => {
    setSttStatus(payload.status);
    setSttDetail(payload.message);
    if (payload.device && payload.computeType) {
      setSttBackendLabel(
        `${payload.device.toUpperCase()} · ${payload.computeType}`,
      );
    }
  }, []);

  const handleSttTranscript = useCallback((payload: SttTranscriptPayload) => {
    const cleanText = reconcileTranscriptText(payload.text);
    if (!cleanText) return;

    const line: SubtitleLine = {
      id: payload.isFinal
        ? `final-${payload.segmentId}-${payload.timestampMs}`
        : `partial-${payload.segmentId}`,
      text: cleanText,
      isFinal: payload.isFinal,
      language: (payload.language as LanguageOption['code']) || 'id',
      timestampLabel: formatTimestamp(new Date(payload.timestampMs)),
    };

    if (payload.isFinal) {
      setPartialSubtitle(null);
      setHistorySubtitles((prev) => [line, ...prev].slice(0, 30));
    } else {
      setPartialSubtitle(line);
    }

    const metrics = payload.metrics;
    if (
      metrics &&
      typeof window !== 'undefined' &&
      typeof window.requestAnimationFrame === 'function'
    ) {
      window.requestAnimationFrame(() => {
        const uiPaintAtMs = Date.now();
        const uiUpdateMs = Math.max(0, uiPaintAtMs - metrics.workerEmitAtMs);
        const totalLatencyMs = metrics.workerTotalMs + uiUpdateMs;
        const kind = payload.isFinal ? 'final' : 'partial';

        console.info(
          `STT latency: ${totalLatencyMs} ms ` +
            `[${kind} · ${metrics.model} · cpu/int8 · lang=${payload.language}] ` +
            `(audio_capture_ms=${metrics.audioCaptureMs}, ` +
            `buffer_wait_ms=${metrics.bufferWaitMs}, ` +
            `partial_queue_wait_ms=${metrics.partialQueueWaitMs}, ` +
            `whisper_inference_ms=${metrics.whisperInferenceMs}, ` +
            `ui_update_ms=${uiUpdateMs}, ` +
            `total_latency_ms=${totalLatencyMs}, ` +
            `audio_dur_ms=${metrics.audioWindowMs}, ` +
            `rms=${metrics.rms}, peak=${metrics.peak}, ` +
            `segs=${metrics.segmentCount}, tokens=${metrics.tokenCount})`,
        );

        const snapshot: SttLatencySnapshot = {
          ...metrics,
          uiUpdateMs,
          totalLatencyMs,
          isFinal: payload.isFinal,
          language: payload.language,
          recordedAtLabel: formatTimestamp(new Date(uiPaintAtMs)),
        };
        setLatestLatency(snapshot);

        if (metrics.model === 'tiny' || metrics.model === 'base') {
          const mKey = metrics.model;
          setAbBenchmarks((prev) => {
            const existing = prev[mKey];
            const samples = (existing?.samples ?? 0) + 1;
            const prevTotalSum =
              (existing?.avgTotalMs ?? 0) * (existing?.samples ?? 0);
            const prevWhisperSum =
              (existing?.avgWhisperMs ?? 0) * (existing?.samples ?? 0);
            return {
              ...prev,
              [mKey]: {
                model: mKey,
                samples,
                lastTotalMs: totalLatencyMs,
                avgTotalMs: Math.round((prevTotalSum + totalLatencyMs) / samples),
                lastWhisperMs: metrics.whisperInferenceMs,
                avgWhisperMs: Math.round(
                  (prevWhisperSum + metrics.whisperInferenceMs) / samples,
                ),
                lastAudioDurationMs: metrics.audioWindowMs,
                lastText: cleanText,
              },
            };
          });
        }
      });
    }
  }, []);

  const handleSttError = useCallback(
    (err: AppErrorState) => {
      clearTimers();
      resetAudioMeters();
      setPartialSubtitle(null);
      setSttStatus('error');
      setSttDetail(err.title);
      setLifecycle('error');
      setErrorState(err);
      void sayraBridge.stopSession();
    },
    [clearTimers, resetAudioMeters],
  );

  const downloadMissingModel = useCallback(
    async (modelId?: string) => {
      const targetModel = modelId ?? sttConfig?.activeModel ?? 'base';
      setErrorState(null);
      setSttStatus('downloading_model');
      setSttDetail(`Mengunduh model Whisper ${targetModel}...`);
      setDownloadProgress({
        model: targetModel,
        percent: 0,
        message: `Menyiapkan unduhan model ${targetModel}...`,
      });

      try {
        await sayraBridge.downloadSttModel(targetModel, {
          onProgress: (prog) => {
            setDownloadProgress(prog);
            setSttDetail(prog.message);
          },
          onStatus: (st) => {
            setSttStatus(st.status);
            setSttDetail(st.message);
            if (st.status === 'ready') {
              setDownloadProgress(null);
              void loadSttConfig();
            }
          },
          onError: (err) => {
            setDownloadProgress(null);
            setSttStatus('error');
            setSttDetail(err.title);
            setErrorState(err);
          },
        });
      } catch (err) {
        setDownloadProgress(null);
        setSttStatus('error');
        setErrorState(err as AppErrorState);
      }
    },
    [loadSttConfig, sttConfig?.activeModel],
  );

  const startSession = useCallback(async () => {
    if (lifecycle !== 'ready' && lifecycle !== 'error') return;

    if (!selectedMicId && microphones.length === 0) {
      setErrorState({
        code: 'NO_DEVICES',
        title: 'Mikrofon belum tersedia',
        message:
          'Hubungkan perangkat mikrofon terlebih dahulu lalu klik Muat ulang.',
        recoverable: true,
      });
      setLifecycle('error');
      return;
    }

    setErrorState(null);
    setLifecycle('starting');
    setElapsedSeconds(0);
    setPartialSubtitle(null);
    resetAudioMeters();

    if (isTauriRuntime()) {
      setSttStatus('loading_model');
      setSttBackendLabel(null);
      setSttDetail(
        `Menyiapkan model lokal Whisper (${sttConfig?.activeModel ?? 'base'})...`,
      );
    }

    try {
      await sayraBridge.startSession(selectedMicId, selectedLanguage, {
        onLevel: handleAudioLevel,
        onAudioError: handleRuntimeAudioError,
        onSttStatus: handleSttStatus,
        onSttTranscript: handleSttTranscript,
        onSttError: handleSttError,
      });

      setLifecycle('live');
      clearTimers();
      elapsedTimerRef.current = window.setInterval(() => {
        setElapsedSeconds((prev) => prev + 1);
      }, 1000);

      if (!isTauriRuntime()) {
        void sayraBridge
          .listMicrophones()
          .then((res) => {
            setMicrophones(res.devices);
            setNeedsPermissionForLabels(res.needsPermissionForLabels);
          })
          .catch(() => undefined);
      }
    } catch (err) {
      clearTimers();
      resetAudioMeters();
      setSttStatus('error');
      setLifecycle('error');
      setErrorState(err as AppErrorState);
    }
  }, [
    clearTimers,
    handleAudioLevel,
    handleRuntimeAudioError,
    handleSttError,
    handleSttStatus,
    handleSttTranscript,
    lifecycle,
    microphones.length,
    resetAudioMeters,
    selectedLanguage,
    selectedMicId,
    sttConfig?.activeModel,
  ]);

  const stopSession = useCallback(async () => {
    if (lifecycle !== 'live' && lifecycle !== 'starting') return;
    setLifecycle('stopping');
    clearTimers();
    resetAudioMeters();
    setPartialSubtitle(null);

    try {
      await sayraBridge.stopSession();
    } finally {
      setSttStatus('idle');
      setSttBackendLabel(null);
      setSttDetail('Siap menggunakan faster-whisper lokal');
      setLifecycle('ready');
    }
  }, [clearTimers, lifecycle, resetAudioMeters]);

  const toggleSession = useCallback(() => {
    if (lifecycle === 'live') {
      void stopSession();
    } else if (lifecycle === 'ready' || lifecycle === 'error') {
      void startSession();
    }
  }, [lifecycle, startSession, stopSession]);

  const dismissError = useCallback(() => {
    setErrorState(null);
    if (lifecycle === 'error') {
      setLifecycle('ready');
      setSttStatus('idle');
    }
  }, [lifecycle]);

  const triggerSampleLine = useCallback(
    (customText?: string) => {
      const lang = selectedLanguage;
      const scripts = PREVIEW_SAMPLE_SENTENCES[lang];
      const text =
        customText && customText.trim().length > 0
          ? customText.trim()
          : scripts[Math.floor(Math.random() * scripts.length)];

      const line: SubtitleLine = {
        id: `preview-${Date.now()}`,
        text,
        isFinal: true,
        language: lang,
        timestampLabel: formatTimestamp(),
      };
      setPartialSubtitle(null);
      setHistorySubtitles((prev) => [line, ...prev].slice(0, 30));
    },
    [selectedLanguage],
  );

  const clearPreview = useCallback(() => {
    setPartialSubtitle(null);
    setHistorySubtitles([]);
  }, []);

  const subsystems: SubsystemStatusItem[] = useMemo(() => {
    const isStarting = lifecycle === 'starting';
    const isLive = lifecycle === 'live';
    const isStopping = lifecycle === 'stopping';
    const isMicError =
      errorState !== null &&
      [
        'NO_DEVICES',
        'PERMISSION_DENIED',
        'DEVICE_NOT_FOUND',
        'DEVICE_DISCONNECTED',
        'DEVICE_BUSY',
        'UNSUPPORTED',
        'CAPTURE_FAILED',
      ].includes(errorState.code);

    const isSttError =
      sttStatus === 'error' ||
      (errorState !== null && !isMicError);

    const micSummary = selectedMic
      ? `${selectedMic.name} (${selectedMic.channelInfo})`
      : 'Tidak ada mikrofon aktif';

    const isTauriEnv = runtimeMode === 'tauri';
    const sttHealth = isSttError
      ? 'error'
      : sttStatus === 'loading_model' || sttStatus === 'downloading_model'
        ? 'loading'
        : sttStatus === 'listening' || sttStatus === 'transcribing'
          ? 'active'
          : sttStatus === 'unavailable_in_browser'
            ? 'warning'
            : 'idle';

    const subtitleHealth =
      isLive && isTauriEnv && (sttStatus === 'listening' || sttStatus === 'transcribing')
        ? 'active'
        : isSttError
          ? 'error'
          : 'idle';

    return [
      {
        id: 'microphone',
        label: 'Status Microphone',
        stateLabel: isMicError
          ? 'Error'
          : isLive
            ? 'Mendengarkan'
            : isStarting
              ? 'Membuka Input...'
              : isStopping
                ? 'Menutup Input...'
                : selectedMic
                  ? 'Siap'
                  : 'Tidak Tersedia',
        detail: isMicError && errorState ? errorState.title : micSummary,
        health: isMicError
          ? 'error'
          : isLive
            ? 'active'
            : isStarting || isStopping
              ? 'loading'
              : selectedMic
                ? 'idle'
                : 'warning',
      },
      {
        id: 'stt',
        label: 'Status AI / STT',
        stateLabel: mapSttStateLabel(sttStatus, isTauriEnv),
        detail:
          isTauriEnv || sttStatus === 'unavailable_in_browser'
            ? sttBackendLabel && !sttDetail.includes(sttBackendLabel)
              ? `${sttDetail} (${sttBackendLabel})`
              : sttDetail
            : `Engine faster-whisper (Tauri Desktop) · Bahasa: ${selectedLanguageMeta.name}`,
        health: sttHealth,
      },
      {
        id: 'subtitle',
        label: 'Status Subtitle',
        stateLabel:
          isLive && isTauriEnv
            ? partialSubtitle
              ? 'Parsial Aktif'
              : 'Siap Tampil'
            : historySubtitles.length > 0
              ? 'Tampil'
              : 'Standby',
        detail:
          isLive && isTauriEnv
            ? `${historySubtitles.length} kalimat final · ${partialSubtitle ? 'sedang berbicara' : 'menunggu ucapan'}`
            : !isTauriEnv && isLive
              ? 'Audio browser aktif · STT lokal membutuhkan desktop Tauri'
              : 'Siap menampilkan transkrip lokal saat Start ditekan',
        health: subtitleHealth,
      },
    ];
  }, [
    errorState,
    historySubtitles.length,
    lifecycle,
    partialSubtitle,
    runtimeMode,
    selectedLanguageMeta.name,
    selectedMic,
    sttBackendLabel,
    sttDetail,
    sttStatus,
  ]);

  useEffect(() => {
    if (lifecycle === 'ready' && pendingRestartAfterStopRef.current) {
      pendingRestartAfterStopRef.current = false;
      void startSession();
    }
  }, [lifecycle, startSession]);

  const switchDiagnosticModel = useCallback(
    async (targetModel: 'tiny' | 'base') => {
      if (lifecycle === 'starting' || lifecycle === 'stopping') return;
      if (lifecycle === 'live') {
        await stopSession();
        await handleModelChange(targetModel);
        pendingRestartAfterStopRef.current = true;
      } else {
        await handleModelChange(targetModel);
      }
    },
    [handleModelChange, lifecycle, stopSession],
  );

  const clearAbBenchmarks = useCallback(() => {
    setAbBenchmarks({ tiny: null, base: null });
    setLatestLatency(null);
  }, []);

  return {
    microphones,
    isRefreshingMics,
    needsPermissionForLabels,
    selectedMicId,
    setSelectedMicId,
    selectedMic,
    refreshMicrophones,
    requestMicPermission,
    selectedLanguage,
    setSelectedLanguage: handleLanguageChange,
    selectedLanguageMeta,
    sttConfig,
    sttStatus,
    downloadProgress,
    onSelectModel: handleModelChange,
    downloadMissingModel,
    lifecycle,
    errorState,
    dismissError,
    micLevel,
    peakLevel,
    micDb,
    isClipping,
    elapsedSeconds,
    partialSubtitle,
    historySubtitles,
    latestFinalSubtitle: historySubtitles[0] ?? null,
    subsystems,
    runtimeMode,
    diagnosticModeOpen,
    setDiagnosticModeOpen,
    latestLatency,
    abBenchmarks,
    switchDiagnosticModel,
    clearAbBenchmarks,
    toggleSession,
    triggerSampleLine,
    clearPreview,
  };
}
