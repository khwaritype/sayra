import type {
  AppErrorState,
  AudioLevelPayload,
  MicrophoneDevice,
} from '../types/sayra';

export interface WebMicListResult {
  devices: MicrophoneDevice[];
  needsPermissionForLabels: boolean;
}

interface ActiveWebCapture {
  stream: MediaStream;
  audioContext: AudioContext;
  source: MediaStreamAudioSourceNode;
  analyser: AnalyserNode;
  rafId: number | null;
}

let activeCapture: ActiveWebCapture | null = null;

export function mapWebAudioError(err: unknown): AppErrorState {
  if (err && typeof err === 'object' && 'code' in err && 'title' in err) {
    return err as AppErrorState;
  }

  const domErr = err as { name?: string; message?: string };
  const name = domErr?.name ?? '';

  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return {
      code: 'PERMISSION_DENIED',
      title: 'Izin mikrofon ditolak',
      message:
        'Akses mikrofon tidak diizinkan. Buka pengaturan izin mikrofon di browser atau Windows Privacy Settings, lalu izinkan Sayra mengakses mikrofon.',
      recoverable: true,
    };
  }

  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return {
      code: 'NO_DEVICES',
      title: 'Mikrofon tidak ditemukan',
      message:
        'Tidak ada perangkat mikrofon yang terhubung atau siap digunakan. Periksa sambungan kabel/USB mikrofon lalu klik Muat ulang.',
      recoverable: true,
    };
  }

  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return {
      code: 'DEVICE_BUSY',
      title: 'Mikrofon sedang digunakan atau bermasalah',
      message:
        'Perangkat audio tidak dapat dibuka karena sedang dikunci secara eksklusif oleh aplikasi lain atau driver bermasalah.',
      recoverable: true,
    };
  }

  if (name === 'OverconstrainedError') {
    return {
      code: 'DEVICE_NOT_FOUND',
      title: 'Perangkat mikrofon tidak lagi tersedia',
      message:
        'Mikrofon yang dipilih sebelumnya sudah dilepas atau berubah. Klik Muat ulang untuk memilih mikrofon yang aktif.',
      recoverable: true,
    };
  }

  if (name === 'SecurityError') {
    return {
      code: 'UNSUPPORTED',
      title: 'Koneksi tidak aman untuk akses mikrofon',
      message:
        'Browser memblokir akses mikrofon karena halaman tidak berjalan di localhost atau HTTPS.',
      recoverable: false,
    };
  }

  return {
    code: 'CAPTURE_FAILED',
    title: 'Gagal membuka mikrofon',
    message:
      domErr?.message ||
      'Terjadi kendala saat memulai penangkapan audio mikrofon.',
    recoverable: true,
  };
}

function assertMediaDevicesSupport() {
  if (
    typeof navigator === 'undefined' ||
    !navigator.mediaDevices ||
    typeof navigator.mediaDevices.enumerateDevices !== 'function' ||
    typeof navigator.mediaDevices.getUserMedia !== 'function'
  ) {
    throw {
      code: 'UNSUPPORTED',
      title: 'Perangkat audio tidak dapat diakses',
      message:
        'Lingkungan browser ini tidak mendukung API mikrofon (MediaDevices). Jalankan Sayra melalui aplikasi desktop Tauri atau browser modern di localhost/HTTPS.',
      recoverable: false,
    } satisfies AppErrorState;
  }
}

export async function listWebMicrophones(): Promise<WebMicListResult> {
  assertMediaDevicesSupport();

  const allDevices = await navigator.mediaDevices.enumerateDevices();
  const audioInputs = allDevices.filter((d) => d.kind === 'audioinput');

  if (audioInputs.length === 0) {
    throw {
      code: 'NO_DEVICES',
      title: 'Tidak ada mikrofon terdeteksi',
      message:
        'Sistem tidak mendeteksi satu pun mikrofon. Hubungkan mikrofon ke komputer lalu klik Muat ulang.',
      recoverable: true,
    } satisfies AppErrorState;
  }

  const hasHiddenLabels = audioInputs.some((d) => !d.label.trim());

  const devices: MicrophoneDevice[] = audioInputs.map((dev, index) => {
    const id = dev.deviceId || (index === 0 ? 'default' : `audioinput-${index}`);
    const isDefault = dev.deviceId === 'default' || index === 0;
    const name = dev.label.trim()
      ? dev.label.trim()
      : isDefault
        ? 'Mikrofon Default Sistem (Izinkan akses untuk melihat nama)'
        : `Perangkat Input Audio #${index + 1}`;

    return {
      id,
      name,
      channelInfo: 'Input Audio Aktif',
      sampleRateHz: 48000,
      isDefault,
      isAvailable: true,
      source: 'web-media',
    };
  });

  return {
    devices,
    needsPermissionForLabels: hasHiddenLabels,
  };
}

export async function requestWebMicrophonePermission(): Promise<WebMicListResult> {
  assertMediaDevicesSupport();

  let tempStream: MediaStream | null = null;
  try {
    tempStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    throw mapWebAudioError(err);
  } finally {
    tempStream?.getTracks().forEach((track) => track.stop());
  }

  return listWebMicrophones();
}

export async function startWebAudioCapture(
  deviceId: string,
  onLevel: (payload: AudioLevelPayload) => void,
  onError: (err: AppErrorState) => void,
): Promise<{ deviceName: string; sampleRateHz: number; channelCount: number }> {
  assertMediaDevicesSupport();
  await stopWebAudioCapture();

  const audioConstraints: MediaTrackConstraints = {
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
  };

  if (deviceId && deviceId !== 'default') {
    audioConstraints.deviceId = { exact: deviceId };
  }

  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: audioConstraints,
    });
  } catch (err) {
    throw mapWebAudioError(err);
  }

  const track = stream.getAudioTracks()[0];
  if (!track) {
    stream.getTracks().forEach((t) => t.stop());
    throw {
      code: 'NO_DEVICES',
      title: 'Track audio tidak tersedia',
      message: 'Stream mikrofon terbuka tetapi tidak memiliki saluran audio.',
      recoverable: true,
    } satisfies AppErrorState;
  }

  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext })
      .webkitAudioContext;
  const audioContext = new AudioCtx();
  if (audioContext.state === 'suspended') {
    await audioContext.resume();
  }

  const source = audioContext.createMediaStreamSource(stream);
  const analyser = audioContext.createAnalyser();
  analyser.fftSize = 1024;
  analyser.smoothingTimeConstant = 0.2;
  source.connect(analyser);

  const buffer = new Float32Array(analyser.fftSize);
  let heldPeak = 0;
  let lastEmitAt = 0;

  const currentCapture: ActiveWebCapture = {
    stream,
    audioContext,
    source,
    analyser,
    rafId: null,
  };
  activeCapture = currentCapture;

  track.onended = () => {
    if (activeCapture !== currentCapture) return;
    void stopWebAudioCapture();
    onError({
      code: 'DEVICE_DISCONNECTED',
      title: 'Mikrofon terputus',
      message:
        'Koneksi ke mikrofon terputus atau dicabut saat sesi berlangsung. Periksa perangkat Anda lalu mulai ulang.',
      recoverable: true,
    });
  };

  const sampleLoop = (now: number) => {
    if (activeCapture !== currentCapture) return;

    analyser.getFloatTimeDomainData(buffer);
    let sumSq = 0;
    let peak = 0;
    for (let i = 0; i < buffer.length; i += 1) {
      const sample = buffer[i];
      const abs = Math.abs(sample);
      if (abs > peak) peak = abs;
      sumSq += sample * sample;
    }

    const rms = Math.sqrt(sumSq / buffer.length);
    heldPeak = Math.max(heldPeak * 0.88, peak);

    if (now - lastEmitAt >= 35) {
      lastEmitAt = now;
      const db = Math.max(-60, Math.min(0, 20 * Math.log10(Math.max(rms, 1e-6))));
      const level = Math.round(Math.max(0, Math.min(100, ((db + 60) / 60) * 100)));

      const peakDb = Math.max(
        -60,
        Math.min(0, 20 * Math.log10(Math.max(heldPeak, 1e-6))),
      );
      const peakLevel = Math.round(
        Math.max(0, Math.min(100, ((peakDb + 60) / 60) * 100)),
      );

      onLevel({
        level,
        peakLevel,
        db: Math.round(db * 10) / 10,
        clipping: peak >= 0.98,
      });
    }

    currentCapture.rafId = window.requestAnimationFrame(sampleLoop);
  };

  currentCapture.rafId = window.requestAnimationFrame(sampleLoop);

  const settings = track.getSettings();
  return {
    deviceName: track.label || 'Mikrofon Aktif',
    sampleRateHz: settings.sampleRate || audioContext.sampleRate,
    channelCount: settings.channelCount || 1,
  };
}

export async function stopWebAudioCapture(): Promise<void> {
  const capture = activeCapture;
  activeCapture = null;
  if (!capture) return;

  if (capture.rafId !== null) {
    window.cancelAnimationFrame(capture.rafId);
  }

  try {
    capture.source.disconnect();
  } catch {
    // ignore disconnect errors during teardown
  }

  capture.stream.getTracks().forEach((track) => {
    track.onended = null;
    track.stop();
  });

  if (capture.audioContext.state !== 'closed') {
    await capture.audioContext.close().catch(() => undefined);
  }
}
