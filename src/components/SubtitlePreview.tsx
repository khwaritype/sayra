import { Eraser, Maximize2, Minimize2, Play, Send } from 'lucide-react';
import { useState, type FormEvent } from 'react';
import type {
  LanguageOption,
  SttStatusCode,
  SubtitleLine,
} from '../types/sayra';

interface SubtitlePreviewProps {
  isLive: boolean;
  runtimeMode: 'tauri' | 'web-audio';
  sttStatus: SttStatusCode;
  language: LanguageOption;
  partialSubtitle: SubtitleLine | null;
  latestFinalSubtitle: SubtitleLine | null;
  historySubtitles: SubtitleLine[];
  onTriggerSample: (customText?: string) => void;
  onClearPreview: () => void;
}

export function SubtitlePreview({
  isLive,
  runtimeMode,
  sttStatus,
  language,
  partialSubtitle,
  latestFinalSubtitle,
  historySubtitles,
  onTriggerSample,
  onClearPreview,
}: SubtitlePreviewProps) {
  const [previewSize, setPreviewSize] = useState<'standard' | 'large'>(
    'standard',
  );
  const [customText, setCustomText] = useState('');

  const activeCaption = partialSubtitle ?? latestFinalSubtitle;
  const hasAnyHistory = historySubtitles.length > 0 || partialSubtitle !== null;

  const handleManualSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!customText.trim()) return;
    onTriggerSample(customText);
    setCustomText('');
  };

  return (
    <section
      aria-label="Preview Subtitle"
      className="flex flex-col rounded-xl border border-slate-800/80 bg-[#121824]"
    >
      {/* Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 px-5 py-4">
        <div>
          <h2 className="font-display text-base font-semibold text-slate-100">
            Preview Subtitle
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Area overlay 16:9 · Bahasa: {language.name}
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() =>
              setPreviewSize((prev) =>
                prev === 'standard' ? 'large' : 'standard',
              )
            }
            className="inline-flex min-h-[38px] items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-800/50 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:bg-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/70 whitespace-nowrap shrink-0"
          >
            {previewSize === 'standard' ? (
              <>
                <Maximize2 className="h-3.5 w-3.5 text-slate-400" />
                <span>Perbesar Teks</span>
              </>
            ) : (
              <>
                <Minimize2 className="h-3.5 w-3.5 text-slate-400" />
                <span>Ukuran Standar</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={() => onTriggerSample()}
            className="inline-flex min-h-[38px] items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-800/50 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:bg-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/70 whitespace-nowrap shrink-0"
          >
            <Play className="h-3.5 w-3.5 text-emerald-400" />
            <span>Uji Kalimat</span>
          </button>

          <button
            type="button"
            onClick={onClearPreview}
            disabled={!hasAnyHistory}
            className="inline-flex min-h-[38px] items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-800/50 px-3 py-1.5 text-xs font-medium text-slate-300 transition-colors hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/70 whitespace-nowrap shrink-0"
          >
            <Eraser className="h-3.5 w-3.5 text-slate-400" />
            <span>Bersihkan</span>
          </button>
        </div>
      </div>

      {/* 16:9 Broadcast Overlay Stage */}
      <div className="p-5">
        <div className="overlay-checkerboard relative flex aspect-video w-full flex-col justify-between overflow-hidden rounded-lg border border-slate-800 p-6">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Kanvas Overlay Transparan · 1920×1080</span>
            <span className="font-mono-tabular">
              {activeCaption
                ? activeCaption.isFinal
                  ? 'Final Transcript'
                  : 'Partial Transcript'
                : isLive
                  ? sttStatus === 'loading_model'
                    ? 'Memuat Model...'
                    : 'Mendengarkan'
                  : 'Siap'}
            </span>
          </div>

          <div className="my-auto flex flex-col items-center justify-end pt-10 pb-2 text-center">
            {activeCaption ? (
              <div className="max-w-2xl rounded-lg bg-black/75 px-5 py-3 shadow-lg backdrop-blur-xs">
                <p
                  className={`font-display font-semibold leading-snug tracking-wide transition-opacity duration-150 ${
                    previewSize === 'large'
                      ? 'text-xl sm:text-2xl'
                      : 'text-base sm:text-lg'
                  } ${
                    activeCaption.isFinal
                      ? 'text-white'
                      : 'text-emerald-200/95'
                  }`}
                >
                  {activeCaption.text}
                </p>
              </div>
            ) : isLive && runtimeMode === 'tauri' ? (
              <div className="max-w-md text-center">
                <p className="text-sm font-medium text-emerald-300">
                  {sttStatus === 'loading_model'
                    ? 'Memuat model Whisper lokal ke memori...'
                    : 'Mikrofon aktif · Silakan berbicara'}
                </p>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                  Suara Anda diproses secara lokal oleh faster-whisper tanpa
                  dikirim ke server eksternal.
                </p>
              </div>
            ) : isLive ? (
              <div className="max-w-md text-center">
                <p className="text-sm font-medium text-amber-300">
                  Audio mikrofon browser aktif (STT lokal butuh Tauri Desktop)
                </p>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                  faster-whisper berjalan di komputer lokal melalui aplikasi
                  desktop Tauri agar audio tidak dikirim ke cloud. Gunakan Uji
                  Kalimat untuk tes tampilan overlay.
                </p>
              </div>
            ) : (
              <div className="max-w-md text-center">
                <p className="text-sm font-medium text-slate-300">
                  Belum ada subtitle yang ditampilkan
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  Klik Start untuk memulai audio &amp; transkripsi lokal, atau
                  klik Uji Kalimat untuk pratinjau tampilan overlay.
                </p>
              </div>
            )}
          </div>

          <div className="flex items-center justify-between text-[11px] text-slate-600">
            <span>Posisi: Bawah Tengah</span>
            <span>
              {runtimeMode === 'tauri'
                ? 'Phase 3 · faster-whisper Lokal'
                : 'Mode Web Preview'}
            </span>
          </div>
        </div>

        {/* Manual Test Input */}
        <form
          onSubmit={handleManualSubmit}
          className="mt-4 flex items-center gap-2.5"
        >
          <input
            type="text"
            value={customText}
            onChange={(e) => setCustomText(e.target.value)}
            placeholder="Ketik kalimat uji coba untuk melihat tampilan subtitle..."
            aria-label="Kalimat uji coba subtitle"
            className="h-10 flex-1 rounded-lg border border-slate-800 bg-[#0B0F17] px-3.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-emerald-500/60 focus:outline-none focus:ring-2 focus:ring-emerald-500/20"
          />
          <button
            type="submit"
            disabled={!customText.trim()}
            className="inline-flex h-10 items-center gap-2 rounded-lg bg-slate-800 px-4 text-xs font-semibold text-slate-100 transition-colors hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/70 whitespace-nowrap shrink-0"
          >
            <Send className="h-3.5 w-3.5" />
            <span>Tampilkan</span>
          </button>
        </form>
      </div>

      {/* Transcript History Feed */}
      <div className="border-t border-slate-800/80 px-5 py-4">
        <div className="flex items-center justify-between mb-3">
          <h3 className="font-display text-xs font-semibold text-slate-300">
            Riwayat Transkrip
          </h3>
          <span className="font-mono-tabular text-xs text-slate-500">
            {historySubtitles.length} baris
          </span>
        </div>

        {historySubtitles.length === 0 ? (
          <p className="py-4 text-center text-xs text-slate-500">
            Hasil transkrip final akan muncul di sini secara berurutan.
          </p>
        ) : (
          <ul className="max-h-44 space-y-2 overflow-y-auto pr-1">
            {historySubtitles.map((line) => (
              <li
                key={line.id}
                className="flex items-baseline justify-between gap-4 border-b border-slate-800/50 pb-2 text-sm last:border-b-0 last:pb-0"
              >
                <span className="text-slate-200 leading-relaxed">
                  {line.text}
                </span>
                <span className="font-mono-tabular shrink-0 text-[11px] text-slate-500">
                  {line.timestampLabel}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
