import { AlertCircle, CheckCircle2, Loader2, Radio } from 'lucide-react';
import type { NavigationTab, SessionLifecycleState } from '../types/sayra';

interface HeaderBarProps {
  activeTab: NavigationTab;
  lifecycle: SessionLifecycleState;
  elapsedSeconds: number;
  runtimeMode: 'tauri' | 'web-audio';
}

const TAB_LABELS: Record<NavigationTab, string> = {
  dashboard: 'Dashboard',
  captions: 'Captions',
  styles: 'Styles',
  audio: 'Audio',
  ai: 'AI',
  obs: 'OBS',
  tiktok: 'TikTok',
  settings: 'Settings',
};

function formatDuration(totalSeconds: number): string {
  const mins = Math.floor(totalSeconds / 60)
    .toString()
    .padStart(2, '0');
  const secs = (totalSeconds % 60).toString().padStart(2, '0');
  return `${mins}:${secs}`;
}

export function HeaderBar({
  activeTab,
  lifecycle,
  elapsedSeconds,
  runtimeMode,
}: HeaderBarProps) {
  const renderStatusIndicator = () => {
    switch (lifecycle) {
      case 'live':
        return (
          <div className="flex items-center gap-2 text-sm font-medium text-emerald-400">
            <Radio className="h-4 w-4 shrink-0" />
            <span className="whitespace-nowrap">Audio Aktif</span>
            <span className="text-slate-600" aria-hidden="true">
              ·
            </span>
            <span className="font-mono-tabular text-xs text-slate-300">
              {formatDuration(elapsedSeconds)}
            </span>
          </div>
        );
      case 'starting':
        return (
          <div className="flex items-center gap-2 text-sm font-medium text-amber-400">
            <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
            <span className="whitespace-nowrap">Membuka Mikrofon...</span>
          </div>
        );
      case 'stopping':
        return (
          <div className="flex items-center gap-2 text-sm font-medium text-amber-400">
            <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
            <span className="whitespace-nowrap">Menghentikan...</span>
          </div>
        );
      case 'error':
        return (
          <div className="flex items-center gap-2 text-sm font-medium text-rose-400">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span className="whitespace-nowrap">Kendala Audio</span>
          </div>
        );
      case 'ready':
      default:
        return (
          <div className="flex items-center gap-2 text-sm font-medium text-slate-300">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            <span className="whitespace-nowrap">Siap</span>
          </div>
        );
    }
  };

  return (
    <header className="flex h-16 shrink-0 items-center justify-between gap-8 border-b border-slate-800/80 bg-[#0B0F17] px-6">
      <div className="flex items-center gap-2 text-sm whitespace-nowrap">
        <span className="font-display font-semibold text-slate-100">
          {TAB_LABELS[activeTab]}
        </span>
        <span className="text-slate-600" aria-hidden="true">
          /
        </span>
        <span className="text-slate-400">Live Caption Studio</span>
      </div>

      <div className="flex items-center gap-5 shrink-0">
        <span className="hidden sm:inline text-xs text-slate-500 whitespace-nowrap">
          {runtimeMode === 'tauri'
            ? 'Tauri Native Audio (CPAL)'
            : 'Browser Web Audio'}
        </span>
        <span
          className="hidden sm:inline h-4 w-px bg-slate-800"
          aria-hidden="true"
        />
        {renderStatusIndicator()}
      </div>
    </header>
  );
}
