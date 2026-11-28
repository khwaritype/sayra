import {
  AudioLines,
  Captions,
  Cpu,
  LayoutDashboard,
  MonitorPlay,
  Palette,
  Radio,
  Settings,
} from 'lucide-react';
import type { ComponentType } from 'react';
import { SIDEBAR_NAV_ITEMS } from '../data/mockData';
import type { NavigationTab } from '../types/sayra';

interface SidebarProps {
  activeTab: NavigationTab;
  onSelectTab: (tab: NavigationTab) => void;
  isLive: boolean;
}

const TAB_ICONS: Record<NavigationTab, ComponentType<{ className?: string }>> = {
  dashboard: LayoutDashboard,
  captions: Captions,
  styles: Palette,
  audio: AudioLines,
  ai: Cpu,
  obs: MonitorPlay,
  tiktok: Radio,
  settings: Settings,
};

export function Sidebar({ activeTab, onSelectTab, isLive }: SidebarProps) {
  return (
    <aside className="flex w-60 shrink-0 flex-col border-r border-slate-800/80 bg-[#0E131D]">
      <div className="flex h-16 items-center justify-between border-b border-slate-800/80 px-5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-400 ring-1 ring-emerald-500/30">
            <Captions className="h-4 w-4" />
          </div>
          <span className="font-display text-lg font-bold tracking-tight text-slate-50 whitespace-nowrap">
            SAYRA
          </span>
        </div>
      </div>

      <nav aria-label="Navigasi Utama" className="flex-1 space-y-1 px-3 py-4">
        {SIDEBAR_NAV_ITEMS.map((item) => {
          const Icon = TAB_ICONS[item.id];
          const isActive = activeTab === item.id;
          const isPhase1 = item.id === 'dashboard';

          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`group flex w-full items-center justify-between rounded-lg px-3 py-2.5 text-sm font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/70 ${
                isActive
                  ? 'bg-slate-800/80 text-slate-50'
                  : 'text-slate-400 hover:bg-slate-800/40 hover:text-slate-200'
              }`}
            >
              <span className="flex items-center gap-3 whitespace-nowrap">
                <Icon
                  className={`h-4 w-4 shrink-0 ${
                    isActive
                      ? 'text-emerald-400'
                      : 'text-slate-500 group-hover:text-slate-300'
                  }`}
                />
                <span>{item.label}</span>
              </span>

              {!isPhase1 && (
                <span className="text-[11px] font-normal text-slate-600 group-hover:text-slate-500 whitespace-nowrap">
                  Tahap lanjut
                </span>
              )}
            </button>
          );
        })}
      </nav>

      <div className="border-t border-slate-800/80 px-5 py-4 text-xs text-slate-400">
        <p className="font-medium text-slate-300">Your voice. Your words.</p>
        <p className="mt-1 text-slate-500">
          {isLive
            ? 'Audio & STT lokal aktif'
            : 'Phase 3 · Local faster-whisper'}
        </p>
      </div>
    </aside>
  );
}
