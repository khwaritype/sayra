import {
  AlertCircle,
  Captions,
  CheckCircle2,
  Cpu,
  Loader2,
  Mic,
  PauseCircle,
  Radio,
} from 'lucide-react';
import type { SubsystemHealth, SubsystemStatusItem } from '../types/sayra';

interface StatusPanelProps {
  subsystems: SubsystemStatusItem[];
  micLevel: number;
  peakLevel: number;
  micDb: number;
  isClipping: boolean;
  isLive: boolean;
  activeModelName: string;
}

function getHealthIcon(health: SubsystemHealth) {
  switch (health) {
    case 'active':
      return <Radio className="h-4 w-4 shrink-0 text-emerald-400" />;
    case 'loading':
      return <Loader2 className="h-4 w-4 shrink-0 animate-spin text-amber-400" />;
    case 'error':
      return <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />;
    case 'warning':
      return <AlertCircle className="h-4 w-4 shrink-0 text-amber-400" />;
    case 'idle':
    default:
      return <PauseCircle className="h-4 w-4 shrink-0 text-slate-500" />;
  }
}

function getHealthTextColor(health: SubsystemHealth): string {
  switch (health) {
    case 'active':
      return 'text-emerald-400';
    case 'loading':
      return 'text-amber-400';
    case 'error':
      return 'text-rose-400';
    case 'warning':
      return 'text-amber-400';
    case 'idle':
    default:
      return 'text-slate-300';
  }
}

function getSubsystemIcon(id: SubsystemStatusItem['id']) {
  switch (id) {
    case 'microphone':
      return <Mic className="h-4 w-4 shrink-0 text-slate-400" />;
    case 'stt':
      return <Cpu className="h-4 w-4 shrink-0 text-slate-400" />;
    case 'subtitle':
      return <Captions className="h-4 w-4 shrink-0 text-slate-400" />;
  }
}

export function StatusPanel({
  subsystems,
  micLevel,
  peakLevel,
  micDb,
  isClipping,
  isLive,
  activeModelName,
}: StatusPanelProps) {
  const meterBarColor = isClipping
    ? 'bg-rose-500'
    : micLevel > 78
      ? 'bg-amber-400'
      : 'bg-emerald-400';

  return (
    <section
      aria-label="Status Sistem"
      className="rounded-xl border border-slate-800/80 bg-[#121824] p-5"
    >
      <div className="flex items-center justify-between pb-4 border-b border-slate-800/70">
        <h2 className="font-display text-sm font-semibold text-slate-100">
          Status Pipeline
        </h2>
        <span className="flex items-center gap-1.5 text-xs text-slate-400">
          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
          <span>Lokal · {activeModelName}</span>
        </span>
      </div>

      <div className="divide-y divide-slate-800/60">
        {subsystems.map((item) => (
          <div key={item.id} className="py-3.5 first:pt-4 last:pb-0">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5 min-w-0">
                {getSubsystemIcon(item.id)}
                <span className="text-sm font-medium text-slate-200 truncate">
                  {item.label}
                </span>
              </div>

              <div
                className={`flex items-center gap-1.5 text-xs font-semibold whitespace-nowrap shrink-0 ${getHealthTextColor(item.health)}`}
              >
                {getHealthIcon(item.health)}
                <span>{item.stateLabel}</span>
              </div>
            </div>

            <p className="mt-1 pl-6 text-xs text-slate-400 truncate">
              {item.detail}
            </p>

            {item.id === 'microphone' && (
              <div className="mt-3 pl-6">
                <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5">
                  <span>Level Input Realtime</span>
                  <div className="flex items-center gap-2 font-mono-tabular">
                    {isLive && isClipping && (
                      <span className="text-rose-400 font-semibold">
                        CLIP
                      </span>
                    )}
                    <span className="text-slate-400">
                      {isLive ? `${micDb.toFixed(1)} dB` : '-60.0 dB'}
                    </span>
                    <span className="text-slate-600" aria-hidden="true">
                      ·
                    </span>
                    <span className="text-slate-200">
                      {isLive ? `${micLevel}%` : '0%'}
                    </span>
                  </div>
                </div>

                <div
                  role="meter"
                  aria-label="Level audio mikrofon"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={isLive ? micLevel : 0}
                  className="relative h-2.5 w-full overflow-hidden rounded-full bg-slate-800/90"
                >
                  <div
                    className={`h-full rounded-full transition-[width] duration-75 ${meterBarColor}`}
                    style={{ width: `${isLive ? micLevel : 0}%` }}
                  />
                  {isLive && peakLevel > 2 && (
                    <div
                      className="absolute top-0 bottom-0 w-0.5 bg-slate-200/80 transition-[left] duration-75"
                      style={{
                        left: `calc(${Math.min(peakLevel, 99)}% - 1px)`,
                      }}
                    />
                  )}
                </div>
              </div>
            )}
          </div>
        ))}
      </div>
    </section>
  );
}
