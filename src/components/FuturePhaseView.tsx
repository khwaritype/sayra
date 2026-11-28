import { ArrowLeft, CheckCircle2, Layers } from 'lucide-react';
import type { FuturePhaseSpec } from '../types/sayra';

interface FuturePhaseViewProps {
  spec: FuturePhaseSpec;
  onBackToDashboard: () => void;
}

export function FuturePhaseView({
  spec,
  onBackToDashboard,
}: FuturePhaseViewProps) {
  return (
    <div className="mx-auto max-w-3xl py-6">
      <div className="rounded-xl border border-slate-800/80 bg-[#121824] p-7">
        <div className="flex items-center gap-2 text-xs font-medium text-emerald-400">
          <Layers className="h-4 w-4 shrink-0" />
          <span>Dijadwalkan pada Phase {spec.phaseNumber}</span>
        </div>

        <h1 className="mt-3 font-display text-2xl font-bold text-slate-50">
          {spec.title}
        </h1>
        <p className="mt-2 text-sm leading-relaxed text-slate-400">
          {spec.summary}
        </p>

        <div className="mt-6 border-t border-slate-800/80 pt-5">
          <h2 className="font-display text-xs font-semibold text-slate-300">
            Cakupan Implementasi Mendatang
          </h2>
          <ul className="mt-3 space-y-2.5">
            {spec.plannedItems.map((item) => (
              <li
                key={item}
                className="flex items-start gap-2.5 text-sm text-slate-300"
              >
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="mt-7 flex items-center justify-between border-t border-slate-800/80 pt-5">
          <span className="text-xs text-slate-500">
            Fokus Phase 1 saat ini adalah fondasi desktop app dan Dashboard utama.
          </span>
          <button
            type="button"
            onClick={onBackToDashboard}
            className="inline-flex min-h-[40px] items-center gap-2 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-emerald-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400 whitespace-nowrap shrink-0"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Kembali ke Dashboard</span>
          </button>
        </div>
      </div>
    </div>
  );
}
