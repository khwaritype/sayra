/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState } from 'react';
import { FuturePhaseView } from './components/FuturePhaseView';
import { HeaderBar } from './components/HeaderBar';
import { Sidebar } from './components/Sidebar';
import { FUTURE_PHASE_SPECS } from './data/mockData';
import { useSayraSession } from './hooks/useSayraSession';
import { DashboardPage } from './pages/DashboardPage';
import type { NavigationTab } from './types/sayra';

export default function App() {
  const [activeTab, setActiveTab] = useState<NavigationTab>('dashboard');
  const session = useSayraSession();

  return (
    <div className="flex h-screen w-full overflow-hidden bg-[#0B0F17] text-slate-100">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        isLive={session.lifecycle === 'live'}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <HeaderBar
          activeTab={activeTab}
          lifecycle={session.lifecycle}
          elapsedSeconds={session.elapsedSeconds}
          runtimeMode={session.runtimeMode}
        />

        <main className="flex-1 overflow-y-auto px-6 py-6">
          {activeTab === 'dashboard' ? (
            <DashboardPage
              microphones={session.microphones}
              isRefreshingMics={session.isRefreshingMics}
              needsPermissionForLabels={session.needsPermissionForLabels}
              selectedMicId={session.selectedMicId}
              onSelectMic={session.setSelectedMicId}
              onRefreshMics={() => void session.refreshMicrophones()}
              onRequestMicPermission={() =>
                void session.requestMicPermission()
              }
              selectedLanguage={session.selectedLanguage}
              onSelectLanguage={session.setSelectedLanguage}
              selectedLanguageMeta={session.selectedLanguageMeta}
              sttConfig={session.sttConfig}
              sttStatus={session.sttStatus}
              downloadProgress={session.downloadProgress}
              onSelectModel={(modelId) => void session.onSelectModel(modelId)}
              onDownloadModel={(modelId) =>
                void session.downloadMissingModel(modelId)
              }
              runtimeMode={session.runtimeMode}
              lifecycle={session.lifecycle}
              errorState={session.errorState}
              onDismissError={session.dismissError}
              micLevel={session.micLevel}
              peakLevel={session.peakLevel}
              micDb={session.micDb}
              isClipping={session.isClipping}
              subsystems={session.subsystems}
              partialSubtitle={session.partialSubtitle}
              latestFinalSubtitle={session.latestFinalSubtitle}
              historySubtitles={session.historySubtitles}
              onToggleSession={session.toggleSession}
              onTriggerSample={session.triggerSampleLine}
              onClearPreview={session.clearPreview}
              diagnosticModeOpen={session.diagnosticModeOpen}
              onToggleDiagnosticMode={() =>
                session.setDiagnosticModeOpen((prev) => !prev)
              }
              latestLatency={session.latestLatency}
              abBenchmarks={session.abBenchmarks}
              onSwitchDiagnosticModel={(modelId) =>
                void session.switchDiagnosticModel(modelId)
              }
              onClearAbBenchmarks={session.clearAbBenchmarks}
            />
          ) : (
            <FuturePhaseView
              spec={FUTURE_PHASE_SPECS[activeTab]}
              onBackToDashboard={() => setActiveTab('dashboard')}
            />
          )}
        </main>
      </div>
    </div>
  );
}
