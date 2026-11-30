/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useMemo, useState } from 'react';
import {
  Activity,
  BarChart3,
  Download,
  Menu,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import { EpisodeInspectorView } from './components/EpisodeInspectorView';
import { OverviewBenchmarkView } from './components/OverviewBenchmarkView';
import { RouterLabView } from './components/RouterLabView';
import { runBenchmarkSuite, type ScenarioId } from './lib/syntheticCalls';
import { DEFAULT_HYSTERESIS_CONFIG, type HysteresisConfig } from './lib/voicePipeline';

type ActiveTab = 'overview' | 'lab' | 'inspector';

const NAV_ITEMS: Array<{ id: ActiveTab; label: string; icon: typeof BarChart3 }> = [
  { id: 'overview', label: 'Benchmark Overview', icon: BarChart3 },
  { id: 'lab', label: 'Router Lab', icon: SlidersHorizontal },
  { id: 'inspector', label: 'Episode Inspector', icon: Activity },
];

const BREADCRUMB_MAP: Record<ActiveTab, string> = {
  overview: 'Benchmarks / 30-Call Overview',
  lab: 'Benchmarks / Interactive Router Lab',
  inspector: 'Benchmarks / Turn-Taking & Barge-In Inspector',
};

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('overview');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [hysteresisConfig, setHysteresisConfig] = useState<HysteresisConfig>(
    DEFAULT_HYSTERESIS_CONFIG,
  );
  const [scenarioFilter, setScenarioFilter] = useState<ScenarioId | 'all'>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedCallId, setSelectedCallId] = useState('call_01');

  const benchmark = useMemo(
    () => runBenchmarkSuite(hysteresisConfig),
    [hysteresisConfig],
  );

  const calls = useMemo(
    () => benchmark.rows.map((r) => r.call),
    [benchmark.rows],
  );

  const handleInspectCall = (callId: string) => {
    setSelectedCallId(callId);
    setActiveTab('inspector');
  };

  const handleExportJson = () => {
    const payload = {
      generatedAt: new Date().toISOString(),
      hysteresisConfig,
      naive: benchmark.naive,
      hysteresis: benchmark.hysteresis,
      falseSwitchReductionPct: benchmark.falseSwitchReductionPct,
      swapOverheadReductionPct: benchmark.swapOverheadReductionPct,
      episodeSummary: {
        episodesPassed: benchmark.episodesPassed,
        totalEpisodes: benchmark.totalEpisodes,
        meanLatencyCompliancePct: benchmark.meanLatencyCompliancePct,
        meanHarmfulOverlapPct: benchmark.meanHarmfulOverlapPct,
        bargeInPassPct: benchmark.bargeInPassPct,
        bargeInYieldP50Ms: benchmark.bargeInYieldP50Ms,
        bargeInYieldP95Ms: benchmark.bargeInYieldP95Ms,
        meanKeywordCoveragePct: benchmark.meanKeywordCoveragePct,
      },
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'voice-lid-hysteresis-benchmark.json';
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-64 lg:shrink-0 bg-white border-r border-slate-200">
        <div className="h-16 px-6 flex items-center border-b border-slate-200">
          <span className="font-display text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0">
            VoiceLID Bench
          </span>
        </div>

        <nav aria-label="Primary navigation" className="flex-1 p-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  isActive
                    ? 'bg-blue-50 text-blue-700'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-5 border-t border-slate-200 text-xs text-slate-500 space-y-1.5">
          <p className="font-medium text-slate-700">Supported Profiles</p>
          <p className="font-mono">en-US · tr-TR · ar-SA</p>
          <p>Deterministic SLA Verification</p>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileNavOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-50 w-64 max-w-[80vw] bg-white border-r border-slate-200 flex flex-col">
            <div className="h-14 px-4 flex items-center justify-between border-b border-slate-200">
              <span className="font-display text-base font-bold tracking-tight text-slate-900 whitespace-nowrap">
                VoiceLID Bench
              </span>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileNavOpen(false)}
                className="p-2 text-slate-500 hover:text-slate-900 rounded-md"
              >
                <X className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>
            <nav aria-label="Mobile navigation" className="p-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const isActive = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileNavOpen(false);
                    }}
                    className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-md transition-colors whitespace-nowrap ${
                      isActive
                        ? 'bg-blue-50 text-blue-700'
                        : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="h-14 lg:h-16 bg-white border-b border-slate-200 px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileNavOpen(true)}
              className="lg:hidden p-2 -ml-2 text-slate-600 hover:text-slate-900 rounded-md"
            >
              <Menu className="w-5 h-5" aria-hidden="true" />
            </button>
            <h1 className="text-sm font-medium text-slate-700 truncate">
              <span className="hidden sm:inline text-slate-500">Benchmarks / </span>
              {BREADCRUMB_MAP[activeTab].replace('Benchmarks / ', '')}
            </h1>
          </div>

          <button
            type="button"
            onClick={handleExportJson}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            Export JSON Report
          </button>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1400px] w-full mx-auto">
          {activeTab === 'overview' && (
            <OverviewBenchmarkView
              benchmark={benchmark}
              hysteresisConfig={hysteresisConfig}
              onConfigChange={setHysteresisConfig}
              onResetConfig={() => setHysteresisConfig(DEFAULT_HYSTERESIS_CONFIG)}
              scenarioFilter={scenarioFilter}
              onScenarioFilterChange={setScenarioFilter}
              searchQuery={searchQuery}
              onSearchQueryChange={setSearchQuery}
              onInspectCall={handleInspectCall}
            />
          )}

          {activeTab === 'lab' && <RouterLabView calls={calls} />}

          {activeTab === 'inspector' && (
            <EpisodeInspectorView
              calls={calls}
              selectedCallId={selectedCallId}
              onSelectCallId={setSelectedCallId}
            />
          )}
        </main>
      </div>
    </div>
  );
}
