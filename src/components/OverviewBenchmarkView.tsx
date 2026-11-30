import { useMemo } from 'react';
import { ArrowRight, CheckCircle2, AlertTriangle, RotateCcw, Search } from 'lucide-react';
import {
  type BenchmarkRunResult,
  type CallBenchmarkRow,
  SCENARIO_LABELS,
  type ScenarioId,
} from '../lib/syntheticCalls';
import { type HysteresisConfig } from '../lib/voicePipeline';

interface OverviewBenchmarkViewProps {
  benchmark: BenchmarkRunResult;
  hysteresisConfig: HysteresisConfig;
  onConfigChange: (next: HysteresisConfig) => void;
  onResetConfig: () => void;
  scenarioFilter: ScenarioId | 'all';
  onScenarioFilterChange: (scenario: ScenarioId | 'all') => void;
  searchQuery: string;
  onSearchQueryChange: (query: string) => void;
  onInspectCall: (callId: string) => void;
}

const SCENARIO_ORDER: ScenarioId[] = [
  'tr_with_en_loanwords',
  'ar_with_en_tr_loanwords',
  'en_with_tr_ar_interjections',
  'genuine_bilingual_switch',
  'trilingual_escalation_en_tr_ar',
  'temporal_decay_and_noise_spikes',
];

export function OverviewBenchmarkView({
  benchmark,
  hysteresisConfig,
  onConfigChange,
  onResetConfig,
  scenarioFilter,
  onScenarioFilterChange,
  searchQuery,
  onSearchQueryChange,
  onInspectCall,
}: OverviewBenchmarkViewProps) {
  const { naive, hysteresis } = benchmark;

  const scenarioBreakdown = useMemo(() => {
    return SCENARIO_ORDER.map((id) => {
      const matching = benchmark.rows.filter((r) => r.call.scenario === id);
      const naiveFalse = matching.reduce((acc, r) => acc + r.naiveFalseSwitches, 0);
      const hystFalse = matching.reduce((acc, r) => acc + r.hysteresisFalseSwitches, 0);
      return {
        id,
        label: SCENARIO_LABELS[id],
        naiveFalse,
        hystFalse,
      };
    });
  }, [benchmark.rows]);

  const maxScenarioFlaps = Math.max(
    1,
    ...scenarioBreakdown.map((s) => Math.max(s.naiveFalse, s.hystFalse)),
  );

  const filteredRows = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return benchmark.rows.filter((row) => {
      if (scenarioFilter !== 'all' && row.call.scenario !== scenarioFilter) {
        return false;
      }
      if (!q) return true;
      if (row.call.callId.toLowerCase().includes(q)) return true;
      if (SCENARIO_LABELS[row.call.scenario].toLowerCase().includes(q)) return true;
      return row.call.turns.some((t) => t.transcript.toLowerCase().includes(q));
    });
  }, [benchmark.rows, scenarioFilter, searchQuery]);

  const swapTimeSavedMs = Math.max(
    0,
    naive.totalSwapOverheadMs - hysteresis.totalSwapOverheadMs,
  );

  const isDefaultConfig =
    hysteresisConfig.requiredConsecutiveTurns === 2 &&
    Math.abs(hysteresisConfig.confidenceThreshold - 0.78) < 0.001 &&
    Math.abs(hysteresisConfig.decayFactor - 0.5) < 0.001;

  return (
    <div className="space-y-6">
      {/* Live Hysteresis Tuning Strip */}
      <section
        aria-label="Hysteresis router parameters"
        className="bg-white border border-slate-200 rounded-lg p-5"
      >
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Active Hysteresis Policy Parameters
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Adjust confirmation turns and confidence threshold to recompute all 30 calls live.
            </p>
          </div>
          {!isDefaultConfig && (
            <button
              type="button"
              onClick={onResetConfig}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              Reset Defaults
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div>
            <div className="flex items-center justify-between text-xs mb-1.5">
              <label htmlFor="overview-turns-n" className="font-medium text-slate-700">
                Consecutive High-Confidence Turns (N)
              </label>
              <span className="font-mono tabular-nums font-semibold text-slate-900">
                {hysteresisConfig.requiredConsecutiveTurns}
              </span>
            </div>
            <input
              id="overview-turns-n"
              type="range"
              min={1}
              max={4}
              step={1}
              value={hysteresisConfig.requiredConsecutiveTurns}
              onChange={(e) =>
                onConfigChange({
                  ...hysteresisConfig,
                  requiredConsecutiveTurns: Number(e.target.value),
                })
              }
              className="w-full accent-blue-700 cursor-pointer"
            />
          </div>

          <div>
            <div className="flex items-center justify-between text-xs mb-1.5">
              <label htmlFor="overview-conf-thresh" className="font-medium text-slate-700">
                Confidence Threshold
              </label>
              <span className="font-mono tabular-nums font-semibold text-slate-900">
                {hysteresisConfig.confidenceThreshold.toFixed(2)}
              </span>
            </div>
            <input
              id="overview-conf-thresh"
              type="range"
              min={0.55}
              max={0.95}
              step={0.01}
              value={hysteresisConfig.confidenceThreshold}
              onChange={(e) =>
                onConfigChange({
                  ...hysteresisConfig,
                  confidenceThreshold: Number(e.target.value),
                })
              }
              className="w-full accent-blue-700 cursor-pointer"
            />
          </div>

          <div>
            <div className="flex items-center justify-between text-xs mb-1.5">
              <label htmlFor="overview-decay-factor" className="font-medium text-slate-700">
                Candidate Confidence Decay Factor
              </label>
              <span className="font-mono tabular-nums font-semibold text-slate-900">
                {hysteresisConfig.decayFactor.toFixed(2)}
              </span>
            </div>
            <input
              id="overview-decay-factor"
              type="range"
              min={0.2}
              max={0.85}
              step={0.05}
              value={hysteresisConfig.decayFactor}
              onChange={(e) =>
                onConfigChange({
                  ...hysteresisConfig,
                  decayFactor: Number(e.target.value),
                })
              }
              className="w-full accent-blue-700 cursor-pointer"
            />
          </div>
        </div>
      </section>

      {/* 4-Column KPI Strip */}
      <section
        aria-label="Key benchmark metrics"
        className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4"
      >
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">False-Switch Reduction</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {benchmark.falseSwitchReductionPct.toFixed(1)}%
          </p>
          <p className="mt-1.5 text-xs text-slate-500 font-mono tabular-nums">
            {hysteresis.falseSwitches} flaps vs {naive.falseSwitches} naive
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">True Switch Recall</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {hysteresis.trueSwitchRecallPct.toFixed(1)}%
          </p>
          <p className="mt-1.5 text-xs text-slate-500 font-mono tabular-nums">
            {hysteresis.trueSwitches} / {hysteresis.expectedSwitches} confirmed switches
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">Profile-Swap Time Saved</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {swapTimeSavedMs.toLocaleString()} ms
          </p>
          <p className="mt-1.5 text-xs text-slate-500 font-mono tabular-nums">
            -{benchmark.swapOverheadReductionPct.toFixed(1)}% STT/TTS swap overhead
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">Episodes Passing SLAs</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {benchmark.episodesPassed} / {benchmark.totalEpisodes}
          </p>
          <p className="mt-1.5 text-xs text-slate-500 font-mono tabular-nums">
            {benchmark.bargeInPassPct.toFixed(0)}% barge-in &lt;600 ms
          </p>
        </div>
      </section>

      {/* Comparative Matrix + False-Switch Chart */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <section className="xl:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Comparative LID Routing Metrics
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                30 customer-service transcripts · 250 caller turns across EN, TR, and AR
              </p>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                  <th className="py-2.5 px-5">Metric</th>
                  <th className="py-2.5 px-4 text-right">Naive Single-Turn</th>
                  <th className="py-2.5 px-4 text-right">Hysteresis Router</th>
                  <th className="py-2.5 px-5 text-right">Delta</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                <tr className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-5 font-medium text-slate-700">Total Switches</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                    {naive.totalSwitches}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                    {hysteresis.totalSwitches}
                  </td>
                  <td className="py-2.5 px-5 text-right font-mono tabular-nums text-slate-700">
                    {hysteresis.totalSwitches - naive.totalSwitches}
                  </td>
                </tr>
                <tr className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-5 font-medium text-slate-700">False Switches (Flaps)</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-red-700">
                    {naive.falseSwitches}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-emerald-700">
                    {hysteresis.falseSwitches}
                  </td>
                  <td className="py-2.5 px-5 text-right font-mono tabular-nums font-semibold text-emerald-700">
                    -{benchmark.falseSwitchReductionPct.toFixed(1)}%
                  </td>
                </tr>
                <tr className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-5 font-medium text-slate-700">False-Switch Rate</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                    {naive.falseSwitchRatePct.toFixed(2)}%
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                    {hysteresis.falseSwitchRatePct.toFixed(2)}%
                  </td>
                  <td className="py-2.5 px-5 text-right font-mono tabular-nums text-slate-700">
                    {(hysteresis.falseSwitchRatePct - naive.falseSwitchRatePct).toFixed(2)} pp
                  </td>
                </tr>
                <tr className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-5 font-medium text-slate-700">True Switch Recall</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                    {naive.trueSwitchRecallPct.toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                    {hysteresis.trueSwitchRecallPct.toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-5 text-right font-mono tabular-nums text-slate-700">
                    {(hysteresis.trueSwitchRecallPct - naive.trueSwitchRecallPct >= 0 ? '+' : '')}
                    {(hysteresis.trueSwitchRecallPct - naive.trueSwitchRecallPct).toFixed(1)} pp
                  </td>
                </tr>
                <tr className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-5 font-medium text-slate-700">Mean Confirm Lag</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                    {naive.meanConfirmLagTurns.toFixed(2)} turns
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900">
                    {hysteresis.meanConfirmLagTurns.toFixed(2)} turns
                  </td>
                  <td className="py-2.5 px-5 text-right font-mono tabular-nums text-slate-600">
                    +{(hysteresis.meanConfirmLagTurns - naive.meanConfirmLagTurns).toFixed(2)} turns
                  </td>
                </tr>
                <tr className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-5 font-medium text-slate-700">Compute Latency p50 / p95</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                    {naive.routerComputeP50Ms.toFixed(3)} / {naive.routerComputeP95Ms.toFixed(3)} ms
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900">
                    {hysteresis.routerComputeP50Ms.toFixed(3)} / {hysteresis.routerComputeP95Ms.toFixed(3)} ms
                  </td>
                  <td className="py-2.5 px-5 text-right font-mono tabular-nums text-slate-600">
                    &lt; 0.2 ms
                  </td>
                </tr>
                <tr className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-5 font-medium text-slate-700">Per-Turn Overhead p95</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                    {naive.perTurnOverheadP95Ms.toFixed(1)} ms
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                    {hysteresis.perTurnOverheadP95Ms.toFixed(1)} ms
                  </td>
                  <td className="py-2.5 px-5 text-right font-mono tabular-nums text-emerald-700">
                    {(hysteresis.perTurnOverheadP95Ms - naive.perTurnOverheadP95Ms).toFixed(1)} ms
                  </td>
                </tr>
                <tr className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-5 font-medium text-slate-700">Total Swap Overhead</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                    {naive.totalSwapOverheadMs.toLocaleString()} ms
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                    {hysteresis.totalSwapOverheadMs.toLocaleString()} ms
                  </td>
                  <td className="py-2.5 px-5 text-right font-mono tabular-nums font-semibold text-emerald-700">
                    -{benchmark.swapOverheadReductionPct.toFixed(1)}%
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-start justify-between gap-4 mb-4">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  False Switches by Call Scenario
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Naive flapping counts vs. hysteresis router per 5-call cohort
                </p>
              </div>
              <div className="flex items-center gap-3 text-xs text-slate-600 shrink-0">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-sm bg-slate-300" aria-hidden="true" />
                  Naive
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-sm bg-blue-700" aria-hidden="true" />
                  Hysteresis
                </span>
              </div>
            </div>

            <div className="space-y-3.5">
              {scenarioBreakdown.map((item) => {
                const naivePct = (item.naiveFalse / maxScenarioFlaps) * 100;
                const hystPct = (item.hystFalse / maxScenarioFlaps) * 100;
                return (
                  <div key={item.id}>
                    <div className="flex items-center justify-between text-xs mb-1">
                      <span className="font-medium text-slate-700">{item.label}</span>
                      <span className="font-mono tabular-nums text-slate-600">
                        {item.naiveFalse} → <strong className="text-slate-900">{item.hystFalse}</strong>
                      </span>
                    </div>
                    <div className="space-y-1">
                      <div className="h-2 w-full bg-slate-100 rounded-sm overflow-hidden">
                        <div
                          className="h-full bg-slate-400 rounded-sm transition-all duration-200"
                          style={{ width: `${naivePct}%` }}
                        />
                      </div>
                      <div className="h-2 w-full bg-slate-100 rounded-sm overflow-hidden">
                        <div
                          className="h-full bg-blue-700 rounded-sm transition-all duration-200"
                          style={{ width: `${hystPct}%` }}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mt-5 pt-4 border-t border-slate-100 grid grid-cols-3 gap-3 text-xs">
            <div>
              <p className="text-slate-500">Latency SLA</p>
              <p className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                {benchmark.meanLatencyCompliancePct.toFixed(1)}%
              </p>
            </div>
            <div>
              <p className="text-slate-500">Harmful Overlap</p>
              <p className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                {benchmark.meanHarmfulOverlapPct.toFixed(2)}%
              </p>
            </div>
            <div>
              <p className="text-slate-500">Barge-In p95</p>
              <p className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                {benchmark.bargeInYieldP95Ms.toFixed(0)} ms
              </p>
            </div>
          </div>
        </section>
      </div>

      {/* 30-Call Transcript Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="p-5 border-b border-slate-200 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Synthetic Call Transcripts ({filteredRows.length} of {benchmark.rows.length})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Select any call to inspect millisecond turn-taking, barge-in yield, and keyword coverage.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="relative">
              <label htmlFor="call-search" className="sr-only">
                Search calls or transcript text
              </label>
              <Search
                className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                aria-hidden="true"
              />
              <input
                id="call-search"
                type="search"
                value={searchQuery}
                onChange={(e) => onSearchQueryChange(e.target.value)}
                placeholder="Search call ID or text..."
                className="pl-8 pr-3 py-1.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600 w-56"
              />
            </div>
          </div>
        </div>

        {/* Scenario Filter Segmented Control */}
        <div className="px-5 py-3 bg-slate-50 border-b border-slate-200 flex items-center gap-1.5 overflow-x-auto">
          <button
            type="button"
            onClick={() => onScenarioFilterChange('all')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              scenarioFilter === 'all'
                ? 'bg-white text-slate-900 border border-slate-200 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            All Calls (30)
          </button>
          {SCENARIO_ORDER.map((scenarioId) => (
            <button
              key={scenarioId}
              type="button"
              onClick={() => onScenarioFilterChange(scenarioId)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                scenarioFilter === scenarioId
                  ? 'bg-white text-slate-900 border border-slate-200 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {SCENARIO_LABELS[scenarioId]}
            </button>
          ))}
        </div>

        {filteredRows.length === 0 ? (
          <div className="p-10 text-center">
            <p className="text-sm font-medium text-slate-900">
              No synthetic calls match your current filter.
            </p>
            <p className="text-xs text-slate-500 mt-1">
              Clear the search query or switch back to all scenarios to view all 30 calls.
            </p>
            <button
              type="button"
              onClick={() => {
                onScenarioFilterChange('all');
                onSearchQueryChange('');
              }}
              className="mt-4 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors whitespace-nowrap"
            >
              Clear Filters
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                  <th className="py-2.5 px-5">Call ID</th>
                  <th className="py-2.5 px-4">Scenario</th>
                  <th className="py-2.5 px-4">Initial</th>
                  <th className="py-2.5 px-4 text-right">Turns</th>
                  <th className="py-2.5 px-4 text-right">Naive Flaps</th>
                  <th className="py-2.5 px-4 text-right">Hyst Switches</th>
                  <th className="py-2.5 px-4 text-right">Loanwords Held</th>
                  <th className="py-2.5 px-4 text-right">Barge-In Yield</th>
                  <th className="py-2.5 px-4">SLA Verdict</th>
                  <th className="py-2.5 px-5 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {filteredRows.map((row: CallBenchmarkRow) => (
                  <tr
                    key={row.call.callId}
                    className="hover:bg-slate-50 transition-colors"
                  >
                    <td className="py-2.5 px-5 font-mono font-medium text-slate-900 whitespace-nowrap">
                      {row.call.callId}
                    </td>
                    <td className="py-2.5 px-4 text-slate-600 whitespace-nowrap">
                      {SCENARIO_LABELS[row.call.scenario]}
                    </td>
                    <td className="py-2.5 px-4 font-mono uppercase text-slate-700">
                      {row.call.initialLanguage}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                      {row.call.turns.length}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-red-700">
                      {row.naiveFalseSwitches}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900">
                      {row.hysteresisSwitches}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {row.hysteresisLoanwordSuppressions}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {row.episodeEval.maxBargeInYieldMs} ms
                    </td>
                    <td className="py-2.5 px-4 whitespace-nowrap">
                      {row.episodeEval.passed ? (
                        <span className="inline-flex items-center gap-1.5 font-medium text-emerald-700">
                          <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />
                          Passed
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 font-medium text-red-700">
                          <AlertTriangle className="w-3.5 h-3.5" aria-hidden="true" />
                          Failed
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-5 text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => onInspectCall(row.call.callId)}
                        aria-label={`Inspect ${row.call.callId}`}
                        className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 hover:text-blue-900 transition-colors whitespace-nowrap"
                      >
                        Inspect
                        <ArrowRight className="w-3 h-3" aria-hidden="true" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
