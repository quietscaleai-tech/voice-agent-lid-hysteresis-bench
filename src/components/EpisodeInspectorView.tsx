import { useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2 } from 'lucide-react';
import {
  buildTranscriptEventsForCall,
  SCENARIO_LABELS,
  type SyntheticCall,
} from '../lib/syntheticCalls';
import { scoreVoiceEpisode } from '../lib/voicePipeline';

interface EpisodeInspectorViewProps {
  calls: SyntheticCall[];
  selectedCallId: string;
  onSelectCallId: (callId: string) => void;
}

export function EpisodeInspectorView({
  calls,
  selectedCallId,
  onSelectCallId,
}: EpisodeInspectorViewProps) {
  const [injectYieldFailure, setInjectYieldFailure] = useState(false);

  const selectedCall = useMemo(
    () => calls.find((c) => c.callId === selectedCallId) ?? calls[0],
    [calls, selectedCallId],
  );

  const { events, evaluation, totalDurationMs } = useMemo(() => {
    const evs = buildTranscriptEventsForCall(
      selectedCall,
      injectYieldFailure ? 750 : null,
    );
    const evalRes = scoreVoiceEpisode(evs, selectedCall.requiredKeywords);
    const maxEnd = evs.length > 0 ? Math.max(...evs.map((e) => e.endMs)) : 1000;
    return { events: evs, evaluation: evalRes, totalDurationMs: Math.max(1000, maxEnd) };
  }, [selectedCall, injectYieldFailure]);

  const callerEvents = events.filter((e) => e.speaker === 'caller');
  const agentEvents = events.filter((e) => e.speaker === 'agent');

  return (
    <div className="space-y-6">
      {/* Episode Selection & Failure Injection Toolbar */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div className="flex flex-wrap items-center gap-4">
          <div>
            <label htmlFor="inspector-call-select" className="block text-xs font-medium text-slate-700 mb-1">
              Inspect Voice Episode
            </label>
            <select
              id="inspector-call-select"
              value={selectedCall.callId}
              onChange={(e) => onSelectCallId(e.target.value)}
              className="px-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            >
              {calls.map((c) => (
                <option key={c.callId} value={c.callId}>
                  {c.callId} — {SCENARIO_LABELS[c.scenario]} ({c.initialLanguage.toUpperCase()})
                </option>
              ))}
            </select>
          </div>

          <div className="pt-4 md:pt-5">
            <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={injectYieldFailure}
                onChange={(e) => setInjectYieldFailure(e.target.checked)}
                className="w-4 h-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
              />
              Inject Barge-In Yield Failure (750 ms)
            </label>
          </div>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          {evaluation.passed ? (
            <div className="inline-flex items-center gap-2 px-3 py-1.5 bg-emerald-50 border border-emerald-200 rounded-md text-xs font-semibold text-emerald-800 whitespace-nowrap">
              <CheckCircle2 className="w-4 h-4" aria-hidden="true" />
              All SLAs Passed · Score {(evaluation.compositeScore * 100).toFixed(1)}%
            </div>
          ) : (
            <div className="inline-flex items-center gap-2 px-3 py-1.5 bg-red-50 border border-red-200 rounded-md text-xs font-semibold text-red-800 whitespace-nowrap">
              <AlertTriangle className="w-4 h-4" aria-hidden="true" />
              SLA Violation Detected · Score {(evaluation.compositeScore * 100).toFixed(1)}%
            </div>
          )}
        </div>
      </section>

      {/* Four Deterministic Evaluation Metrics */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">Response Latency Compliance</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {(evaluation.responseLatencyComplianceRate * 100).toFixed(1)}%
          </p>
          <p className="mt-1.5 text-xs text-slate-500 font-mono tabular-nums">
            p50 {evaluation.p50ResponseLatencyMs} ms · p95 {evaluation.p95ResponseLatencyMs} ms (SLA &le;800 ms)
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">Harmful Overlap Rate</p>
          <p
            className={`mt-2 text-2xl font-semibold font-mono tabular-nums ${
              evaluation.harmfulOverlapRate > 0.05 ? 'text-red-700' : 'text-slate-900'
            }`}
          >
            {(evaluation.harmfulOverlapRate * 100).toFixed(2)}%
          </p>
          <p className="mt-1.5 text-xs text-slate-500 font-mono tabular-nums">
            {evaluation.harmfulOverlapMs} ms overlap / {evaluation.totalAgentSpeechMs} ms agent speech
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">Barge-In Yield Time (&lt;600 ms)</p>
          <p
            className={`mt-2 text-2xl font-semibold font-mono tabular-nums ${
              evaluation.bargeInCompliant ? 'text-emerald-700' : 'text-red-700'
            }`}
          >
            {evaluation.maxBargeInYieldMs} ms
          </p>
          <p className="mt-1.5 text-xs text-slate-500 font-mono tabular-nums">
            {evaluation.bargeInCompliant ? 'Compliant' : 'Failed SLA'} · {evaluation.bargeInCount} barge-in event(s)
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <p className="text-xs font-medium text-slate-500">Required Keyword Coverage</p>
          <p className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900">
            {(evaluation.keywordCoverageRate * 100).toFixed(0)}%
          </p>
          <p className="mt-1.5 text-xs text-slate-500 font-mono truncate" title={evaluation.matchedKeywords.join(', ')}>
            Matched: {evaluation.matchedKeywords.join(', ') || 'None'}
          </p>
        </div>
      </section>

      {/* Violations Alert Panel (when any SLA fails) */}
      {evaluation.violations.length > 0 && (
        <section
          role="alert"
          className="bg-red-50 border border-red-200 rounded-lg p-4 space-y-1.5"
        >
          <h3 className="text-xs font-semibold text-red-900">
            Deterministic Evaluator Violations ({evaluation.violations.length})
          </h3>
          <ul className="list-disc list-inside space-y-1 text-xs font-mono text-red-800">
            {evaluation.violations.map((v) => (
              <li key={v}>{v}</li>
            ))}
          </ul>
        </section>
      )}

      {/* Millisecond Dual-Track Turn-Taking Timeline */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Full-Duplex Speech Timeline (0 – {totalDurationMs.toLocaleString()} ms)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Visualizes caller speech, agent response windows, barge-in interruptions, and overlap spans.
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-2.5 rounded-xs bg-slate-700" aria-hidden="true" />
              Caller
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-2.5 rounded-xs bg-blue-700" aria-hidden="true" />
              Agent
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-2.5 rounded-xs bg-amber-600" aria-hidden="true" />
              Barge-In
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-2.5 rounded-xs bg-red-600" aria-hidden="true" />
              Harmful Overlap
            </span>
          </div>
        </div>

        <div className="space-y-3 rounded-md p-4 bg-slate-50">
          {/* Caller Track */}
          <div>
            <div className="flex items-center justify-between text-xs text-slate-600 mb-1">
              <span className="font-medium">Caller Audio Track</span>
              <span className="font-mono tabular-nums">{callerEvents.length} segments</span>
            </div>
            <div className="relative h-8 bg-white border border-slate-200 rounded-sm overflow-hidden">
              {callerEvents.map((ev) => {
                const leftPct = (ev.startMs / totalDurationMs) * 100;
                const widthPct = Math.max(0.6, ((ev.endMs - ev.startMs) / totalDurationMs) * 100);
                return (
                  <div
                    key={ev.turnId}
                    title={`${ev.turnId} (${ev.startMs}–${ev.endMs} ms): ${ev.text}`}
                    className={`absolute top-1 bottom-1 rounded-xs ${
                      ev.isBargeIn ? 'bg-amber-600' : 'bg-slate-700'
                    }`}
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  />
                );
              })}
            </div>
          </div>

          {/* Agent Track */}
          <div>
            <div className="flex items-center justify-between text-xs text-slate-600 mb-1">
              <span className="font-medium">Agent TTS Track</span>
              <span className="font-mono tabular-nums">{agentEvents.length} segments</span>
            </div>
            <div className="relative h-8 bg-white border border-slate-200 rounded-sm overflow-hidden">
              {agentEvents.map((ev) => {
                const leftPct = (ev.startMs / totalDurationMs) * 100;
                const widthPct = Math.max(0.6, ((ev.endMs - ev.startMs) / totalDurationMs) * 100);
                return (
                  <div
                    key={ev.turnId}
                    title={`${ev.turnId} (${ev.startMs}–${ev.endMs} ms): ${ev.text}`}
                    className="absolute top-1 bottom-1 bg-blue-700 rounded-xs"
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  />
                );
              })}
              {evaluation.harmfulIntervals.map(([start, end], idx) => {
                const leftPct = (start / totalDurationMs) * 100;
                const widthPct = Math.max(0.5, ((end - start) / totalDurationMs) * 100);
                return (
                  <div
                    key={`ov_${idx}`}
                    title={`Harmful overlap: ${start}–${end} ms (${end - start} ms)`}
                    className="absolute top-0 bottom-0 bg-red-600/80"
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  />
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Timestamped Event Log */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200">
          <h2 className="text-sm font-semibold text-slate-900">
            Timestamped Transcript Events ({events.length})
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                <th className="py-2.5 px-5">Turn ID</th>
                <th className="py-2.5 px-4">Speaker</th>
                <th className="py-2.5 px-4">Lang</th>
                <th className="py-2.5 px-4 text-right">Start (ms)</th>
                <th className="py-2.5 px-4 text-right">End (ms)</th>
                <th className="py-2.5 px-4 text-right">Duration</th>
                <th className="py-2.5 px-5">Transcript</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs">
              {events.map((ev) => (
                <tr key={ev.turnId} className="hover:bg-slate-50/70">
                  <td className="py-2.5 px-5 font-mono text-slate-900 whitespace-nowrap">
                    {ev.turnId}
                  </td>
                  <td className="py-2.5 px-4 whitespace-nowrap font-medium text-slate-700">
                    {ev.speaker === 'caller'
                      ? ev.isBargeIn
                        ? 'Caller (Barge-in)'
                        : 'Caller'
                      : 'Agent'}
                  </td>
                  <td className="py-2.5 px-4 font-mono uppercase text-slate-600">{ev.language}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                    {ev.startMs}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                    {ev.endMs}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                    {ev.endMs - ev.startMs} ms
                  </td>
                  <td className="py-2.5 px-5 text-slate-800">{ev.text}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
