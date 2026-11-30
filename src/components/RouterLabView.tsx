import { useMemo, useState, type FormEvent } from 'react';
import { Plus, RotateCcw } from 'lucide-react';
import {
  type LanguageCode,
  LanguageHysteresisRouter,
  NaiveSingleTurnRouter,
} from '../lib/voicePipeline';
import { type SyntheticCall, SCENARIO_LABELS } from '../lib/syntheticCalls';

interface SimulatedTurn {
  id: string;
  timestampMs: number;
  detectedLanguage: LanguageCode;
  confidence: number;
  transcript: string;
}

interface RouterLabViewProps {
  calls: SyntheticCall[];
}

export function RouterLabView({ calls }: RouterLabViewProps) {
  const [selectedPresetId, setSelectedPresetId] = useState<string>(calls[0]?.callId ?? 'call_01');
  const [initialLanguage, setInitialLanguage] = useState<LanguageCode>('tr');
  const [requiredTurns, setRequiredTurns] = useState<number>(2);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.78);
  const [decayFactor, setDecayFactor] = useState<number>(0.5);

  const [turns, setTurns] = useState<SimulatedTurn[]>(() => {
    const first = calls[0];
    if (!first) return [];
    return first.turns.map((t) => ({
      id: `${first.callId}_t${t.turnIndex}`,
      timestampMs: t.timestampMs,
      detectedLanguage: t.detectedLanguage,
      confidence: t.confidence,
      transcript: t.transcript,
    }));
  });

  // New turn form state
  const [newDetectedLang, setNewDetectedLang] = useState<LanguageCode>('en');
  const [newConfidence, setNewConfidence] = useState<number>(0.88);
  const [newTranscript, setNewTranscript] = useState<string>('');
  const [formError, setFormError] = useState<string | null>(null);

  const handleLoadPreset = (callId: string) => {
    setSelectedPresetId(callId);
    const found = calls.find((c) => c.callId === callId);
    if (!found) return;
    setInitialLanguage(found.initialLanguage);
    setTurns(
      found.turns.map((t) => ({
        id: `${found.callId}_t${t.turnIndex}`,
        timestampMs: t.timestampMs,
        detectedLanguage: t.detectedLanguage,
        confidence: t.confidence,
        transcript: t.transcript,
      })),
    );
    setFormError(null);
  };

  const handleAppendTurn = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = newTranscript.trim();
    if (!trimmed) {
      setFormError('Enter a caller utterance transcript before appending a turn.');
      return;
    }
    setFormError(null);
    const nextTs =
      turns.length > 0 ? turns[turns.length - 1].timestampMs + 4000 : 0;
    setTurns((prev) => [
      ...prev,
      {
        id: `custom_${Date.now()}_${prev.length + 1}`,
        timestampMs: nextTs,
        detectedLanguage: newDetectedLang,
        confidence: newConfidence,
        transcript: trimmed,
      },
    ]);
    setNewTranscript('');
  };

  const simulation = useMemo(() => {
    const naive = new NaiveSingleTurnRouter(initialLanguage, 0.55);
    const hyst = new LanguageHysteresisRouter({
      initialLanguage,
      requiredConsecutiveTurns: requiredTurns,
      confidenceThreshold,
      decayFactor,
    });

    const rows = turns.map((turn) => {
      const nd = naive.processTurn(
        turn.detectedLanguage,
        turn.confidence,
        turn.transcript,
        turn.timestampMs,
      );
      const hd = hyst.processTurn(
        turn.detectedLanguage,
        turn.confidence,
        turn.transcript,
        turn.timestampMs,
      );
      return { turn, naive: nd, hysteresis: hd };
    });

    return {
      rows,
      naiveSwitches: rows.filter((r) => r.naive.switched).length,
      hystSwitches: rows.filter((r) => r.hysteresis.switched).length,
      loanwordsHeld: rows.filter((r) => r.hysteresis.loanwordSuppressed).length,
      finalHystLang: hyst.activeLanguage,
      metrics: hyst.getMetrics(),
    };
  }, [turns, initialLanguage, requiredTurns, confidenceThreshold, decayFactor]);

  return (
    <div className="space-y-6">
      {/* Top Policy & Preset Controls */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <section className="xl:col-span-6 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Router Configuration</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Compare single-turn switching against stateful N-turn hysteresis turn by turn.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-12 gap-4">
            <div className="sm:col-span-7">
              <label htmlFor="lab-preset-select" className="block text-xs font-medium text-slate-700 mb-1">
                Load Call Preset
              </label>
              <select
                id="lab-preset-select"
                value={selectedPresetId}
                onChange={(e) => handleLoadPreset(e.target.value)}
                className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
              >
                {calls.map((c) => (
                  <option key={c.callId} value={c.callId}>
                    {c.callId} — {SCENARIO_LABELS[c.scenario]}
                  </option>
                ))}
              </select>
            </div>

            <div className="sm:col-span-5">
              <label htmlFor="lab-init-lang" className="block text-xs font-medium text-slate-700 mb-1">
                Initial Active Language
              </label>
              <select
                id="lab-init-lang"
                value={initialLanguage}
                onChange={(e) => setInitialLanguage(e.target.value as LanguageCode)}
                className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
              >
                <option value="en">English (en-US)</option>
                <option value="tr">Turkish (tr-TR)</option>
                <option value="ar">Arabic (ar-SA)</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-4 pt-1">
            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="lab-n" className="font-medium text-slate-700">Turns (N)</label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">{requiredTurns}</span>
              </div>
              <input
                id="lab-n"
                type="range"
                min={1}
                max={4}
                step={1}
                value={requiredTurns}
                onChange={(e) => setRequiredTurns(Number(e.target.value))}
                className="w-full accent-blue-700"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="lab-thresh" className="font-medium text-slate-700">Threshold</label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  {confidenceThreshold.toFixed(2)}
                </span>
              </div>
              <input
                id="lab-thresh"
                type="range"
                min={0.55}
                max={0.95}
                step={0.01}
                value={confidenceThreshold}
                onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                className="w-full accent-blue-700"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="lab-decay" className="font-medium text-slate-700">Decay</label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  {decayFactor.toFixed(2)}
                </span>
              </div>
              <input
                id="lab-decay"
                type="range"
                min={0.2}
                max={0.85}
                step={0.05}
                value={decayFactor}
                onChange={(e) => setDecayFactor(Number(e.target.value))}
                className="w-full accent-blue-700"
              />
            </div>
          </div>

          <div className="pt-3 border-t border-slate-100 grid grid-cols-4 gap-3 text-xs">
            <div>
              <p className="text-slate-500">Naive Switches</p>
              <p className="font-mono tabular-nums font-semibold text-red-700 mt-0.5">
                {simulation.naiveSwitches}
              </p>
            </div>
            <div>
              <p className="text-slate-500">Hyst Switches</p>
              <p className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                {simulation.hystSwitches}
              </p>
            </div>
            <div>
              <p className="text-slate-500">Loanwords Held</p>
              <p className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                {simulation.loanwordsHeld}
              </p>
            </div>
            <div>
              <p className="text-slate-500">Active Profile</p>
              <p className="font-mono font-semibold text-blue-700 uppercase mt-0.5">
                {simulation.finalHystLang}
              </p>
            </div>
          </div>
        </section>

        {/* Append Custom Caller Turn Form */}
        <section className="xl:col-span-6 bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-center justify-between gap-4 mb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Simulate Custom Caller Turn</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Test code-switched loanwords, low-confidence noise, or sustained language shifts.
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setTurns([]);
                setFormError(null);
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              Clear Turns
            </button>
          </div>

          <form onSubmit={handleAppendTurn} className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="new-detected-lang" className="block text-xs font-medium text-slate-700 mb-1">
                  Acoustic LID Prediction
                </label>
                <select
                  id="new-detected-lang"
                  value={newDetectedLang}
                  onChange={(e) => setNewDetectedLang(e.target.value as LanguageCode)}
                  className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
                >
                  <option value="en">English (en)</option>
                  <option value="tr">Turkish (tr)</option>
                  <option value="ar">Arabic (ar)</option>
                </select>
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="new-conf" className="font-medium text-slate-700">
                    LID Confidence
                  </label>
                  <span className="font-mono tabular-nums font-semibold text-slate-900">
                    {newConfidence.toFixed(2)}
                  </span>
                </div>
                <input
                  id="new-conf"
                  type="range"
                  min={0.3}
                  max={0.99}
                  step={0.01}
                  value={newConfidence}
                  onChange={(e) => setNewConfidence(Number(e.target.value))}
                  className="w-full accent-blue-700 mt-1.5"
                />
              </div>
            </div>

            <div>
              <label htmlFor="new-transcript" className="block text-xs font-medium text-slate-700 mb-1">
                Caller Utterance Transcript
              </label>
              <div className="flex flex-col sm:flex-row gap-2.5">
                <input
                  id="new-transcript"
                  type="text"
                  value={newTranscript}
                  onChange={(e) => {
                    setNewTranscript(e.target.value);
                    if (formError) setFormError(null);
                  }}
                  placeholder="e.g., Telefondan login yapamıyorum, password reset hata veriyor."
                  className="flex-1 px-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-600"
                />
                <button
                  type="submit"
                  className="inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors whitespace-nowrap shrink-0"
                >
                  <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                  Append Turn
                </button>
              </div>
              {formError && (
                <p role="alert" className="mt-1.5 text-xs font-medium text-red-700">
                  {formError}
                </p>
              )}
            </div>
          </form>
        </section>
      </div>

      {/* Turn-by-Turn Decision Trace Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Turn-by-Turn Decision Trace ({simulation.rows.length} turns)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              p50 compute {simulation.metrics.decisionLatencyP50Ms.toFixed(3)} ms · p95 compute{' '}
              {simulation.metrics.decisionLatencyP95Ms.toFixed(3)} ms
            </p>
          </div>
        </div>

        {simulation.rows.length === 0 ? (
          <div className="p-10 text-center">
            <p className="text-sm font-medium text-slate-900">No turns in simulation buffer.</p>
            <p className="text-xs text-slate-500 mt-1">
              Append a caller utterance above or load one of the 30 call presets.
            </p>
            <button
              type="button"
              onClick={() => handleLoadPreset(selectedPresetId)}
              className="mt-4 px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 rounded-md transition-colors whitespace-nowrap"
            >
              Reload Preset
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                  <th className="py-2.5 px-5">Turn</th>
                  <th className="py-2.5 px-4">Time (ms)</th>
                  <th className="py-2.5 px-4">Transcript</th>
                  <th className="py-2.5 px-4">LID Input</th>
                  <th className="py-2.5 px-4">Naive Decision</th>
                  <th className="py-2.5 px-4">Hysteresis Decision</th>
                  <th className="py-2.5 px-4 text-right">Streak</th>
                  <th className="py-2.5 px-5 text-right">Swap Overhead</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {simulation.rows.map(({ turn, naive, hysteresis }) => (
                  <tr key={turn.id} className="hover:bg-slate-50/80">
                    <td className="py-2.5 px-5 font-mono tabular-nums text-slate-700">
                      #{hysteresis.turnIndex}
                    </td>
                    <td className="py-2.5 px-4 font-mono tabular-nums text-slate-500 whitespace-nowrap">
                      {turn.timestampMs} ms
                    </td>
                    <td className="py-2.5 px-4 text-slate-800 max-w-md">{turn.transcript}</td>
                    <td className="py-2.5 px-4 font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {turn.detectedLanguage.toUpperCase()} ({turn.confidence.toFixed(2)})
                    </td>
                    <td className="py-2.5 px-4 whitespace-nowrap">
                      {naive.switched ? (
                        <span className="font-mono text-red-700 font-medium">
                          Switched → {naive.activeLanguage.toUpperCase()}
                        </span>
                      ) : (
                        <span className="font-mono text-slate-500">
                          Held {naive.activeLanguage.toUpperCase()}
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-4 whitespace-nowrap">
                      {hysteresis.switched ? (
                        <span className="font-mono font-semibold text-blue-700">
                          Switched → {hysteresis.activeLanguage.toUpperCase()}
                        </span>
                      ) : hysteresis.loanwordSuppressed ? (
                        <span className="font-mono font-medium text-emerald-700">
                          Held {hysteresis.activeLanguage.toUpperCase()} · Loanword Guard
                        </span>
                      ) : hysteresis.candidateLanguage ? (
                        <span className="font-mono text-amber-700">
                          Held {hysteresis.activeLanguage.toUpperCase()} · Pending{' '}
                          {hysteresis.candidateLanguage.toUpperCase()}
                        </span>
                      ) : (
                        <span className="font-mono text-slate-600">
                          Held {hysteresis.activeLanguage.toUpperCase()} · {hysteresis.reason}
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {hysteresis.consecutiveCount}/{requiredTurns}
                    </td>
                    <td className="py-2.5 px-5 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {hysteresis.switchOverheadMs > 0
                        ? `${hysteresis.switchOverheadMs.toFixed(0)} ms`
                        : '0 ms'}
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
