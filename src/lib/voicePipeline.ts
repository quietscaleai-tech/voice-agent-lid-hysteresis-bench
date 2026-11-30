export type LanguageCode = 'en' | 'tr' | 'ar';

export interface LanguageProfile {
  language: LanguageCode;
  sttLocale: string;
  sttModel: string;
  ttsVoiceId: string;
  ttsSampleRateHz: number;
  profileSwapOverheadMs: number;
}

export const LANGUAGE_PROFILES: Record<LanguageCode, LanguageProfile> = {
  en: {
    language: 'en',
    sttLocale: 'en-US',
    sttModel: 'streaming-conformer-en-v2',
    ttsVoiceId: 'neural-en-us-aria',
    ttsSampleRateHz: 24000,
    profileSwapOverheadMs: 180,
  },
  tr: {
    language: 'tr',
    sttLocale: 'tr-TR',
    sttModel: 'streaming-conformer-tr-v2',
    ttsVoiceId: 'neural-tr-tr-defne',
    ttsSampleRateHz: 24000,
    profileSwapOverheadMs: 195,
  },
  ar: {
    language: 'ar',
    sttLocale: 'ar-SA',
    sttModel: 'streaming-conformer-ar-v2',
    ttsVoiceId: 'neural-ar-sa-layla',
    ttsSampleRateHz: 24000,
    profileSwapOverheadMs: 210,
  },
};

const DEFAULT_LOANWORDS: Record<LanguageCode, Set<string>> = {
  en: new Set([
    'account', 'app', 'billing', 'bye', 'cancel', 'card', 'chat', 'check',
    'code', 'confirm', 'cvv', 'download', 'email', 'error', 'help', 'hello',
    'hi', 'iban', 'id', 'install', 'internet', 'invoice', 'limit', 'link',
    'login', 'mail', 'mobile', 'modem', 'network', 'number', 'offline', 'ok',
    'okay', 'online', 'order', 'otp', 'package', 'password', 'payment', 'pin',
    'plan', 'port', 'problem', 'profile', 'refund', 'reset', 'restart',
    'roaming', 'router', 'server', 'service', 'sim', 'sms', 'sorry', 'status',
    'support', 'system', 'thank', 'thanks', 'ticket', 'token', 'update',
    'upgrade', 'user', 'username', 'verify', 'wifi',
  ]),
  tr: new Set([
    'alo', 'bey', 'efendim', 'evet', 'hanim', 'hanım', 'hayir', 'hayır',
    'lutfen', 'lütfen', 'merhaba', 'pardon', 'sagol', 'sağol', 'selam',
    'sey', 'şey', 'tamam', 'tesekkurler', 'teşekkürler', 'yani', 'yok',
  ]),
  ar: new Set([
    'ahlan', 'aywa', 'habibi', 'inshallah', 'khalas', 'la', 'marhaba',
    'mashallah', 'mumtaz', 'naam', 'shukran', 'tayyib', 'wallah', 'yalla',
    'أهلا', 'أهلاً', 'إن', 'الله', 'ايوه', 'تمام', 'خلاص', 'شاء', 'شكرا',
    'شكراً', 'طيب', 'مرحبا', 'ممتاز', 'نعم', 'والله', 'يلا',
  ]),
};

const ALL_LOANWORDS = new Set<string>([
  ...DEFAULT_LOANWORDS.en,
  ...DEFAULT_LOANWORDS.tr,
  ...DEFAULT_LOANWORDS.ar,
]);

const ACTIVE_FRAME_MARKERS: Record<LanguageCode, Set<string>> = {
  tr: new Set([
    'ama', 'ben', 'benim', 'bir', 'bu', 'değil', 'degil', 'fatura', 'faturam',
    'giriş', 'giris', 'hesabım', 'hesabim', 'için', 'icin', 'ile', 'istiyorum',
    'lütfen', 'mi', 'mı', 'nasıl', 'nasil', 'şifre', 'sifre', 'şifremi',
    'sifremi', 'var', 've', 'yapamıyorum', 'yapamiyorum', 'yardım', 'yardim',
  ]),
  en: new Set([
    'about', 'account', 'can', 'could', 'for', 'have', 'help', 'need',
    'please', 'the', 'this', 'want', 'with', 'would', 'you', 'your',
  ]),
  ar: new Set([
    'أريد', 'اريد', 'الحساب', 'الرقم', 'السلام', 'المرور', 'المساعدة',
    'أنا', 'انا', 'عندي', 'في', 'كيف', 'لا', 'لو', 'ممكن', 'من', 'هذا',
    'هل', 'سمحت', 'فضلك',
  ]),
};

const TURKISH_DIACRITICS = /[çğıİöşüÇĞÖŞÜ]/;
const ARABIC_CHAR_RE = /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]/;
const ARABIC_DIACRITICS_RE = /[\u064B-\u065F\u0670\u06D6-\u06ED]/g;
const TOKEN_RE = /[\p{L}\p{N}]+/gu;

export function normalizeText(text: string): string {
  if (!text) return '';
  return text
    .replace(/İ/g, 'i')
    .replace(/I/g, 'i')
    .normalize('NFKC')
    .replace(ARABIC_DIACRITICS_RE, '')
    .toLowerCase();
}

function tokenize(text: string): string[] {
  const norm = normalizeText(text);
  return norm.match(TOKEN_RE) ?? [];
}

export function percentile(values: number[], pct: number): number {
  if (values.length === 0) return 0;
  const ordered = [...values].sort((a, b) => a - b);
  if (ordered.length === 1) return ordered[0];
  const rank = (pct / 100) * (ordered.length - 1);
  const low = Math.floor(rank);
  const high = Math.ceil(rank);
  if (low === high) return ordered[low];
  const weight = rank - low;
  return ordered[low] * (1 - weight) + ordered[high] * weight;
}

export interface HysteresisConfig {
  initialLanguage: LanguageCode;
  requiredConsecutiveTurns: number;
  confidenceThreshold: number;
  decayFactor: number;
  decayHalfLifeMs: number;
  loanwordRatioThreshold: number;
}

export const DEFAULT_HYSTERESIS_CONFIG: HysteresisConfig = {
  initialLanguage: 'en',
  requiredConsecutiveTurns: 2,
  confidenceThreshold: 0.78,
  decayFactor: 0.5,
  decayHalfLifeMs: 15000,
  loanwordRatioThreshold: 0.45,
};

export interface RoutingDecision {
  turnIndex: number;
  timestampMs: number | null;
  detectedLanguage: LanguageCode;
  confidence: number;
  activeLanguage: LanguageCode;
  previousLanguage: LanguageCode;
  switched: boolean;
  reason: string;
  candidateLanguage: LanguageCode | null;
  consecutiveCount: number;
  decayedConfidence: number;
  loanwordSuppressed: boolean;
  lowConfidenceDecayed: boolean;
  decisionLatencyMs: number;
  switchOverheadMs: number;
  activeProfile: LanguageProfile;
}

export class LanguageHysteresisRouter {
  private readonly cfg: HysteresisConfig;
  private activeLanguageState: LanguageCode;
  private candidateLanguageState: LanguageCode | null = null;
  private consecutiveCountState = 0;
  private decayedConfidenceState = 0;
  private lastTurnTimestampMs: number | null = null;
  private historyList: RoutingDecision[] = [];
  private loanwordSuppressions = 0;
  private lowConfidenceSuppressions = 0;

  constructor(config: Partial<HysteresisConfig> = {}) {
    this.cfg = { ...DEFAULT_HYSTERESIS_CONFIG, ...config };
    this.activeLanguageState = this.cfg.initialLanguage;
  }

  get activeLanguage(): LanguageCode {
    return this.activeLanguageState;
  }

  get history(): RoutingDecision[] {
    return [...this.historyList];
  }

  isCodeSwitchedLoanword(transcript: string, detectedLanguage: LanguageCode): boolean {
    if (detectedLanguage === this.activeLanguageState) return false;
    const tokens = tokenize(transcript);
    if (tokens.length === 0) return false;

    const candidateLoanwords = DEFAULT_LOANWORDS[detectedLanguage];
    const activeLoanwords = DEFAULT_LOANWORDS[this.activeLanguageState];
    const activeMarkers = ACTIVE_FRAME_MARKERS[this.activeLanguageState];
    const candidateMarkers = ACTIVE_FRAME_MARKERS[detectedLanguage];

    if (tokens.length === 1 && ALL_LOANWORDS.has(tokens[0])) {
      return true;
    }

    const hasTurkishDiacritics = TURKISH_DIACRITICS.test(transcript);
    const hasArabicScript = ARABIC_CHAR_RE.test(transcript);
    const activeFrameHits = tokens.filter((t) => activeMarkers.has(t)).length;
    const candidateFrameHits = tokens.filter((t) => candidateMarkers.has(t)).length;
    const candidateLoanwordHits = tokens.filter((t) => candidateLoanwords.has(t)).length;
    const sharedLoanwordHits = tokens.filter((t) => activeLoanwords.has(t)).length;

    const activeScriptConfirmed =
      (this.activeLanguageState === 'tr' && hasTurkishDiacritics) ||
      (this.activeLanguageState === 'ar' && hasArabicScript);

    if ((activeScriptConfirmed || activeFrameHits > 0) && candidateLoanwordHits >= 1) {
      if (candidateFrameHits <= candidateLoanwordHits) {
        return true;
      }
    }

    const loanwordRatio = (candidateLoanwordHits + sharedLoanwordHits) / tokens.length;
    if (loanwordRatio >= this.cfg.loanwordRatioThreshold && candidateFrameHits === 0) {
      return true;
    }

    if (tokens.length <= 3 && tokens.every((t) => ALL_LOANWORDS.has(t))) {
      return true;
    }

    return false;
  }

  private applyTemporalDecay(timestampMs: number | null): boolean {
    if (timestampMs === null) return false;
    let decayed = false;
    if (this.lastTurnTimestampMs !== null && timestampMs > this.lastTurnTimestampMs) {
      const elapsedMs = timestampMs - this.lastTurnTimestampMs;
      if (this.candidateLanguageState !== null && elapsedMs > 0) {
        const factor = Math.pow(0.5, elapsedMs / this.cfg.decayHalfLifeMs);
        this.decayedConfidenceState *= factor;
        if (factor < 0.85) {
          decayed = true;
        }
        if (this.decayedConfidenceState < this.cfg.confidenceThreshold * this.cfg.decayFactor) {
          this.candidateLanguageState = null;
          this.consecutiveCountState = 0;
          this.decayedConfidenceState = 0;
        }
      }
    }
    this.lastTurnTimestampMs = timestampMs;
    return decayed;
  }

  private decayCandidateStreak(): void {
    if (this.candidateLanguageState === null) return;
    this.decayedConfidenceState *= this.cfg.decayFactor;
    this.consecutiveCountState = Math.max(0, this.consecutiveCountState - 1);
    if (
      this.consecutiveCountState === 0 ||
      this.decayedConfidenceState < this.cfg.confidenceThreshold * this.cfg.decayFactor
    ) {
      this.candidateLanguageState = null;
      this.consecutiveCountState = 0;
      this.decayedConfidenceState = 0;
    }
  }

  processTurn(
    detectedLanguage: LanguageCode,
    confidence: number,
    transcript = '',
    timestampMs: number | null = null,
  ): RoutingDecision {
    const t0 = performance.now();
    const previousLanguage = this.activeLanguageState;
    const turnIndex = this.historyList.length + 1;
    const conf = Math.max(0, Math.min(1, confidence));
    const temporalDecayed = this.applyTemporalDecay(timestampMs);

    let switched = false;
    let loanwordSuppressed = false;
    let lowConfidenceDecayed = temporalDecayed;
    let switchOverheadMs = 0;
    let reason = 'active_confirmed';

    const tokens = tokenize(transcript);
    const isEmptyUtterance = transcript !== '' && tokens.length === 0;

    if (isEmptyUtterance) {
      this.decayCandidateStreak();
      lowConfidenceDecayed = true;
      this.lowConfidenceSuppressions += 1;
      reason = 'empty_transcript_decay';
    } else if (detectedLanguage === this.activeLanguageState) {
      if (conf >= this.cfg.confidenceThreshold) {
        this.candidateLanguageState = null;
        this.consecutiveCountState = 0;
        this.decayedConfidenceState = 0;
        reason = 'active_confirmed';
      } else {
        this.decayCandidateStreak();
        lowConfidenceDecayed = true;
        reason = 'active_low_confidence';
      }
    } else if (this.isCodeSwitchedLoanword(transcript, detectedLanguage)) {
      loanwordSuppressed = true;
      this.loanwordSuppressions += 1;
      this.decayCandidateStreak();
      reason = 'loanword_suppressed';
    } else if (conf < this.cfg.confidenceThreshold) {
      this.lowConfidenceSuppressions += 1;
      this.decayCandidateStreak();
      lowConfidenceDecayed = true;
      reason = 'low_confidence_decay';
    } else {
      if (this.candidateLanguageState === detectedLanguage) {
        this.consecutiveCountState += 1;
        this.decayedConfidenceState = Math.max(
          conf,
          0.5 * this.decayedConfidenceState + 0.5 * conf,
        );
      } else {
        this.candidateLanguageState = detectedLanguage;
        this.consecutiveCountState = 1;
        this.decayedConfidenceState = conf;
      }

      if (this.consecutiveCountState >= this.cfg.requiredConsecutiveTurns) {
        this.activeLanguageState = detectedLanguage;
        this.candidateLanguageState = null;
        this.consecutiveCountState = 0;
        this.decayedConfidenceState = 0;
        switched = true;
        switchOverheadMs = LANGUAGE_PROFILES[detectedLanguage].profileSwapOverheadMs;
        reason = 'hysteresis_switch_confirmed';
      } else {
        reason = `candidate_pending_${this.consecutiveCountState}_of_${this.cfg.requiredConsecutiveTurns}`;
      }
    }

    const decisionLatencyMs = Math.max(0.001, performance.now() - t0);
    const decision: RoutingDecision = {
      turnIndex,
      timestampMs,
      detectedLanguage,
      confidence: conf,
      activeLanguage: this.activeLanguageState,
      previousLanguage,
      switched,
      reason,
      candidateLanguage: this.candidateLanguageState,
      consecutiveCount: this.consecutiveCountState,
      decayedConfidence: Number(this.decayedConfidenceState.toFixed(4)),
      loanwordSuppressed,
      lowConfidenceDecayed,
      decisionLatencyMs,
      switchOverheadMs,
      activeProfile: LANGUAGE_PROFILES[this.activeLanguageState],
    };
    this.historyList.push(decision);
    return decision;
  }

  getMetrics() {
    const latencies = this.historyList.map((d) => d.decisionLatencyMs);
    return {
      totalTurns: this.historyList.length,
      totalSwitches: this.historyList.filter((d) => d.switched).length,
      loanwordSuppressions: this.loanwordSuppressions,
      lowConfidenceSuppressions: this.lowConfidenceSuppressions,
      decisionLatencyP50Ms: percentile(latencies, 50),
      decisionLatencyP95Ms: percentile(latencies, 95),
      totalSwitchOverheadMs: this.historyList.reduce((acc, d) => acc + d.switchOverheadMs, 0),
    };
  }
}

export class NaiveSingleTurnRouter {
  private activeLanguageState: LanguageCode;
  private readonly minConfidence: number;
  private historyList: RoutingDecision[] = [];

  constructor(initialLanguage: LanguageCode = 'en', minConfidence = 0.55) {
    this.activeLanguageState = initialLanguage;
    this.minConfidence = minConfidence;
  }

  processTurn(
    detectedLanguage: LanguageCode,
    confidence: number,
    _transcript = '',
    timestampMs: number | null = null,
  ): RoutingDecision {
    const t0 = performance.now();
    const previousLanguage = this.activeLanguageState;
    const turnIndex = this.historyList.length + 1;
    const conf = Math.max(0, Math.min(1, confidence));

    let switched = false;
    let switchOverheadMs = 0;
    let reason = 'active_confirmed';

    if (detectedLanguage !== this.activeLanguageState && conf >= this.minConfidence) {
      this.activeLanguageState = detectedLanguage;
      switched = true;
      switchOverheadMs = LANGUAGE_PROFILES[detectedLanguage].profileSwapOverheadMs;
      reason = 'naive_immediate_switch';
    } else if (detectedLanguage !== this.activeLanguageState) {
      reason = 'below_min_confidence';
    }

    const decisionLatencyMs = Math.max(0.001, performance.now() - t0);
    const decision: RoutingDecision = {
      turnIndex,
      timestampMs,
      detectedLanguage,
      confidence: conf,
      activeLanguage: this.activeLanguageState,
      previousLanguage,
      switched,
      reason,
      candidateLanguage: null,
      consecutiveCount: 0,
      decayedConfidence: 0,
      loanwordSuppressed: false,
      lowConfidenceDecayed: false,
      decisionLatencyMs,
      switchOverheadMs,
      activeProfile: LANGUAGE_PROFILES[this.activeLanguageState],
    };
    this.historyList.push(decision);
    return decision;
  }
}

export interface TranscriptEvent {
  turnId: string;
  speaker: 'caller' | 'agent';
  startMs: number;
  endMs: number;
  text: string;
  language: LanguageCode;
  isBargeIn?: boolean;
  isBackchannel?: boolean;
}

export interface EvalConfig {
  responseLatencyBudgetMs: number;
  bargeInYieldBudgetMs: number;
  harmfulOverlapGraceMs: number;
  backchannelMaxMs: number;
  maxHarmfulOverlapRate: number;
  minResponseLatencyComplianceRate: number;
  minKeywordCoverageRate: number;
}

export const DEFAULT_EVAL_CONFIG: EvalConfig = {
  responseLatencyBudgetMs: 800,
  bargeInYieldBudgetMs: 600,
  harmfulOverlapGraceMs: 200,
  backchannelMaxMs: 350,
  maxHarmfulOverlapRate: 0.05,
  minResponseLatencyComplianceRate: 0.9,
  minKeywordCoverageRate: 1.0,
};

export interface ResponseLatencyDetail {
  callerTurnId: string;
  agentTurnId: string;
  callerEndMs: number;
  agentStartMs: number;
  latencyMs: number;
  withinBudget: boolean;
}

export interface BargeInEventResult {
  callerTurnId: string;
  agentTurnId: string;
  bargeInStartMs: number;
  agentStopMs: number;
  yieldTimeMs: number;
  passed: boolean;
}

export interface EpisodeEvaluation {
  responseLatenciesMs: number[];
  responseDetails: ResponseLatencyDetail[];
  responseLatencyComplianceRate: number;
  p50ResponseLatencyMs: number;
  p95ResponseLatencyMs: number;
  maxResponseLatencyMs: number;
  totalAgentSpeechMs: number;
  harmfulOverlapMs: number;
  harmfulOverlapRate: number;
  harmfulOverlapEvents: number;
  harmfulIntervals: Array<[number, number]>;
  bargeInEvents: BargeInEventResult[];
  bargeInCount: number;
  bargeInYieldPassRate: number;
  maxBargeInYieldMs: number;
  meanBargeInYieldMs: number;
  bargeInCompliant: boolean;
  requiredKeywords: string[];
  matchedKeywords: string[];
  missingKeywords: string[];
  keywordCoverageRate: number;
  compositeScore: number;
  passed: boolean;
  violations: string[];
}

function mergeIntervals(intervals: Array<[number, number]>): Array<[number, number]> {
  if (intervals.length === 0) return [];
  const ordered = [...intervals].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const merged: Array<[number, number]> = [[ordered[0][0], ordered[0][1]]];
  for (let i = 1; i < ordered.length; i += 1) {
    const [start, end] = ordered[i];
    const last = merged[merged.length - 1];
    if (start <= last[1]) {
      last[1] = Math.max(last[1], end);
    } else {
      merged.push([start, end]);
    }
  }
  return merged;
}

function normalizeForKeywords(text: string): string {
  return normalizeText(text)
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function scoreVoiceEpisode(
  events: TranscriptEvent[],
  requiredKeywords: string[] = [],
  config: Partial<EvalConfig> = {},
): EpisodeEvaluation {
  const cfg: EvalConfig = { ...DEFAULT_EVAL_CONFIG, ...config };
  const reqKeywords = requiredKeywords.map((k) => k.trim()).filter(Boolean);

  const ordered = [...events].sort((a, b) => a.startMs - b.startMs || a.endMs - b.endMs);
  const callerEvents = ordered.filter((e) => e.speaker === 'caller');
  const agentEvents = ordered.filter((e) => e.speaker === 'agent');
  const violations: string[] = [];

  // 1. Response Latency Budget Compliance
  const responseDetails: ResponseLatencyDetail[] = [];
  for (let i = 0; i < ordered.length; i += 1) {
    const ev = ordered[i];
    if (ev.speaker !== 'agent' || ev.isBackchannel) continue;
    let promptingCaller: TranscriptEvent | null = null;
    for (let j = i - 1; j >= 0; j -= 1) {
      const prev = ordered[j];
      if (prev.speaker === 'agent' && !prev.isBackchannel) break;
      if (prev.speaker === 'caller' && !prev.isBackchannel) {
        promptingCaller = prev;
        break;
      }
    }
    if (promptingCaller) {
      const latencyMs = Math.max(0, ev.startMs - promptingCaller.endMs);
      const withinBudget = latencyMs <= cfg.responseLatencyBudgetMs;
      responseDetails.push({
        callerTurnId: promptingCaller.turnId,
        agentTurnId: ev.turnId,
        callerEndMs: promptingCaller.endMs,
        agentStartMs: ev.startMs,
        latencyMs,
        withinBudget,
      });
      if (!withinBudget) {
        violations.push(
          `Response latency exceeded on ${promptingCaller.turnId}->${ev.turnId}: ${latencyMs}ms > ${cfg.responseLatencyBudgetMs}ms`,
        );
      }
    }
  }

  const responseLatenciesMs = responseDetails.map((d) => d.latencyMs);
  const responseLatencyComplianceRate =
    responseDetails.length > 0
      ? responseDetails.filter((d) => d.withinBudget).length / responseDetails.length
      : 1;
  const p50ResponseLatencyMs = percentile(responseLatenciesMs, 50);
  const p95ResponseLatencyMs = percentile(responseLatenciesMs, 95);
  const maxResponseLatencyMs =
    responseLatenciesMs.length > 0 ? Math.max(...responseLatenciesMs) : 0;

  if (responseLatencyComplianceRate < cfg.minResponseLatencyComplianceRate) {
    violations.push(
      `Response latency compliance ${(responseLatencyComplianceRate * 100).toFixed(1)}% < ${(cfg.minResponseLatencyComplianceRate * 100).toFixed(1)}%`,
    );
  }

  // 2. Harmful Overlap Rate & 3. Barge-In Yield Time (<600ms)
  const bargeInEvents: BargeInEventResult[] = [];
  const rawHarmfulIntervals: Array<[number, number]> = [];
  let harmfulOverlapEvents = 0;

  for (const a of agentEvents) {
    for (const c of callerEvents) {
      const overlapStart = Math.max(a.startMs, c.startMs);
      const overlapEnd = Math.min(a.endMs, c.endMs);
      if (overlapEnd <= overlapStart) continue;
      const overlapMs = overlapEnd - overlapStart;

      if (a.isBackchannel && overlapMs <= cfg.backchannelMaxMs) continue;

      const callerBargedIn =
        (a.startMs < c.startMs && c.startMs < a.endMs) ||
        (Boolean(c.isBargeIn) && a.startMs <= c.startMs && c.startMs < a.endMs);

      if (callerBargedIn) {
        const yieldTimeMs = a.endMs - c.startMs;
        const passed = yieldTimeMs < cfg.bargeInYieldBudgetMs;
        bargeInEvents.push({
          callerTurnId: c.turnId,
          agentTurnId: a.turnId,
          bargeInStartMs: c.startMs,
          agentStopMs: a.endMs,
          yieldTimeMs,
          passed,
        });
        if (!passed) {
          violations.push(
            `Barge-in yield failure on ${c.turnId} interrupting ${a.turnId}: ${yieldTimeMs}ms >= ${cfg.bargeInYieldBudgetMs}ms`,
          );
        }
        if (overlapMs > cfg.harmfulOverlapGraceMs) {
          rawHarmfulIntervals.push([overlapStart + cfg.harmfulOverlapGraceMs, overlapEnd]);
          harmfulOverlapEvents += 1;
        }
      } else if (!c.isBackchannel) {
        rawHarmfulIntervals.push([overlapStart, overlapEnd]);
        harmfulOverlapEvents += 1;
      }
    }
  }

  const mergedAgentIntervals = mergeIntervals(agentEvents.map((a) => [a.startMs, a.endMs]));
  const totalAgentSpeechMs = mergedAgentIntervals.reduce((acc, [s, e]) => acc + (e - s), 0);
  const harmfulIntervals = mergeIntervals(rawHarmfulIntervals);
  const harmfulOverlapMs = harmfulIntervals.reduce((acc, [s, e]) => acc + (e - s), 0);
  const harmfulOverlapRate =
    totalAgentSpeechMs > 0 ? Math.min(1, harmfulOverlapMs / totalAgentSpeechMs) : 0;

  if (harmfulOverlapRate > cfg.maxHarmfulOverlapRate) {
    violations.push(
      `Harmful overlap rate ${(harmfulOverlapRate * 100).toFixed(2)}% > ${(cfg.maxHarmfulOverlapRate * 100).toFixed(2)}%`,
    );
  }

  const bargeInCount = bargeInEvents.length;
  const bargeInPassed = bargeInEvents.filter((b) => b.passed).length;
  const bargeInYieldPassRate = bargeInCount > 0 ? bargeInPassed / bargeInCount : 1;
  const maxBargeInYieldMs =
    bargeInCount > 0 ? Math.max(...bargeInEvents.map((b) => b.yieldTimeMs)) : 0;
  const meanBargeInYieldMs =
    bargeInCount > 0
      ? bargeInEvents.reduce((acc, b) => acc + b.yieldTimeMs, 0) / bargeInCount
      : 0;
  const bargeInCompliant = bargeInPassed === bargeInCount;

  // 4. Required Keyword Coverage
  const combinedNormText = agentEvents.map((e) => normalizeForKeywords(e.text)).join(' ');
  const matchedKeywords: string[] = [];
  const missingKeywords: string[] = [];

  for (const kw of reqKeywords) {
    const normKw = normalizeForKeywords(kw);
    if (!normKw) continue;
    const escaped = normKw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const regex = new RegExp(`(?:^|\\s)${escaped}(?:$|\\s)`, 'u');
    if (regex.test(combinedNormText)) {
      matchedKeywords.push(kw);
    } else {
      missingKeywords.push(kw);
    }
  }

  const totalChecked = matchedKeywords.length + missingKeywords.length;
  const keywordCoverageRate = totalChecked > 0 ? matchedKeywords.length / totalChecked : 1;
  if (keywordCoverageRate < cfg.minKeywordCoverageRate) {
    violations.push(`Missing required keywords: ${missingKeywords.join(', ')}`);
  }

  const compositeScore = Number(
    (
      0.25 * responseLatencyComplianceRate +
      0.25 * Math.max(0, 1 - harmfulOverlapRate) +
      0.25 * bargeInYieldPassRate +
      0.25 * keywordCoverageRate
    ).toFixed(4),
  );

  const passed =
    responseLatencyComplianceRate >= cfg.minResponseLatencyComplianceRate &&
    harmfulOverlapRate <= cfg.maxHarmfulOverlapRate &&
    bargeInCompliant &&
    keywordCoverageRate >= cfg.minKeywordCoverageRate;

  return {
    responseLatenciesMs,
    responseDetails,
    responseLatencyComplianceRate: Number(responseLatencyComplianceRate.toFixed(4)),
    p50ResponseLatencyMs: Number(p50ResponseLatencyMs.toFixed(2)),
    p95ResponseLatencyMs: Number(p95ResponseLatencyMs.toFixed(2)),
    maxResponseLatencyMs,
    totalAgentSpeechMs,
    harmfulOverlapMs,
    harmfulOverlapRate: Number(harmfulOverlapRate.toFixed(4)),
    harmfulOverlapEvents,
    harmfulIntervals,
    bargeInEvents,
    bargeInCount,
    bargeInYieldPassRate: Number(bargeInYieldPassRate.toFixed(4)),
    maxBargeInYieldMs,
    meanBargeInYieldMs: Number(meanBargeInYieldMs.toFixed(2)),
    bargeInCompliant,
    requiredKeywords: reqKeywords,
    matchedKeywords,
    missingKeywords,
    keywordCoverageRate: Number(keywordCoverageRate.toFixed(4)),
    compositeScore,
    passed,
    violations,
  };
}
