"""Deterministic voice episode evaluator for turn-taking and barge-in QA.

Scores simulated multi-turn caller/agent transcripts with millisecond timestamps
across four operational metrics:
1. Response latency budget compliance
2. Harmful overlap rate
3. Barge-in yield time (<600ms)
4. Required keyword coverage
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import unicodedata
from typing import Iterable, Literal, Optional, Sequence


SpeakerRole = Literal["caller", "agent"]

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _normalize_for_keywords(text: str) -> str:
    """Normalize multilingual text (EN/TR/AR) for deterministic keyword checks."""
    if not text:
        return ""
    cleaned = text.replace("İ", "i").replace("I", "i")
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = _ARABIC_DIACRITICS_RE.sub("", cleaned)
    cleaned = cleaned.casefold()
    cleaned = _PUNCT_STRIP_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping [start_ms, end_ms] intervals to prevent double counting."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


@dataclass(frozen=True, slots=True)
class TranscriptEvent:
    """Single timestamped speech segment in a caller/agent voice episode."""

    turn_id: str
    speaker: SpeakerRole
    start_ms: int
    end_ms: int
    text: str
    language: str = "en"
    is_barge_in: bool = False
    is_backchannel: bool = False

    def __post_init__(self) -> None:
        if self.speaker not in ("caller", "agent"):
            raise ValueError(f"Invalid speaker {self.speaker!r}; expected 'caller' or 'agent'.")
        if self.start_ms < 0:
            raise ValueError(f"start_ms must be >= 0 (got {self.start_ms}).")
        if self.end_ms < self.start_ms:
            raise ValueError(
                f"end_ms ({self.end_ms}) must be >= start_ms ({self.start_ms}) on turn {self.turn_id!r}."
            )

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Thresholds and SLA budgets for deterministic voice episode scoring."""

    response_latency_budget_ms: int = 800
    barge_in_yield_budget_ms: int = 600
    harmful_overlap_grace_ms: int = 200
    backchannel_max_ms: int = 350
    max_harmful_overlap_rate: float = 0.05
    min_response_latency_compliance_rate: float = 0.90
    min_keyword_coverage_rate: float = 1.0
    keyword_search_scope: Literal["agent", "all"] = "agent"

    def __post_init__(self) -> None:
        if self.response_latency_budget_ms < 0:
            raise ValueError("response_latency_budget_ms must be >= 0.")
        if self.barge_in_yield_budget_ms <= 0:
            raise ValueError("barge_in_yield_budget_ms must be > 0.")
        if self.harmful_overlap_grace_ms < 0:
            raise ValueError("harmful_overlap_grace_ms must be >= 0.")
        if not 0.0 <= self.max_harmful_overlap_rate <= 1.0:
            raise ValueError("max_harmful_overlap_rate must be in [0.0, 1.0].")
        if not 0.0 <= self.min_response_latency_compliance_rate <= 1.0:
            raise ValueError("min_response_latency_compliance_rate must be in [0.0, 1.0].")
        if not 0.0 <= self.min_keyword_coverage_rate <= 1.0:
            raise ValueError("min_keyword_coverage_rate must be in [0.0, 1.0].")
        if self.keyword_search_scope not in ("agent", "all"):
            raise ValueError("keyword_search_scope must be 'agent' or 'all'.")


@dataclass(frozen=True, slots=True)
class ResponseLatencyDetail:
    """Latency measurement for a caller-to-agent turn transition."""

    caller_turn_id: str
    agent_turn_id: str
    caller_end_ms: int
    agent_start_ms: int
    latency_ms: int
    within_budget: bool


@dataclass(frozen=True, slots=True)
class BargeInEventResult:
    """Yield timing evaluation for a single caller barge-in event."""

    caller_turn_id: str
    agent_turn_id: str
    barge_in_start_ms: int
    agent_stop_ms: int
    yield_time_ms: int
    passed: bool


@dataclass(frozen=True, slots=True)
class EpisodeEvaluation:
    """Complete deterministic scorecard for a multi-turn voice episode."""

    # Metric 1: Response latency budget compliance
    response_latencies_ms: tuple[int, ...]
    response_details: tuple[ResponseLatencyDetail, ...]
    response_latency_compliance_rate: float
    p50_response_latency_ms: float
    p95_response_latency_ms: float
    max_response_latency_ms: int

    # Metric 2: Harmful overlap rate
    total_agent_speech_ms: int
    harmful_overlap_ms: int
    harmful_overlap_rate: float
    harmful_overlap_events: int

    # Metric 3: Barge-in yield time (<600ms)
    barge_in_events: tuple[BargeInEventResult, ...]
    barge_in_count: int
    barge_in_yield_pass_rate: float
    max_barge_in_yield_ms: int
    mean_barge_in_yield_ms: float
    barge_in_compliant: bool

    # Metric 4: Required keyword coverage
    required_keywords: tuple[str, ...]
    matched_keywords: tuple[str, ...]
    missing_keywords: tuple[str, ...]
    keyword_coverage_rate: float

    # Aggregate verdict
    composite_score: float
    passed: bool
    violations: tuple[str, ...] = field(default_factory=tuple)


def score_voice_episode(
    events: Sequence[TranscriptEvent],
    required_keywords: Optional[Iterable[str]] = None,
    config: Optional[EvalConfig] = None,
) -> EpisodeEvaluation:
    """Score a timestamped multi-turn caller/agent voice transcript deterministically.

    Args:
        events: Sequence of ``TranscriptEvent`` utterances with millisecond timestamps.
        required_keywords: Optional list/iterable of keywords or phrases expected in
            the agent's responses (or full transcript if ``keyword_search_scope='all'``).
        config: Optional ``EvalConfig`` overriding SLA budgets.

    Returns:
        ``EpisodeEvaluation`` containing all four metrics, a composite score in
        ``[0.0, 1.0]``, overall ``passed`` boolean, and violation descriptions.
    """
    cfg = config or EvalConfig()
    req_keywords = tuple(k.strip() for k in (required_keywords or ()) if k and k.strip())

    # Stable deterministic chronological sort.
    ordered = sorted(events, key=lambda ev: (ev.start_ms, ev.end_ms))
    caller_events = [e for e in ordered if e.speaker == "caller"]
    agent_events = [e for e in ordered if e.speaker == "agent"]

    violations: list[str] = []

    # ------------------------------------------------------------------
    # 1. Response Latency Budget Compliance
    # ------------------------------------------------------------------
    response_details: list[ResponseLatencyDetail] = []
    # Pair each substantive agent response with the immediately preceding
    # caller utterance whose end_ms <= agent.start_ms (or overlapping barge-in
    # finish). Backchannel nods ("mm-hmm") are skipped when measuring turn latency.
    for idx, ev in enumerate(ordered):
        if ev.speaker != "agent" or ev.is_backchannel:
            continue
        # Walk backwards to find the caller turn that prompted this agent turn.
        prompting_caller: Optional[TranscriptEvent] = None
        for back_idx in range(idx - 1, -1, -1):
            prev = ordered[back_idx]
            if prev.speaker == "agent" and not prev.is_backchannel:
                # Another substantive agent turn already occurred before this one.
                break
            if prev.speaker == "caller" and not prev.is_backchannel:
                prompting_caller = prev
                break

        if prompting_caller is not None:
            # If the agent started slightly before caller ended (premature overlap),
            # response wait is 0ms; overlap is penalized separately in Metric 2.
            latency_ms = max(0, ev.start_ms - prompting_caller.end_ms)
            within_budget = latency_ms <= cfg.response_latency_budget_ms
            response_details.append(
                ResponseLatencyDetail(
                    caller_turn_id=prompting_caller.turn_id,
                    agent_turn_id=ev.turn_id,
                    caller_end_ms=prompting_caller.end_ms,
                    agent_start_ms=ev.start_ms,
                    latency_ms=latency_ms,
                    within_budget=within_budget,
                )
            )
            if not within_budget:
                violations.append(
                    f"Response latency budget exceeded on {prompting_caller.turn_id}->{ev.turn_id}: "
                    f"{latency_ms}ms > {cfg.response_latency_budget_ms}ms."
                )

    latencies = tuple(d.latency_ms for d in response_details)
    if response_details:
        compliant_count = sum(1 for d in response_details if d.within_budget)
        latency_compliance_rate = compliant_count / len(response_details)
        p50_lat = _percentile(latencies, 50.0)
        p95_lat = _percentile(latencies, 95.0)
        max_lat = max(latencies)
    else:
        latency_compliance_rate = 1.0
        p50_lat = 0.0
        p95_lat = 0.0
        max_lat = 0

    if latency_compliance_rate < cfg.min_response_latency_compliance_rate:
        violations.append(
            f"Response latency compliance {latency_compliance_rate:.2%} "
            f"< {cfg.min_response_latency_compliance_rate:.2%}."
        )

    # ------------------------------------------------------------------
    # 2. Harmful Overlap Rate  &  3. Barge-In Yield Time (<600ms)
    # ------------------------------------------------------------------
    barge_in_results: list[BargeInEventResult] = []
    harmful_intervals: list[tuple[int, int]] = []
    harmful_overlap_event_count = 0

    for a in agent_events:
        for c in caller_events:
            overlap_start = max(a.start_ms, c.start_ms)
            overlap_end = min(a.end_ms, c.end_ms)
            if overlap_end <= overlap_start:
                continue

            overlap_ms = overlap_end - overlap_start

            # Harmless short agent backchannel (e.g., "evet", "uh-huh") does not
            # constitute harmful interruption.
            if a.is_backchannel and overlap_ms <= cfg.backchannel_max_ms:
                continue

            # Determine if this overlap is a caller barge-in into an active agent turn.
            caller_barged_in = (a.start_ms < c.start_ms < a.end_ms) or (
                c.is_barge_in and a.start_ms <= c.start_ms < a.end_ms
            )

            if caller_barged_in:
                yield_time_ms = a.end_ms - c.start_ms
                # Prompt specifies strict < 600ms budget.
                passed = yield_time_ms < cfg.barge_in_yield_budget_ms
                barge_in_results.append(
                    BargeInEventResult(
                        caller_turn_id=c.turn_id,
                        agent_turn_id=a.turn_id,
                        barge_in_start_ms=c.start_ms,
                        agent_stop_ms=a.end_ms,
                        yield_time_ms=yield_time_ms,
                        passed=passed,
                    )
                )
                if not passed:
                    violations.append(
                        f"Barge-in yield failure on {c.turn_id} interrupting {a.turn_id}: "
                        f"{yield_time_ms}ms >= {cfg.barge_in_yield_budget_ms}ms."
                    )

                # Excess speech beyond acoustic stop grace window counts as harmful double-talk.
                if overlap_ms > cfg.harmful_overlap_grace_ms:
                    harmful_intervals.append(
                        (overlap_start + cfg.harmful_overlap_grace_ms, overlap_end)
                    )
                    harmful_overlap_event_count += 1
            else:
                # Agent spoke over an already-speaking caller (premature/interruptive overlap).
                if not c.is_backchannel:
                    harmful_intervals.append((overlap_start, overlap_end))
                    harmful_overlap_event_count += 1

    merged_agent_intervals = _merge_intervals([(a.start_ms, a.end_ms) for a in agent_events])
    total_agent_speech_ms = sum(end - start for start, end in merged_agent_intervals)

    merged_harmful = _merge_intervals(harmful_intervals)
    harmful_overlap_ms = sum(end - start for start, end in merged_harmful)

    if total_agent_speech_ms > 0:
        harmful_overlap_rate = min(1.0, harmful_overlap_ms / total_agent_speech_ms)
    else:
        harmful_overlap_rate = 0.0

    if harmful_overlap_rate > cfg.max_harmful_overlap_rate:
        violations.append(
            f"Harmful overlap rate {harmful_overlap_rate:.2%} "
            f"> max allowed {cfg.max_harmful_overlap_rate:.2%}."
        )

    if barge_in_results:
        barge_in_passed = sum(1 for r in barge_in_results if r.passed)
        barge_in_pass_rate = barge_in_passed / len(barge_in_results)
        max_barge_in_yield_ms = max(r.yield_time_ms for r in barge_in_results)
        mean_barge_in_yield_ms = sum(r.yield_time_ms for r in barge_in_results) / len(
            barge_in_results
        )
        barge_in_compliant = barge_in_passed == len(barge_in_results)
    else:
        barge_in_pass_rate = 1.0
        max_barge_in_yield_ms = 0
        mean_barge_in_yield_ms = 0.0
        barge_in_compliant = True

    # ------------------------------------------------------------------
    # 4. Required Keyword Coverage
    # ------------------------------------------------------------------
    scope_events = agent_events if cfg.keyword_search_scope == "agent" else ordered
    combined_norm_text = " ".join(_normalize_for_keywords(e.text) for e in scope_events)

    matched: list[str] = []
    missing: list[str] = []
    for kw in req_keywords:
        norm_kw = _normalize_for_keywords(kw)
        if not norm_kw:
            continue
        # Match whole token/phrase boundaries when possible to avoid partial-word hits.
        pattern = r"(?:^|\s)" + re.escape(norm_kw) + r"(?:$|\s)"
        if re.search(pattern, combined_norm_text):
            matched.append(kw)
        else:
            missing.append(kw)

    total_checked_kw = len(matched) + len(missing)
    keyword_coverage_rate = (len(matched) / total_checked_kw) if total_checked_kw > 0 else 1.0

    if keyword_coverage_rate < cfg.min_keyword_coverage_rate:
        violations.append(
            f"Keyword coverage {keyword_coverage_rate:.2%} < {cfg.min_keyword_coverage_rate:.2%} "
            f"(missing: {missing})."
        )

    # ------------------------------------------------------------------
    # Composite Score & Final Pass/Fail
    # ------------------------------------------------------------------
    overlap_quality = max(0.0, 1.0 - harmful_overlap_rate)
    composite_score = round(
        0.25 * latency_compliance_rate
        + 0.25 * overlap_quality
        + 0.25 * barge_in_pass_rate
        + 0.25 * keyword_coverage_rate,
        4,
    )

    episode_passed = (
        latency_compliance_rate >= cfg.min_response_latency_compliance_rate
        and harmful_overlap_rate <= cfg.max_harmful_overlap_rate
        and barge_in_compliant
        and keyword_coverage_rate >= cfg.min_keyword_coverage_rate
    )

    return EpisodeEvaluation(
        response_latencies_ms=latencies,
        response_details=tuple(response_details),
        response_latency_compliance_rate=round(latency_compliance_rate, 4),
        p50_response_latency_ms=round(p50_lat, 2),
        p95_response_latency_ms=round(p95_lat, 2),
        max_response_latency_ms=max_lat,
        total_agent_speech_ms=total_agent_speech_ms,
        harmful_overlap_ms=harmful_overlap_ms,
        harmful_overlap_rate=round(harmful_overlap_rate, 4),
        harmful_overlap_events=harmful_overlap_event_count,
        barge_in_events=tuple(barge_in_results),
        barge_in_count=len(barge_in_results),
        barge_in_yield_pass_rate=round(barge_in_pass_rate, 4),
        max_barge_in_yield_ms=max_barge_in_yield_ms,
        mean_barge_in_yield_ms=round(mean_barge_in_yield_ms, 2),
        barge_in_compliant=barge_in_compliant,
        required_keywords=req_keywords,
        matched_keywords=tuple(matched),
        missing_keywords=tuple(missing),
        keyword_coverage_rate=round(keyword_coverage_rate, 4),
        composite_score=composite_score,
        passed=episode_passed,
        violations=tuple(violations),
    )
