# voice-agent-lid-hysteresis-bench

Production-grade Python toolkit and benchmark suite solving two critical real-time multilingual voice AI bottlenecks across **English (`en`)**, **Turkish (`tr`)**, and **Arabic (`ar`)**:

1. **Mid-Conversation Language Flapping**: Prevents single-turn Language Identification (LID) misfires caused by code-switched technical/cultural loanwords (e.g., *"login"*, *"password"*, *"router"*, *"tamam"*, *"inshallah"*) and background noise spikes via a stateful N-turn hysteresis router with confidence decay and sub-millisecond latency logging.
2. **Turn-Taking & Barge-In Latency Verification**: Provides a deterministic millisecond-accurate voice episode evaluator (`score_voice_episode`) covering response latency SLA compliance, harmful double-talk overlap rate, caller barge-in yield time (`< 600 ms`), and multilingual required keyword coverage.

---

## Problem Statement

Real-time customer-service voice agents serving bilingual and trilingual callers (`en-US`, `tr-TR`, `ar-SA`) suffer from two compounding failure modes:

1. **Acoustic LID Flapping & Pipeline Stalls**: Naive voice routers switch STT/TTS language profiles on the first high-confidence frame or turn mismatch. When a Turkish caller says *"Telefondan login yapamıyorum, password reset hata veriyor"*, acoustic LID frequently spikes to `en`. Switching STT/TTS sessions mid-call triggers **180–210 ms** profile warm-swap latency, corrupts subsequent native-language transcription, and causes jarring voice-persona switches.
2. **Unverified Full-Duplex Turn-Taking**: Even when LID is stable, real-time voice pipelines routinely violate conversational SLAs—failing to yield within `600 ms` on caller barge-in, talking over active caller speech, exceeding response latency budgets (`> 800 ms`), or dropping mandatory compliance disclosures.

---

## Architecture

```text
  Caller Audio (PCM)
         │
         ▼
  ┌────────────────────────┐      barge-in / timestamps (ms)
  │  VAD & Streaming ASR   ├──────────────────────────────────────┐
  │  + Acoustic LID Engine │                                      │
  └──────────┬─────────────┘                                      │
             │ (detected_lang, confidence, transcript, ts_ms)     │
             ▼                                                    │
  ┌───────────────────────────────────────────────────────────┐   │
  │               LanguageHysteresisRouter                    │   │
  │                                                           │   │
  │  1. Temporal Decay ──► 0.5^(Δt / half_life_ms)            │   │
  │  2. Loanword Guard ──► EN/TR/AR lexicon + script/frame    │   │
  │  3. N-Turn Gate    ──► require N=2 high-conf turns        │   │
  │  4. Audit & Timer  ──► decision_latency_ms + swap_ms      │   │
  └──────────┬────────────────────────────────────────────────┘   │
             │ active_profile (en-US / tr-TR / ar-SA)             │
             ▼                                                    ▼
  ┌────────────────────────┐                        ┌─────────────────────────┐
  │ STT / TTS Orchestrator │── agent transcript ───►│   voice_eval_harness    │
  │ (Profile Warm-Swap)    │   (start_ms, end_ms)   │  score_voice_episode()  │
  └────────────────────────┘                        └─────────────────────────┘
                                                      • Latency SLA (<=800ms)
                                                      • Harmful Overlap Rate
                                                      • Barge-In Yield (<600ms)
                                                      • Keyword Coverage
```

---

## Repository Structure

```text
voice-agent-lid-hysteresis-bench/
├── src/
│   ├── __init__.py
│   ├── hysteresis_router.py     # LanguageHysteresisRouter & NaiveSingleTurnRouter
│   └── voice_eval_harness.py    # Deterministic score_voice_episode() SLA scorer
├── benchmarks/
│   ├── __init__.py
│   └── run_benchmark.py         # 30-call bilingual/trilingual comparative benchmark
├── tests/
│   ├── __init__.py
│   └── test_voice_pipeline.py   # Comprehensive pytest / unittest suite
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Benchmark Results (30 Synthetic Bilingual & Trilingual Calls)

Comparative evaluation across 30 deterministic customer-service call transcripts (250 caller turns spanning Turkish with English tech loanwords, Arabic with English/Turkish loanwords, English with Turkish/Arabic interjections, genuine mid-call bilingual switches, trilingual `EN -> TR -> AR` escalations, and temporal pause decay cases):

| Metric | Naive Single-Turn | Two-Turn Hysteresis | Delta / Improvement |
| --- | ---: | ---: | ---: |
| Calls / Caller Turns | 30 / 250 | 30 / 250 | — |
| Total Language Switches | 116 | 15 | -101 switches |
| False Switches (Flaps) | 101 | 0 | **-100.00%** reduction |
| False-Switch Rate | 40.40% | 0.00% | -40.40 pp |
| True Switch Recall | 100.00% (15/15) | 100.00% (15/15) | +0.00 pp |
| Mean Confirmation Lag | 0.00 turns | 1.00 turns | +1.00 turns |
| Router Compute Latency p50 | 0.0036 ms | 0.0122 ms | +0.0086 ms |
| Router Compute Latency p95 | 0.0054 ms | 0.0388 ms | +0.0334 ms |
| Per-Turn Total Latency Overhead p50 | 0.0051 ms | 0.0122 ms | +0.0071 ms |
| Per-Turn Total Latency Overhead p95 | 210.0050 ms | 180.0272 ms | **-29.9778 ms** |
| Total STT/TTS Profile-Swap Overhead | 22305.0 ms | 2925.0 ms | **-86.89%** overhead |

### Turn-Taking & Barge-In Harness Summary (30 Calls)

| Evaluation Metric | Result | Target SLA |
| --- | ---: | ---: |
| Episodes Passing All SLAs | 30 / 30 | 100% |
| Response Latency Compliance (<=800ms) | 100.00% | >= 90.00% |
| Mean Harmful Overlap Rate | 0.33% | <= 5.00% |
| Barge-In Yield Compliance (<600ms) | 100.00% (p50=235.0 ms, p95=280.0 ms) | 100% (<600 ms) |
| Required Keyword Coverage | 100.00% | 100.00% |

---

## Quickstart

### 1. Install dependencies & run the test suite

```bash
pip install -r requirements.txt && pytest
```

*(All core modules use the Python 3.10+ standard library with zero third-party runtime dependencies; you can also run `python3 -m unittest tests/test_voice_pipeline.py -v`.)*

### 2. Run the 30-call comparative benchmark

```bash
python benchmarks/run_benchmark.py
```

For machine-readable JSON metrics:

```bash
python benchmarks/run_benchmark.py --json
```

---

## Usage Examples

### Stateful Language Hysteresis Router

```python
from src.hysteresis_router import LanguageHysteresisRouter

router = LanguageHysteresisRouter(
    initial_language="tr",
    required_consecutive_turns=2,
    confidence_threshold=0.78,
    decay_factor=0.5,
)

# Turn 1: Code-switched English loanwords inside Turkish -> suppressed
d1 = router.process_turn(
    detected_language="en",
    confidence=0.88,
    transcript="Telefondan login yapamıyorum, password reset hata veriyor.",
    timestamp_ms=4200,
)
assert d1.active_language.value == "tr"
assert d1.loanword_suppressed is True

# Turns 2 & 3: Genuine sustained switch to English -> switches on turn 3
d2 = router.process_turn("en", 0.92, "Actually let us continue in English please.", timestamp_ms=8400)
d3 = router.process_turn("en", 0.94, "I cannot access my online banking profile.", timestamp_ms=12600)
assert d2.switched is False
assert d3.switched is True
assert d3.active_profile.stt_locale == "en-US"
```

### Deterministic Voice Episode Scorer

```python
from src.voice_eval_harness import TranscriptEvent, score_voice_episode

events = [
    TranscriptEvent("c1", "caller", 0, 1800, "Hello, I need a password reset."),
    TranscriptEvent("a1", "agent", 2150, 4800, "I can help with your password reset."),
    TranscriptEvent("c2", "caller", 4550, 6100, "Use SMS instead please.", is_barge_in=True),
    TranscriptEvent("a2", "agent", 6480, 8100, "Verified! Confirmation sent via SMS."),
]

scorecard = score_voice_episode(events, required_keywords=["Verified", "Confirmation"])
assert scorecard.passed is True
assert scorecard.barge_in_events[0].yield_time_ms == 250  # < 600ms SLA
```
