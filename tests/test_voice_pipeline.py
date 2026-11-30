"""Comprehensive test suite for voice-agent-lid-hysteresis-bench.

Compatible with both `pytest` and Python's built-in `unittest` runner:
    pytest
    python3 -m unittest tests/test_voice_pipeline.py -v
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.run_benchmark import (  # noqa: E402
    format_markdown_report,
    generate_synthetic_calls,
    main as benchmark_main,
    run_benchmark,
)
from src.hysteresis_router import (  # noqa: E402
    LANGUAGE_PROFILES,
    LanguageCode,
    LanguageHysteresisRouter,
    NaiveSingleTurnRouter,
    TurnInput,
)
from src.voice_eval_harness import (  # noqa: E402
    EvalConfig,
    TranscriptEvent,
    score_voice_episode,
)


class TestLanguageHysteresisRouter(unittest.TestCase):
    """Tests for LanguageHysteresisRouter stability, switching, decay, and logging."""

    def test_turkish_call_loanword_stability(self) -> None:
        router = LanguageHysteresisRouter(initial_language="tr", required_consecutive_turns=2)
        turns = [
            ("tr", 0.94, "Merhaba, internet bankacılığı şifremi sıfırlamak istiyorum.", 0),
            ("en", 0.89, "Telefondan login yapamıyorum, password reset hata veriyor.", 4000),
            ("en", 0.86, "Yeni şifre için SMS ile OTP kodu gelmedi.", 8000),
            ("en", 0.84, "Sistemde hala error mesajı görünüyor.", 12000),
            ("tr", 0.92, "Tamam, şimdi düzeldi, teşekkürler.", 16000),
        ]
        decisions = [
            router.process_turn(lang, conf, text, timestamp_ms=ts)
            for lang, conf, text, ts in turns
        ]

        self.assertEqual(router.active_language, LanguageCode.TR)
        self.assertTrue(all(not d.switched for d in decisions))
        self.assertTrue(decisions[1].loanword_suppressed)
        self.assertTrue(decisions[2].loanword_suppressed)
        self.assertTrue(decisions[3].loanword_suppressed)
        metrics = router.get_metrics()
        self.assertEqual(metrics.total_switches, 0)
        self.assertEqual(metrics.loanword_suppressions, 3)

    def test_arabic_call_loanword_stability(self) -> None:
        router = LanguageHysteresisRouter(initial_language="ar", required_consecutive_turns=2)
        turns = [
            ("ar", 0.93, "مرحبا، عندي مشكلة في جهاز router الإنترنت.", 0),
            ("en", 0.88, "إشارة WiFi ضعيفة والشبكة offline.", 3500),
            ("en", 0.85, "هل يمكن فتح ticket لخدمة support غداً؟", 7000),
            ("tr", 0.82, "تمام، شكراً.", 10500),
        ]
        for lang, conf, text, ts in turns:
            decision = router.process_turn(lang, conf, text, timestamp_ms=ts)
            self.assertFalse(decision.switched)
        self.assertEqual(router.active_language, LanguageCode.AR)
        self.assertGreaterEqual(router.get_metrics().loanword_suppressions, 2)

    def test_english_call_interjection_stability(self) -> None:
        router = LanguageHysteresisRouter(initial_language="en", required_consecutive_turns=2)
        turns = [
            ("tr", 0.85, "Merhaba", 0),
            ("ar", 0.84, "Inshallah", 3000),
            ("en", 0.94, "I need to check my monthly fiber invoice.", 6000),
            ("tr", 0.86, "Tamam, please proceed with the refund.", 9000),
            ("ar", 0.83, "Shukran!", 12000),
        ]
        for lang, conf, text, ts in turns:
            decision = router.process_turn(lang, conf, text, timestamp_ms=ts)
            self.assertFalse(decision.switched)
        self.assertEqual(router.active_language, LanguageCode.EN)

    def test_custom_loanword_extension(self) -> None:
        router = LanguageHysteresisRouter(
            initial_language="tr",
            custom_loanwords={"en": ["kubernetes", "microservice"]},
        )
        d1 = router.process_turn("en", 0.90, "Bu kubernetes microservice yeniden başladı.", 0)
        d2 = router.process_turn("en", 0.90, "Yine kubernetes uyarısı verdi.", 3000)
        self.assertFalse(d1.switched)
        self.assertFalse(d2.switched)
        self.assertTrue(d1.loanword_suppressed)
        self.assertEqual(router.active_language, LanguageCode.TR)

    def test_confirmed_two_turn_language_switch_and_profile_update(self) -> None:
        router = LanguageHysteresisRouter(initial_language="en", required_consecutive_turns=2)

        d1 = router.process_turn(
            "tr",
            0.91,
            "Bundan sonra Türkçe devam edebilir miyiz lütfen?",
            timestamp_ms=0,
        )
        self.assertFalse(d1.switched)
        self.assertEqual(d1.active_language, LanguageCode.EN)
        self.assertEqual(d1.candidate_language, LanguageCode.TR)
        self.assertEqual(d1.consecutive_count, 1)
        self.assertEqual(d1.switch_overhead_ms, 0.0)

        d2 = router.process_turn(
            "tr",
            0.94,
            "Faturamda geçen aya göre yüksek bir fark görünüyor.",
            timestamp_ms=3500,
        )
        self.assertTrue(d2.switched)
        self.assertEqual(d2.previous_language, LanguageCode.EN)
        self.assertEqual(d2.active_language, LanguageCode.TR)
        self.assertIsNone(d2.candidate_language)
        self.assertEqual(d2.consecutive_count, 0)
        self.assertEqual(d2.active_profile, LANGUAGE_PROFILES[LanguageCode.TR])
        self.assertEqual(
            d2.switch_overhead_ms,
            LANGUAGE_PROFILES[LanguageCode.TR].profile_swap_overhead_ms,
        )
        self.assertGreaterEqual(d2.decision_latency_ms, 0.0)

    def test_configurable_three_turn_hysteresis(self) -> None:
        router = LanguageHysteresisRouter(
            initial_language="en",
            required_consecutive_turns=3,
            confidence_threshold=0.80,
        )
        t1 = router.process_turn("ar", 0.90, "أريد التحدث باللغة العربية من فضلك.", 0)
        t2 = router.process_turn("ar", 0.91, "عندي استفسار عن الفاتورة الشهرية.", 3000)
        self.assertFalse(t1.switched)
        self.assertFalse(t2.switched)
        self.assertEqual(t2.consecutive_count, 2)

        t3 = router.process_turn("ar", 0.92, "هل يمكنك التحقق من الرصيد الحالي؟", 6000)
        self.assertTrue(t3.switched)
        self.assertEqual(router.active_language, LanguageCode.AR)

    def test_single_spike_reverted_by_active_turn_does_not_switch(self) -> None:
        router = LanguageHysteresisRouter(initial_language="en", required_consecutive_turns=2)
        d1 = router.process_turn("tr", 0.89, "Şimdi Türkçe konuşmak istiyorum.", 0)
        self.assertEqual(d1.consecutive_count, 1)

        d2 = router.process_turn("en", 0.93, "Sorry, I meant to keep speaking English.", 3000)
        self.assertFalse(d2.switched)
        self.assertIsNone(d2.candidate_language)
        self.assertEqual(d2.consecutive_count, 0)

        d3 = router.process_turn("tr", 0.88, "Ankara şubesi hakkında sorum vardı.", 6000)
        self.assertFalse(d3.switched)
        self.assertEqual(d3.consecutive_count, 1)
        self.assertEqual(router.active_language, LanguageCode.EN)

    def test_confidence_decay_on_low_confidence_and_temporal_gap(self) -> None:
        router = LanguageHysteresisRouter(
            initial_language="en",
            required_consecutive_turns=2,
            confidence_threshold=0.78,
            decay_factor=0.5,
            decay_half_life_ms=10_000.0,
        )
        # Candidate turn 1 at t=0.
        d1 = router.process_turn("tr", 0.86, "Türkçe destek almak istiyorum.", timestamp_ms=0)
        self.assertEqual(d1.consecutive_count, 1)

        # Low-confidence noise turn decays candidate confidence below threshold and resets streak.
        d2 = router.process_turn("tr", 0.55, "hmm belki", timestamp_ms=3000)
        self.assertFalse(d2.switched)
        self.assertTrue(d2.low_confidence_decayed)
        self.assertEqual(d2.consecutive_count, 0)

        # Fresh high-confidence turn starts at 1/2 again.
        d3 = router.process_turn("tr", 0.88, "Faturamı kontrol edebilir misiniz?", timestamp_ms=6000)
        self.assertFalse(d3.switched)
        self.assertEqual(d3.consecutive_count, 1)

        # Long 25-second silence (> 2 half-lives) decays stale candidate streak before t=31000.
        d4 = router.process_turn("tr", 0.90, "Ödeme detayını paylaşır mısınız?", timestamp_ms=31000)
        self.assertFalse(d4.switched)
        self.assertTrue(d4.low_confidence_decayed)
        self.assertEqual(d4.consecutive_count, 1)

    def test_edge_cases_and_reset(self) -> None:
        with self.assertRaises(ValueError):
            LanguageHysteresisRouter(required_consecutive_turns=0)
        with self.assertRaises(ValueError):
            LanguageHysteresisRouter(confidence_threshold=1.2)
        with self.assertRaises(ValueError):
            LanguageHysteresisRouter(decay_factor=1.0)
        with self.assertRaises(ValueError):
            LanguageHysteresisRouter(initial_language="de")

        router = LanguageHysteresisRouter(initial_language="en")
        # Empty / punctuation-only transcript should not advance candidate switch.
        empty_d = router.process(TurnInput("tr", 0.95, "   ...   ", timestamp_ms=100))
        self.assertFalse(empty_d.switched)
        self.assertEqual(empty_d.reason, "empty_transcript_decay")

        # Unsupported LID tag gracefully retains active language.
        unk_d = router.process_turn("fr", 0.95, "Bonjour monsieur", timestamp_ms=500)
        self.assertFalse(unk_d.switched)
        self.assertEqual(unk_d.active_language, LanguageCode.EN)
        self.assertEqual(unk_d.reason, "unsupported_language_retained_active")

        # Reset restores initial state and clears history.
        router.process_turn("tr", 0.92, "Türkçe devam edelim lütfen.", timestamp_ms=1000)
        router.process_turn("tr", 0.94, "Hesabımı kontrol etmek istiyorum.", timestamp_ms=2000)
        self.assertEqual(router.active_language, LanguageCode.TR)
        router.reset("ar")
        self.assertEqual(router.active_language, LanguageCode.AR)
        self.assertEqual(len(router.history), 0)
        self.assertEqual(router.get_metrics().total_turns, 0)

    def test_naive_router_flaps_where_hysteresis_holds(self) -> None:
        naive = NaiveSingleTurnRouter(initial_language="tr")
        hyst = LanguageHysteresisRouter(initial_language="tr")
        stream = [
            ("tr", 0.93, "Merhaba, modem bağlantım koptu.", 0),
            ("en", 0.87, "Router üzerinde error ışığı var, wifi offline.", 3000),
            ("tr", 0.92, "Tekrar başlattım ama düzelmedi.", 6000),
        ]
        for lang, conf, text, ts in stream:
            naive.process_turn(lang, conf, text, ts)
            hyst.process_turn(lang, conf, text, ts)

        self.assertEqual(naive.get_metrics().total_switches, 2)
        self.assertEqual(hyst.get_metrics().total_switches, 0)
        self.assertEqual(hyst.active_language, LanguageCode.TR)


class TestVoiceEvalHarness(unittest.TestCase):
    """Tests for deterministic score_voice_episode metrics and edge cases."""

    def test_compliant_episode_passes_all_metrics(self) -> None:
        events = [
            TranscriptEvent("c1", "caller", 0, 1800, "Hello, I need to reset my password."),
            TranscriptEvent(
                "a1",
                "agent",
                2150,
                4800,
                "I can help with your password reset. Please confirm your email.",
            ),
            # Caller barges in at 4550ms; agent yields at 4800ms -> 250ms (<600ms)
            TranscriptEvent(
                "c2",
                "caller",
                4550,
                6100,
                "Actually use my phone number instead.",
                is_barge_in=True,
            ),
            TranscriptEvent(
                "a2",
                "agent",
                6500,
                8400,
                "Verified! Your reset confirmation has been sent via SMS.",
            ),
        ]
        res = score_voice_episode(events, required_keywords=["Verified", "confirmation"])
        self.assertTrue(res.passed)
        self.assertEqual(res.response_latency_compliance_rate, 1.0)
        self.assertEqual(res.barge_in_count, 1)
        self.assertTrue(res.barge_in_compliant)
        self.assertEqual(res.barge_in_events[0].yield_time_ms, 250)
        self.assertEqual(res.keyword_coverage_rate, 1.0)
        self.assertLessEqual(res.harmful_overlap_rate, 0.05)

    def test_barge_in_yield_failure_at_and_above_600ms(self) -> None:
        # Case 1: 750ms yield (>600ms) -> fails
        events_slow = [
            TranscriptEvent("a1", "agent", 0, 3000, "Let me read the entire policy disclaimer first."),
            TranscriptEvent("c1", "caller", 2250, 3400, "Stop, I already know the policy.", is_barge_in=True),
            TranscriptEvent("a2", "agent", 3650, 4800, "Understood, skipping disclaimer."),
        ]
        res_slow = score_voice_episode(events_slow, required_keywords=["Understood"])
        self.assertFalse(res_slow.barge_in_compliant)
        self.assertFalse(res_slow.passed)
        self.assertEqual(res_slow.barge_in_events[0].yield_time_ms, 750)
        self.assertFalse(res_slow.barge_in_events[0].passed)
        self.assertTrue(any("Barge-in yield failure" in v for v in res_slow.violations))

        # Case 2: Exact 600ms boundary violates strict <600ms requirement
        events_boundary = [
            TranscriptEvent("a1", "agent", 0, 2600, "Reading terms and conditions now."),
            TranscriptEvent("c1", "caller", 2000, 2900, "Skip please.", is_barge_in=True),
            TranscriptEvent("a2", "agent", 3100, 3900, "Done."),
        ]
        res_boundary = score_voice_episode(events_boundary)
        self.assertFalse(res_boundary.barge_in_compliant)
        self.assertEqual(res_boundary.max_barge_in_yield_ms, 600)

        # Case 3: 599ms passes strict <600ms budget
        events_ok = [
            TranscriptEvent("a1", "agent", 0, 2599, "Reading terms and conditions now."),
            TranscriptEvent("c1", "caller", 2000, 2900, "Skip please.", is_barge_in=True),
            TranscriptEvent("a2", "agent", 3100, 3900, "Done."),
        ]
        res_ok = score_voice_episode(
            events_ok,
            config=EvalConfig(max_harmful_overlap_rate=0.25),
        )
        self.assertTrue(res_ok.barge_in_compliant)

    def test_response_latency_budget_failure_and_multi_segment_caller(self) -> None:
        events = [
            TranscriptEvent("c1", "caller", 0, 1000, "Hello?"),
            # Caller continues after brief 400ms pause -> agent latency measured from c2.end_ms
            TranscriptEvent("c2", "caller", 1400, 2500, "My internet is down."),
            TranscriptEvent("a1", "agent", 2900, 4100, "Checking your line now."),  # 400ms (ok)
            TranscriptEvent("c3", "caller", 4400, 5600, "Any update?"),
            TranscriptEvent("a2", "agent", 6750, 7800, "Line reset complete."),  # 1150ms (>800ms!)
        ]
        res = score_voice_episode(events, required_keywords=["Line reset"])
        self.assertEqual(res.response_latencies_ms, (400, 1150))
        self.assertEqual(res.response_latency_compliance_rate, 0.5)
        self.assertFalse(res.passed)

    def test_harmful_overlap_vs_harmless_backchannel(self) -> None:
        # Agent backchannel during caller speech <= 350ms should NOT be penalized.
        events_clean = [
            TranscriptEvent("c1", "caller", 0, 3000, "My address is forty two Oak Street."),
            TranscriptEvent("a_bc", "agent", 1200, 1450, "Mm-hmm.", is_backchannel=True),
            TranscriptEvent("a1", "agent", 3300, 4500, "Got it, updating your address."),
        ]
        res_clean = score_voice_episode(events_clean)
        self.assertEqual(res_clean.harmful_overlap_ms, 0)
        self.assertEqual(res_clean.harmful_overlap_rate, 0.0)
        self.assertTrue(res_clean.passed)

        # Agent interrupting caller with substantive speech IS harmful overlap.
        events_interrupt = [
            TranscriptEvent("c1", "caller", 0, 3000, "My address is forty two Oak Street."),
            TranscriptEvent("a1", "agent", 1500, 4000, "Please hold on while I interrupt you."),
        ]
        res_interrupt = score_voice_episode(events_interrupt)
        self.assertEqual(res_interrupt.harmful_overlap_ms, 1500)
        self.assertGreater(res_interrupt.harmful_overlap_rate, 0.5)
        self.assertFalse(res_interrupt.passed)

    def test_multilingual_keyword_coverage_normalization(self) -> None:
        events = [
            TranscriptEvent("c1", "caller", 0, 1200, "İade ve doğrulama durumu nedir?", language="tr"),
            TranscriptEvent(
                "a1",
                "agent",
                1500,
                3200,
                "İADE talebiniz doğrulandı. التَّحَقُّق مكتمل.",
                language="tr",
            ),
        ]
        res = score_voice_episode(
            events,
            required_keywords=["iade", "doğrulandı", "التحقق", "referans"],
        )
        self.assertEqual(res.matched_keywords, ("iade", "doğrulandı", "التحقق"))
        self.assertEqual(res.missing_keywords, ("referans",))
        self.assertEqual(res.keyword_coverage_rate, 0.75)
        self.assertFalse(res.passed)

    def test_empty_and_invalid_transcript_edge_cases(self) -> None:
        empty_res = score_voice_episode([])
        self.assertTrue(empty_res.passed)
        self.assertEqual(empty_res.composite_score, 1.0)
        self.assertEqual(empty_res.harmful_overlap_rate, 0.0)

        with self.assertRaises(ValueError):
            TranscriptEvent("bad", "caller", 500, 400, "Invalid timestamps")
        with self.assertRaises(ValueError):
            TranscriptEvent("bad", "caller", -10, 100, "Negative start")
        with self.assertRaises(ValueError):
            TranscriptEvent("bad", "system", 0, 100, "Invalid speaker")  # type: ignore[arg-type]


class TestBenchmarkSuite(unittest.TestCase):
    """Integration tests verifying the 30-call benchmark execution and gains."""

    def test_benchmark_generates_30_calls_and_reduces_flapping(self) -> None:
        calls = generate_synthetic_calls()
        self.assertEqual(len(calls), 30)

        results = run_benchmark()
        naive = results["naive"]
        hyst = results["hysteresis"]
        false_red = results["false_switch_reduction_pct"]
        ep = results["episode_eval"]

        self.assertGreater(naive.false_switches, 50)
        self.assertEqual(hyst.false_switches, 0)
        self.assertGreaterEqual(false_red, 95.0)
        self.assertEqual(hyst.true_switch_recall_pct, 100.0)
        self.assertLess(hyst.router_compute_p95_ms, 5.0)
        self.assertEqual(ep["episodes_passed"], 30.0)
        self.assertEqual(ep["barge_in_pass_pct"], 100.0)

        md = format_markdown_report(results)
        self.assertIn("False-Switch Rate", md)
        self.assertEqual(benchmark_main(["--json"]), 0)


if __name__ == "__main__":
    unittest.main()
