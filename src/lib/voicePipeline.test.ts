import test from 'node:test';
import assert from 'node:assert/strict';
import {
  LanguageHysteresisRouter,
  scoreVoiceEpisode,
  type TranscriptEvent,
} from './voicePipeline';
import { runBenchmarkSuite } from './syntheticCalls';

test('Loanword guard holds Turkish active language under English tech spikes', () => {
  const router = new LanguageHysteresisRouter({
    initialLanguage: 'tr',
    requiredConsecutiveTurns: 2,
  });

  const d1 = router.processTurn('en', 0.89, 'Telefondan login yapamıyorum, password reset hata veriyor.', 4000);
  const d2 = router.processTurn('en', 0.86, 'Yeni şifre için SMS ile OTP kodu gelmedi.', 8000);

  assert.equal(d1.switched, false);
  assert.equal(d2.switched, false);
  assert.equal(d1.loanwordSuppressed, true);
  assert.equal(d2.loanwordSuppressed, true);
  assert.equal(router.activeLanguage, 'tr');
});

test('Two consecutive non-loanword high-confidence turns confirm switch', () => {
  const router = new LanguageHysteresisRouter({
    initialLanguage: 'en',
    requiredConsecutiveTurns: 2,
  });

  const d1 = router.processTurn('tr', 0.91, 'Bundan sonra Türkçe devam edebilir miyiz lütfen?', 0);
  assert.equal(d1.switched, false);
  assert.equal(d1.consecutiveCount, 1);

  const d2 = router.processTurn('tr', 0.94, 'Faturamda geçen aya göre yüksek bir fark görünüyor.', 3500);
  assert.equal(d2.switched, true);
  assert.equal(d2.activeLanguage, 'tr');
  assert.equal(d2.activeProfile.sttLocale, 'tr-TR');
});

test('scoreVoiceEpisode catches barge-in yield failure >= 600ms', () => {
  const events: TranscriptEvent[] = [
    { turnId: 'a1', speaker: 'agent', startMs: 0, endMs: 3000, text: 'Reading full policy.', language: 'en' },
    { turnId: 'c1', speaker: 'caller', startMs: 2250, endMs: 3400, text: 'Stop please.', language: 'en', isBargeIn: true },
    { turnId: 'a2', speaker: 'agent', startMs: 3650, endMs: 4400, text: 'Understood.', language: 'en' },
  ];

  const evalRes = scoreVoiceEpisode(events, ['Understood']);
  assert.equal(evalRes.bargeInCompliant, false);
  assert.equal(evalRes.passed, false);
  assert.equal(evalRes.bargeInEvents[0].yieldTimeMs, 750);
});

test('30-call TypeScript benchmark matches Python baseline accuracy', () => {
  const res = runBenchmarkSuite();
  assert.equal(res.rows.length, 30);
  assert.equal(res.naive.falseSwitches, 101);
  assert.equal(res.hysteresis.falseSwitches, 0);
  assert.equal(res.falseSwitchReductionPct, 100);
  assert.equal(res.hysteresis.trueSwitchRecallPct, 100);
  assert.equal(res.episodesPassed, 30);
});
