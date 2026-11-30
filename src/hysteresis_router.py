"""Stateful Language-ID (LID) Hysteresis Router for real-time voice agents.

Prevents mid-conversation language flapping across English (en), Turkish (tr),
and Arabic (ar) caused by transient acoustic LID errors, low-confidence
background noise, and code-switched technical or cultural loanwords.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import re
import time
import unicodedata
from typing import Iterable, Mapping, Optional


class LanguageCode(str, Enum):
    """Supported real-time STT/TTS voice pipeline languages."""

    EN = "en"
    TR = "tr"
    AR = "ar"


@dataclass(frozen=True, slots=True)
class LanguageProfile:
    """STT/TTS runtime profile configuration for a supported language."""

    language: LanguageCode
    stt_locale: str
    stt_model: str
    tts_voice_id: str
    tts_sample_rate_hz: int
    profile_swap_overhead_ms: float


LANGUAGE_PROFILES: dict[LanguageCode, LanguageProfile] = {
    LanguageCode.EN: LanguageProfile(
        language=LanguageCode.EN,
        stt_locale="en-US",
        stt_model="streaming-conformer-en-v2",
        tts_voice_id="neural-en-us-aria",
        tts_sample_rate_hz=24000,
        profile_swap_overhead_ms=180.0,
    ),
    LanguageCode.TR: LanguageProfile(
        language=LanguageCode.TR,
        stt_locale="tr-TR",
        stt_model="streaming-conformer-tr-v2",
        tts_voice_id="neural-tr-tr-defne",
        tts_sample_rate_hz=24000,
        profile_swap_overhead_ms=195.0,
    ),
    LanguageCode.AR: LanguageProfile(
        language=LanguageCode.AR,
        stt_locale="ar-SA",
        stt_model="streaming-conformer-ar-v2",
        tts_voice_id="neural-ar-sa-layla",
        tts_sample_rate_hz=24000,
        profile_swap_overhead_ms=210.0,
    ),
}


# Curated lexicon of high-frequency code-switched loanwords and cross-lingual
# fillers observed in multilingual customer-service calls (telecom, banking,
# SaaS support) across English, Turkish, and Arabic.
DEFAULT_LOANWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        {
            "account",
            "app",
            "billing",
            "bye",
            "cancel",
            "card",
            "chat",
            "check",
            "code",
            "confirm",
            "cvv",
            "download",
            "email",
            "error",
            "help",
            "hello",
            "hi",
            "iban",
            "id",
            "install",
            "internet",
            "invoice",
            "limit",
            "link",
            "login",
            "mail",
            "mobile",
            "modem",
            "network",
            "number",
            "offline",
            "ok",
            "okay",
            "online",
            "order",
            "otp",
            "package",
            "password",
            "payment",
            "pin",
            "plan",
            "port",
            "problem",
            "profile",
            "refund",
            "reset",
            "restart",
            "roaming",
            "router",
            "server",
            "service",
            "sim",
            "sms",
            "sorry",
            "status",
            "support",
            "system",
            "thank",
            "thanks",
            "ticket",
            "token",
            "update",
            "upgrade",
            "user",
            "username",
            "verify",
            "wifi",
        }
    ),
    "tr": frozenset(
        {
            "alo",
            "bey",
            "efendim",
            "evet",
            "hanim",
            "hanım",
            "hayir",
            "hayır",
            "lutfen",
            "lütfen",
            "merhaba",
            "pardon",
            "sagol",
            "sağol",
            "selam",
            "sey",
            "şey",
            "tamam",
            "tesekkurler",
            "teşekkürler",
            "yani",
            "yok",
        }
    ),
    "ar": frozenset(
        {
            "ahlan",
            "aywa",
            "habibi",
            "inshallah",
            "khalas",
            "la",
            "marhaba",
            "mashallah",
            "mumtaz",
            "naam",
            "shukran",
            "tayyib",
            "wallah",
            "yalla",
            "أهلا",
            "أهلاً",
            "إن",
            "الله",
            "ايوه",
            "تمام",
            "خلاص",
            "شاء",
            "شكرا",
            "شكراً",
            "طيب",
            "مرحبا",
            "ممتاز",
            "نعم",
            "والله",
            "يلا",
        }
    ),
}

# Lightweight high-precision anchor tokens for active-language syntactic framing.
_ACTIVE_FRAME_MARKERS: dict[LanguageCode, frozenset[str]] = {
    LanguageCode.TR: frozenset(
        {
            "ama",
            "ben",
            "benim",
            "bir",
            "bu",
            "değil",
            "degil",
            "fatura",
            "faturam",
            "giriş",
            "giris",
            "hesabım",
            "hesabim",
            "için",
            "icin",
            "ile",
            "istiyorum",
            "lütfen",
            "mi",
            "mı",
            "nasıl",
            "nasil",
            "şifre",
            "sifre",
            "şifremi",
            "sifremi",
            "var",
            "ve",
            "yapamıyorum",
            "yapamiyorum",
            "yardım",
            "yardim",
        }
    ),
    LanguageCode.EN: frozenset(
        {
            "about",
            "account",
            "can",
            "could",
            "for",
            "have",
            "help",
            "need",
            "please",
            "the",
            "this",
            "want",
            "with",
            "would",
            "you",
            "your",
        }
    ),
    LanguageCode.AR: frozenset(
        {
            "أريد",
            "اريد",
            "الحساب",
            "الرقم",
            "السلام",
            "المرور",
            "المساعدة",
            "أنا",
            "انا",
            "عندي",
            "في",
            "كيف",
            "لا",
            "لو",
            "ممكن",
            "من",
            "هذا",
            "هل",
            "سمحت",
            "فضلك",
        }
    ),
}

_TURKISH_DIACRITICS = frozenset("çğıİöşüÇĞÖŞÜ")
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")


def _normalize_text(text: str) -> str:
    """Normalize multilingual text consistently for EN, TR, and AR."""
    if not text:
        return ""
    # Handle Turkish uppercase I-with-dot before lowercasing.
    cleaned = text.replace("İ", "i").replace("I", "i")
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = _ARABIC_DIACRITICS_RE.sub("", cleaned)
    return cleaned.casefold()


def _tokenize(text: str) -> list[str]:
    """Extract normalized alphanumeric/Unicode word tokens."""
    normalized = _normalize_text(text)
    return _TOKEN_RE.findall(normalized)


def coerce_language(language: LanguageCode | str) -> LanguageCode:
    """Convert a string or LanguageCode to a validated LanguageCode enum."""
    if isinstance(language, LanguageCode):
        return language
    norm = str(language).strip().lower()
    for code in LanguageCode:
        if code.value == norm or norm.startswith(f"{code.value}-") or norm.startswith(f"{code.value}_"):
            return code
    raise ValueError(
        f"Unsupported language code {language!r}. Expected one of {[c.value for c in LanguageCode]}."
    )


@dataclass(frozen=True, slots=True)
class TurnInput:
    """Input payload for a single caller utterance turn."""

    detected_language: LanguageCode | str
    confidence: float
    transcript: str = ""
    timestamp_ms: Optional[int] = None


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """Audit record emitted for each processed turn."""

    turn_index: int
    timestamp_ms: Optional[int]
    detected_language: LanguageCode
    confidence: float
    active_language: LanguageCode
    previous_language: LanguageCode
    switched: bool
    reason: str
    candidate_language: Optional[LanguageCode]
    consecutive_count: int
    decayed_confidence: float
    loanword_suppressed: bool
    low_confidence_decayed: bool
    decision_latency_ms: float
    switch_overhead_ms: float
    active_profile: LanguageProfile


@dataclass(frozen=True, slots=True)
class RouterMetrics:
    """Aggregated routing and latency statistics across a call session."""

    total_turns: int
    total_switches: int
    loanword_suppressions: int
    low_confidence_suppressions: int
    temporal_decays: int
    decision_latency_p50_ms: float
    decision_latency_p95_ms: float
    decision_latency_mean_ms: float
    total_switch_overhead_ms: float
    final_language: LanguageCode


def _percentile(values: list[float], pct: float) -> float:
    """Deterministic linear-interpolated percentile helper."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


class LanguageHysteresisRouter:
    """Stateful language-ID hysteresis router for EN/TR/AR voice pipelines.

    Requires ``required_consecutive_turns`` (default 2) high-confidence,
    non-loanword turns in a candidate language before switching the active
    STT/TTS language profile. Applies confidence decay on noisy/low-confidence
    turns and stale temporal gaps, and logs per-turn decision latency in ms.
    """

    def __init__(
        self,
        initial_language: LanguageCode | str = LanguageCode.EN,
        required_consecutive_turns: int = 2,
        confidence_threshold: float = 0.78,
        decay_factor: float = 0.5,
        decay_half_life_ms: float = 15_000.0,
        loanword_ratio_threshold: float = 0.45,
        custom_loanwords: Optional[Mapping[str, Iterable[str]]] = None,
    ) -> None:
        if required_consecutive_turns < 1:
            raise ValueError("required_consecutive_turns must be >= 1.")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be within [0.0, 1.0].")
        if not 0.0 < decay_factor < 1.0:
            raise ValueError("decay_factor must be strictly between 0.0 and 1.0.")
        if decay_half_life_ms <= 0.0:
            raise ValueError("decay_half_life_ms must be > 0.")
        if not 0.0 < loanword_ratio_threshold <= 1.0:
            raise ValueError("loanword_ratio_threshold must be within (0.0, 1.0].")

        self.initial_language: LanguageCode = coerce_language(initial_language)
        self.required_consecutive_turns: int = int(required_consecutive_turns)
        self.confidence_threshold: float = float(confidence_threshold)
        self.decay_factor: float = float(decay_factor)
        self.decay_half_life_ms: float = float(decay_half_life_ms)
        self.loanword_ratio_threshold: float = float(loanword_ratio_threshold)

        merged_loanwords: dict[str, set[str]] = {
            lang: set(words) for lang, words in DEFAULT_LOANWORDS.items()
        }
        if custom_loanwords:
            for lang_key, words in custom_loanwords.items():
                code = coerce_language(lang_key).value
                merged_loanwords.setdefault(code, set()).update(
                    _normalize_text(w) for w in words if w.strip()
                )
        self._loanwords: dict[str, frozenset[str]] = {
            k: frozenset(v) for k, v in merged_loanwords.items()
        }
        self._all_loanwords: frozenset[str] = frozenset().union(*self._loanwords.values())

        self._active_language: LanguageCode = self.initial_language
        self._candidate_language: Optional[LanguageCode] = None
        self._consecutive_count: int = 0
        self._decayed_confidence: float = 0.0
        self._last_turn_timestamp_ms: Optional[int] = None
        self._history: list[RoutingDecision] = []

        self._loanword_suppressions: int = 0
        self._low_confidence_suppressions: int = 0
        self._temporal_decays: int = 0

    @property
    def active_language(self) -> LanguageCode:
        return self._active_language

    @property
    def active_profile(self) -> LanguageProfile:
        return LANGUAGE_PROFILES[self._active_language]

    @property
    def candidate_language(self) -> Optional[LanguageCode]:
        return self._candidate_language

    @property
    def consecutive_count(self) -> int:
        return self._consecutive_count

    @property
    def decayed_confidence(self) -> float:
        return self._decayed_confidence

    @property
    def history(self) -> tuple[RoutingDecision, ...]:
        return tuple(self._history)

    def reset(self, initial_language: Optional[LanguageCode | str] = None) -> None:
        """Reset router state and telemetry logs for a new call session."""
        if initial_language is not None:
            self.initial_language = coerce_language(initial_language)
        self._active_language = self.initial_language
        self._candidate_language = None
        self._consecutive_count = 0
        self._decayed_confidence = 0.0
        self._last_turn_timestamp_ms = None
        self._history.clear()
        self._loanword_suppressions = 0
        self._low_confidence_suppressions = 0
        self._temporal_decays = 0

    def is_code_switched_loanword(
        self,
        transcript: str,
        detected_language: LanguageCode,
    ) -> bool:
        """Return True if a candidate-language spike is caused by code-switched loanwords.

        Detects three common real-time voice LID failure patterns:
        1. Isolated single-token cross-lingual filler/loanword (e.g. "tamam",
           "okay", "inshallah", "password", "router").
        2. Active-language syntactic/script framing mixed with borrowed terms
           from ``detected_language`` (e.g. Turkish utterance containing English
           words like "login", "reset", "wifi", "ticket", or Arabic script mixed
           with English technical nouns).
        3. Utterances whose tokens are dominated by known borrowed loanwords at
           or above ``loanword_ratio_threshold`` without native frame markers in
           ``detected_language``.
        """
        if detected_language == self._active_language:
            return False

        tokens = _tokenize(transcript)
        if not tokens:
            return False

        candidate_loanwords = self._loanwords.get(detected_language.value, frozenset())
        active_markers = _ACTIVE_FRAME_MARKERS.get(self._active_language, frozenset())
        candidate_markers = _ACTIVE_FRAME_MARKERS.get(detected_language, frozenset())

        # 1. Single-token cross-lingual filler or borrowed noun/verb.
        if len(tokens) == 1 and tokens[0] in self._all_loanwords:
            return True

        # 2. Check active-language script & lexical framing mixed with loanwords.
        has_turkish_diacritics = any(ch in _TURKISH_DIACRITICS for ch in transcript)
        has_arabic_script = bool(_ARABIC_CHAR_RE.search(transcript))
        active_frame_hits = sum(1 for t in tokens if t in active_markers)
        candidate_frame_hits = sum(1 for t in tokens if t in candidate_markers)
        candidate_loanword_hits = sum(1 for t in tokens if t in candidate_loanwords)
        shared_loanword_hits = sum(1 for t in tokens if t in self._loanwords.get(self._active_language.value, frozenset()))

        active_script_confirmed = (
            (self._active_language == LanguageCode.TR and has_turkish_diacritics)
            or (self._active_language == LanguageCode.AR and has_arabic_script)
        )

        # If the utterance clearly carries the active language's script or grammar
        # along with borrowed candidate loanwords (and lacks genuine candidate syntax),
        # treat it as code-switching inside the active language.
        if (active_script_confirmed or active_frame_hits > 0) and candidate_loanword_hits >= 1:
            if candidate_frame_hits <= candidate_loanword_hits:
                return True

        # 3. High density of known loanwords / cross-lingual fillers without
        # genuine candidate-language grammatical framing.
        total_loanword_hits = candidate_loanword_hits + shared_loanword_hits
        loanword_ratio = total_loanword_hits / len(tokens)
        if loanword_ratio >= self.loanword_ratio_threshold and candidate_frame_hits == 0:
            return True

        # Also guard short 2-token utterances made strictly of loanwords/fillers
        # (e.g. "tamam okay", "password reset", "router wifi").
        if len(tokens) <= 3 and all(t in self._all_loanwords for t in tokens):
            return True

        return False

    def _apply_temporal_decay(self, timestamp_ms: Optional[int]) -> bool:
        """Decay stale candidate evidence when long pauses occur between turns."""
        if timestamp_ms is None:
            return False
        decayed = False
        if self._last_turn_timestamp_ms is not None and timestamp_ms > self._last_turn_timestamp_ms:
            elapsed_ms = timestamp_ms - self._last_turn_timestamp_ms
            if self._candidate_language is not None and elapsed_ms > 0:
                factor = 0.5 ** (elapsed_ms / self.decay_half_life_ms)
                self._decayed_confidence *= factor
                if factor < 0.85:
                    self._temporal_decays += 1
                    decayed = True
                if self._decayed_confidence < self.confidence_threshold * self.decay_factor:
                    self._candidate_language = None
                    self._consecutive_count = 0
                    self._decayed_confidence = 0.0
        self._last_turn_timestamp_ms = timestamp_ms
        return decayed

    def _decay_candidate_streak(self) -> None:
        """Apply confidence decay to any pending candidate streak."""
        if self._candidate_language is None:
            return
        self._decayed_confidence *= self.decay_factor
        self._consecutive_count = max(0, self._consecutive_count - 1)
        if (
            self._consecutive_count == 0
            or self._decayed_confidence < self.confidence_threshold * self.decay_factor
        ):
            self._candidate_language = None
            self._consecutive_count = 0
            self._decayed_confidence = 0.0

    def process(self, turn: TurnInput) -> RoutingDecision:
        """Process a ``TurnInput`` dataclass instance."""
        return self.process_turn(
            detected_language=turn.detected_language,
            confidence=turn.confidence,
            transcript=turn.transcript,
            timestamp_ms=turn.timestamp_ms,
        )

    def process_turn(
        self,
        detected_language: LanguageCode | str,
        confidence: float,
        transcript: str = "",
        timestamp_ms: Optional[int] = None,
    ) -> RoutingDecision:
        """Evaluate one caller turn and return a logged ``RoutingDecision``."""
        t0_ns = time.perf_counter_ns()
        previous_language = self._active_language
        turn_index = len(self._history) + 1

        # Clamp/validate confidence defensively.
        conf = max(0.0, min(1.0, float(confidence)))

        # Gracefully retain active language on unknown LID tags.
        try:
            detected_code = coerce_language(detected_language)
        except ValueError:
            self._apply_temporal_decay(timestamp_ms)
            self._decay_candidate_streak()
            self._low_confidence_suppressions += 1
            latency_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            decision = RoutingDecision(
                turn_index=turn_index,
                timestamp_ms=timestamp_ms,
                detected_language=self._active_language,
                confidence=conf,
                active_language=self._active_language,
                previous_language=previous_language,
                switched=False,
                reason="unsupported_language_retained_active",
                candidate_language=self._candidate_language,
                consecutive_count=self._consecutive_count,
                decayed_confidence=round(self._decayed_confidence, 4),
                loanword_suppressed=False,
                low_confidence_decayed=True,
                decision_latency_ms=latency_ms,
                switch_overhead_ms=0.0,
                active_profile=self.active_profile,
            )
            self._history.append(decision)
            return decision

        temporal_decayed = self._apply_temporal_decay(timestamp_ms)

        switched = False
        loanword_suppressed = False
        low_confidence_decayed = temporal_decayed
        switch_overhead_ms = 0.0
        reason = "active_confirmed"

        tokens = _tokenize(transcript)
        is_empty_utterance = bool(transcript != "" and len(tokens) == 0)

        if is_empty_utterance:
            self._decay_candidate_streak()
            low_confidence_decayed = True
            self._low_confidence_suppressions += 1
            reason = "empty_transcript_decay"
        elif detected_code == self._active_language:
            if conf >= self.confidence_threshold:
                self._candidate_language = None
                self._consecutive_count = 0
                self._decayed_confidence = 0.0
                reason = "active_confirmed"
            else:
                self._decay_candidate_streak()
                low_confidence_decayed = True
                reason = "active_low_confidence"
        else:
            # Candidate switch evaluation.
            if self.is_code_switched_loanword(transcript, detected_code):
                loanword_suppressed = True
                self._loanword_suppressions += 1
                self._decay_candidate_streak()
                reason = "loanword_suppressed"
            elif conf < self.confidence_threshold:
                self._low_confidence_suppressions += 1
                self._decay_candidate_streak()
                low_confidence_decayed = True
                reason = "low_confidence_decay"
            else:
                if self._candidate_language == detected_code:
                    self._consecutive_count += 1
                    self._decayed_confidence = max(
                        conf,
                        0.5 * self._decayed_confidence + 0.5 * conf,
                    )
                else:
                    self._candidate_language = detected_code
                    self._consecutive_count = 1
                    self._decayed_confidence = conf

                if self._consecutive_count >= self.required_consecutive_turns:
                    self._active_language = detected_code
                    self._candidate_language = None
                    self._consecutive_count = 0
                    self._decayed_confidence = 0.0
                    switched = True
                    switch_overhead_ms = LANGUAGE_PROFILES[detected_code].profile_swap_overhead_ms
                    reason = "hysteresis_switch_confirmed"
                else:
                    reason = (
                        f"candidate_pending_{self._consecutive_count}"
                        f"_of_{self.required_consecutive_turns}"
                    )

        latency_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
        decision = RoutingDecision(
            turn_index=turn_index,
            timestamp_ms=timestamp_ms,
            detected_language=detected_code,
            confidence=conf,
            active_language=self._active_language,
            previous_language=previous_language,
            switched=switched,
            reason=reason,
            candidate_language=self._candidate_language,
            consecutive_count=self._consecutive_count,
            decayed_confidence=round(self._decayed_confidence, 4),
            loanword_suppressed=loanword_suppressed,
            low_confidence_decayed=low_confidence_decayed,
            decision_latency_ms=latency_ms,
            switch_overhead_ms=switch_overhead_ms,
            active_profile=self.active_profile,
        )
        self._history.append(decision)
        return decision

    def get_metrics(self) -> RouterMetrics:
        """Compute summary routing & latency metrics over all recorded turns."""
        latencies = [d.decision_latency_ms for d in self._history]
        mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
        return RouterMetrics(
            total_turns=len(self._history),
            total_switches=sum(1 for d in self._history if d.switched),
            loanword_suppressions=self._loanword_suppressions,
            low_confidence_suppressions=self._low_confidence_suppressions,
            temporal_decays=self._temporal_decays,
            decision_latency_p50_ms=_percentile(latencies, 50.0),
            decision_latency_p95_ms=_percentile(latencies, 95.0),
            decision_latency_mean_ms=mean_lat,
            total_switch_overhead_ms=sum(d.switch_overhead_ms for d in self._history),
            final_language=self._active_language,
        )


class NaiveSingleTurnRouter:
    """Baseline single-turn LID router without hysteresis or loanword guard.

    Immediately switches STT/TTS language profile whenever a single turn's
    detected language differs from the active language with confidence >=
    ``min_confidence`` (default 0.55).
    """

    def __init__(
        self,
        initial_language: LanguageCode | str = LanguageCode.EN,
        min_confidence: float = 0.55,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be within [0.0, 1.0].")
        self.initial_language = coerce_language(initial_language)
        self.min_confidence = float(min_confidence)
        self._active_language = self.initial_language
        self._history: list[RoutingDecision] = []

    @property
    def active_language(self) -> LanguageCode:
        return self._active_language

    @property
    def history(self) -> tuple[RoutingDecision, ...]:
        return tuple(self._history)

    def reset(self, initial_language: Optional[LanguageCode | str] = None) -> None:
        if initial_language is not None:
            self.initial_language = coerce_language(initial_language)
        self._active_language = self.initial_language
        self._history.clear()

    def process_turn(
        self,
        detected_language: LanguageCode | str,
        confidence: float,
        transcript: str = "",
        timestamp_ms: Optional[int] = None,
    ) -> RoutingDecision:
        t0_ns = time.perf_counter_ns()
        previous_language = self._active_language
        turn_index = len(self._history) + 1
        conf = max(0.0, min(1.0, float(confidence)))

        try:
            detected_code = coerce_language(detected_language)
        except ValueError:
            detected_code = self._active_language

        switched = False
        switch_overhead_ms = 0.0
        reason = "active_confirmed"

        if detected_code != self._active_language and conf >= self.min_confidence:
            self._active_language = detected_code
            switched = True
            switch_overhead_ms = LANGUAGE_PROFILES[detected_code].profile_swap_overhead_ms
            reason = "naive_immediate_switch"
        elif detected_code != self._active_language:
            reason = "below_min_confidence"

        latency_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
        decision = RoutingDecision(
            turn_index=turn_index,
            timestamp_ms=timestamp_ms,
            detected_language=detected_code,
            confidence=conf,
            active_language=self._active_language,
            previous_language=previous_language,
            switched=switched,
            reason=reason,
            candidate_language=None,
            consecutive_count=0,
            decayed_confidence=0.0,
            loanword_suppressed=False,
            low_confidence_decayed=False,
            decision_latency_ms=latency_ms,
            switch_overhead_ms=switch_overhead_ms,
            active_profile=LANGUAGE_PROFILES[self._active_language],
        )
        self._history.append(decision)
        return decision

    def get_metrics(self) -> RouterMetrics:
        latencies = [d.decision_latency_ms for d in self._history]
        mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
        return RouterMetrics(
            total_turns=len(self._history),
            total_switches=sum(1 for d in self._history if d.switched),
            loanword_suppressions=0,
            low_confidence_suppressions=0,
            temporal_decays=0,
            decision_latency_p50_ms=_percentile(latencies, 50.0),
            decision_latency_p95_ms=_percentile(latencies, 95.0),
            decision_latency_mean_ms=mean_lat,
            total_switch_overhead_ms=sum(d.switch_overhead_ms for d in self._history),
            final_language=self._active_language,
        )
