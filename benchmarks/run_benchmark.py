"""Comparative benchmark: Naive single-turn LID switching vs. 2-turn hysteresis.

Evaluates 30 synthetic bilingual and trilingual (EN/TR/AR) customer-service
call transcripts, measuring false-switch reduction, true-switch recall,
router decision latency (p50/p95 ms), and STT/TTS profile-swap overhead.

Run directly:
    python3 benchmarks/run_benchmark.py
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from typing import Iterable, Sequence

# Ensure repository root is importable when invoked as `python3 benchmarks/run_benchmark.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.hysteresis_router import (  # noqa: E402
    LanguageCode,
    LanguageHysteresisRouter,
    NaiveSingleTurnRouter,
)
from src.voice_eval_harness import (  # noqa: E402
    EvalConfig,
    TranscriptEvent,
    score_voice_episode,
)


@dataclass(frozen=True, slots=True)
class SyntheticTurn:
    """Single caller turn inside a benchmark call transcript."""

    turn_index: int
    timestamp_ms: int
    transcript: str
    detected_language: str
    confidence: float
    expected_language: str
    agent_response: str
    agent_latency_ms: int = 340
    barge_in_yield_ms: int | None = None


@dataclass(frozen=True, slots=True)
class SyntheticCall:
    """Complete synthetic bilingual/trilingual customer-service call."""

    call_id: str
    scenario: str
    initial_language: str
    turns: tuple[SyntheticTurn, ...]
    expected_switches: tuple[tuple[int, str], ...]  # (segment_start_turn, target_lang)
    required_keywords: tuple[str, ...]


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


def generate_synthetic_calls() -> list[SyntheticCall]:
    """Build 30 deterministic bilingual/trilingual customer-service call scripts."""
    calls: list[SyntheticCall] = []

    # ------------------------------------------------------------------
    # Scenario A (Calls 01-05): Turkish calls with English tech loanwords
    # ------------------------------------------------------------------
    tr_loanword_scripts = [
        [
            ("Merhaba, internet bankacılığı şifremi sıfırlamak istiyorum.", "tr", 0.93),
            ("Telefondan login yapamıyorum, password reset ekranı hata veriyor.", "en", 0.87),
            ("Evet, yeni şifre için SMS ile OTP kodu gelmedi.", "en", 0.84),
            ("Tamam, mobil uygulamayı yeniden başlattım ama aynı sorun devam ediyor.", "tr", 0.91),
            ("Müşteri numaramı ve IBAN bilgimi paylaşabilirim.", "en", 0.82),
            ("Şu an sistemde error mesajı görünüyor, kontrol eder misiniz?", "en", 0.85),
            ("Alo, sesim geliyor mu?", "ar", 0.61),
            ("Harika, yeni şifre bağlantısı geldi, çok teşekkürler.", "tr", 0.94),
        ],
        [
            ("İyi günler, evdeki modem ve router bağlantısı sürekli kopuyor.", "tr", 0.92),
            ("WiFi sinyali var ama internet offline görünüyor.", "en", 0.88),
            ("Modemi restart yaptım fakat ışık hala kırmızı yanıyor.", "en", 0.86),
            ("Arıza kaydı için ticket açabilir miyiz?", "en", 0.83),
            ("Adres bilgim sistemde kayıtlı, doğrulayabilirsiniz.", "tr", 0.90),
            ("Teknik ekip için uygun saat yarın sabah.", "tr", 0.91),
            ("Tamam, SMS bildirimini bekliyorum.", "tr", 0.89),
            ("Teşekkür ederim, iyi çalışmalar.", "tr", 0.95),
        ],
        [
            ("Merhaba, kredi kartı limit artış talebim hakkında aradım.", "tr", 0.94),
            ("Mobil app üzerinden limit update yapamadım.", "en", 0.85),
            ("Kartımın son dört hanesi ile verify edebiliriz.", "en", 0.83),
            ("Önceki faturamın payment onayını da göremiyorum.", "en", 0.84),
            ("Evet, gelir belgem güncel durumda.", "tr", 0.92),
            ("E-posta ile invoice kopyası alabilir miyim?", "en", 0.81),
            ("Yani yarın aktif olur mu yeni limit?", "tr", 0.89),
            ("Çok sağ olun, görüşmek üzere.", "tr", 0.93),
        ],
        [
            ("Selamlar, yurt dışı roaming paketi hakkında bilgi alacaktım.", "tr", 0.91),
            ("Mevcut package içinde kaç GB internet var?", "en", 0.86),
            ("SIM kart ayarlarında özel bir profile yüklemem gerekir mi?", "en", 0.84),
            ("Otomatik upgrade olmasın lütfen, sadece haftalık plan istiyorum.", "en", 0.85),
            ("Ücretlendirme faturama mı yansıyacak?", "tr", 0.92),
            ("Tamam, onaylıyorum.", "en", 0.79),
            ("SMS onayı geldi, kontrol ettim.", "tr", 0.91),
            ("Yardımınız için teşekkürler.", "tr", 0.94),
        ],
        [
            ("Merhaba, kurumsal hesabımız için fatura iptali talep ediyorum.", "tr", 0.93),
            ("Yanlış kesilen order için refund süreci nasıl işliyor?", "en", 0.87),
            ("Muhasebe birimine billing link göndermeniz mümkün mü?", "en", 0.85),
            ("Kullanıcı username bilgisini güncelledik ama mail düşmedi.", "en", 0.82),
            ("Pardon, bir saniye hatta kalabilir misiniz?", "ar", 0.62),
            ("Evet buradayım, referans numarasını not aldım.", "tr", 0.92),
            ("İade üç iş günü içinde hesaba geçer değil mi?", "tr", 0.91),
            ("Çok teşekkürler, iyi günler.", "tr", 0.95),
        ],
    ]
    for i, script in enumerate(tr_loanword_scripts, start=1):
        turns = tuple(
            SyntheticTurn(
                turn_index=idx + 1,
                timestamp_ms=idx * 4200,
                transcript=text,
                detected_language=det_lang,
                confidence=conf,
                expected_language="tr",
                agent_response=(
                    "Talebinizi doğruladım, güvenlik kontrolü tamamlandı."
                    if idx == len(script) - 1
                    else "Anladım, hemen kontrol ediyorum."
                ),
                agent_latency_ms=310 + (idx % 3) * 45,
                barge_in_yield_ms=210 if idx == 3 else None,
            )
            for idx, (text, det_lang, conf) in enumerate(script)
        )
        calls.append(
            SyntheticCall(
                call_id=f"call_{i:02d}",
                scenario="tr_with_en_loanwords",
                initial_language="tr",
                turns=turns,
                expected_switches=(),
                required_keywords=("doğruladım", "güvenlik"),
            )
        )

    # ------------------------------------------------------------------
    # Scenario B (Calls 06-10): Arabic calls with EN/TR loanwords
    # ------------------------------------------------------------------
    ar_loanword_scripts = [
        [
            ("السلام عليكم، أريد إعادة تعيين كلمة المرور لحسابي.", "ar", 0.93),
            ("عندما أضغط login يظهر خطأ في password.", "en", 0.86),
            ("لم يصلني رمز OTP على هاتفي حتى الآن.", "en", 0.84),
            ("تمام، سأنتظر دقيقة واحدة.", "tr", 0.81),
            ("هل يمكنك إرسال link التفعيل عبر البريد الإلكتروني؟", "en", 0.83),
            ("نعم، هذا هو نفس البريد المسجل في النظام.", "ar", 0.91),
            ("ممتاز، وصل الرمز الآن وتم الدخول بنجاح.", "ar", 0.94),
            ("شكراً جزيلاً على المساعدة.", "ar", 0.95),
        ],
        [
            ("مرحبا، عندي مشكلة في جهاز router الإنترنت المنزلي.", "ar", 0.92),
            ("إشارة WiFi ضعيفة جداً والشبكة offline.", "en", 0.88),
            ("قمت بعمل restart للجهاز مرتين بدون فائدة.", "en", 0.85),
            ("هل يمكن فتح ticket للصيانة الفنية غداً؟", "en", 0.84),
            ("نعم العنوان المسجل في الفاتورة صحيح.", "ar", 0.91),
            ("تمام، هل هناك أي رسوم إضافية؟", "tr", 0.79),
            ("جيد جداً، سأكون متواجداً في الفترة الصباحية.", "ar", 0.93),
            ("شكراً لك، مع السلامة.", "ar", 0.95),
        ],
        [
            ("أهلاً، أرغب في إلغاء باقة التجوال الدولي على رقمي.", "ar", 0.93),
            ("لا أحتاج roaming حالياً وأريد cancel للاشتراك.", "en", 0.87),
            ("هل سيتم تطبيق refund على الفاتورة القادمة؟", "en", 0.84),
            ("شريحة SIM تعمل بشكل طبيعي داخل الدولة.", "en", 0.82),
            ("ايوه، أؤكد رغبتي في الإلغاء.", "ar", 0.90),
            ("ألو، الصوت تقطع لحظة، هل تسمعني؟", "tr", 0.64),
            ("نعم وصلتني رسالة التأكيد على الجوال.", "ar", 0.92),
            ("ممتاز، شكراً لخدمتكم.", "ar", 0.94),
        ],
        [
            ("مرحبا، أحتاج مساعدة بخصوص الفاتورة الشهرية.", "ar", 0.91),
            ("تظهر قيمة إضافية في قسم billing داخل mobile app.", "en", 0.86),
            ("هل يمكنك التحقق من آخر payment تم خصمه؟", "en", 0.85),
            ("رقم البطاقة ينتهي بأربعة أرقام معروفة، لا أحتاج limit جديد.", "en", 0.81),
            ("تمام، فهمت سبب الرسوم الإضافية.", "tr", 0.80),
            ("أرجو إرسال نسخة invoice PDF إلى بريدي.", "en", 0.83),
            ("نعم وصلت النسخة الآن.", "ar", 0.92),
            ("شكراً جزيلاً، يوم سعيد.", "ar", 0.95),
        ],
        [
            ("السلام عليكم، حسابي البنكي متوقف مؤقتاً.", "ar", 0.94),
            ("حاولت الدخول من mobile banking وظهر error.", "en", 0.87),
            ("يبدو أن token الأمان يحتاج update.", "en", 0.85),
            ("هل أتواصل مع support الفني أم تحلونه الآن؟", "en", 0.83),
            ("نعم، تاريخ ميلادي ورقم الهوية جاهزان للتحقق.", "ar", 0.91),
            ("طيب، انتهيت من التحقق.", "ar", 0.89),
            ("تم تفعيل الحساب بنجاح، جربت الدخول الآن.", "ar", 0.93),
            ("بارك الله فيكم، شكراً.", "ar", 0.95),
        ],
    ]
    for i, script in enumerate(ar_loanword_scripts, start=6):
        turns = tuple(
            SyntheticTurn(
                turn_index=idx + 1,
                timestamp_ms=idx * 4300,
                transcript=text,
                detected_language=det_lang,
                confidence=conf,
                expected_language="ar",
                agent_response=(
                    "تم التحقق من الحساب وإرسال التأكيد."
                    if idx == len(script) - 1
                    else "بكل سرور، جاري مراجعة الطلب الآن."
                ),
                agent_latency_ms=330 + (idx % 3) * 40,
                barge_in_yield_ms=240 if idx == 4 else None,
            )
            for idx, (text, det_lang, conf) in enumerate(script)
        )
        calls.append(
            SyntheticCall(
                call_id=f"call_{i:02d}",
                scenario="ar_with_en_tr_loanwords",
                initial_language="ar",
                turns=turns,
                expected_switches=(),
                required_keywords=("التحقق", "التأكيد"),
            )
        )

    # ------------------------------------------------------------------
    # Scenario C (Calls 11-15): English calls with TR/AR interjections
    # ------------------------------------------------------------------
    en_interjection_scripts = [
        [
            ("Merhaba, I would like to check my monthly fiber invoice.", "tr", 0.83),
            ("Yes, my account number ends in four eight two one.", "en", 0.94),
            ("There is an extra roaming charge I did not authorize.", "en", 0.92),
            ("Tamam, please go ahead and waive that fee.", "tr", 0.86),
            ("Could you send the updated PDF statement to my email?", "en", 0.93),
            ("Inshallah it reflects before Friday's autopay.", "ar", 0.84),
            ("I see the credit pending in the portal now.", "en", 0.95),
            ("Shukran, have a great rest of your day.", "ar", 0.82),
        ],
        [
            ("Ahlan, good morning, I need help resetting my router.", "ar", 0.85),
            ("The broadband light has been blinking amber since midnight.", "en", 0.93),
            ("Yes, I already unplugged the power cable for thirty seconds.", "en", 0.94),
            ("Yalla, let us run a remote line diagnostic right now.", "ar", 0.83),
            ("Okay, it looks like the port needs a refresh from your side.", "en", 0.92),
            ("Alo, can you still hear me clearly?", "tr", 0.63),
            ("Perfect, the connection is back online at full speed.", "en", 0.94),
            ("Thanks so much for your help today.", "en", 0.96),
        ],
        [
            ("Hello, I want to dispute a duplicate charge on my card.", "en", 0.94),
            ("The merchant billed me twice yesterday afternoon.", "en", 0.93),
            ("Evet, the transaction amount was forty two dollars.", "tr", 0.84),
            ("Please block only the duplicate settlement if possible.", "en", 0.92),
            ("I do not want to cancel my primary debit card.", "en", 0.95),
            ("Khalas, that covers everything I needed to confirm.", "ar", 0.85),
            ("Will I receive an email confirmation with the case ID?", "en", 0.93),
            ("Wonderful, thank you very much.", "en", 0.95),
        ],
        [
            ("Hi there, I am calling to upgrade my mobile data plan.", "en", 0.95),
            ("Currently I have twenty gigabytes and need unlimited.", "en", 0.93),
            ("Marhaba, sorry my toddler was shouting in the background.", "ar", 0.81),
            ("Does the unlimited tier include international roaming?", "en", 0.94),
            ("Tamam, ten days of EU roaming included sounds great.", "tr", 0.84),
            ("Please keep my current billing cycle date unchanged.", "en", 0.92),
            ("I just approved the change in the mobile app.", "en", 0.94),
            ("Tesekkurler, goodbye.", "tr", 0.85),
        ],
        [
            ("Good afternoon, my SIM card stopped registering on the network.", "en", 0.94),
            ("No bars at all since I landed in London this morning.", "en", 0.93),
            ("Wallah, I already toggled airplane mode three times.", "ar", 0.82),
            ("Can you reprovision my eSIM profile over the air?", "en", 0.94),
            ("Pardon, hold on while I check the settings screen.", "tr", 0.80),
            ("Yes, I see the carrier update prompt now and clicked install.", "en", 0.93),
            ("Signal bars just came back at 5G.", "en", 0.95),
            ("Awesome, thank you for resolving that quickly.", "en", 0.96),
        ],
    ]
    for i, script in enumerate(en_interjection_scripts, start=11):
        turns = tuple(
            SyntheticTurn(
                turn_index=idx + 1,
                timestamp_ms=idx * 4000,
                transcript=text,
                detected_language=det_lang,
                confidence=conf,
                expected_language="en",
                agent_response=(
                    "Your account update is verified and confirmation has been sent."
                    if idx == len(script) - 1
                    else "Certainly, checking your account details right now."
                ),
                agent_latency_ms=295 + (idx % 4) * 40,
                barge_in_yield_ms=190 if idx == 2 else None,
            )
            for idx, (text, det_lang, conf) in enumerate(script)
        )
        calls.append(
            SyntheticCall(
                call_id=f"call_{i:02d}",
                scenario="en_with_tr_ar_interjections",
                initial_language="en",
                turns=turns,
                expected_switches=(),
                required_keywords=("verified", "confirmation"),
            )
        )

    # ------------------------------------------------------------------
    # Scenario D (Calls 16-20): Genuine mid-call switch (TR->EN / AR->EN)
    # ------------------------------------------------------------------
    bilingual_switch_specs = [
        # (call_idx, init_lang, target_lang, turns_list)
        (
            16,
            "tr",
            "en",
            [
                ("Merhaba, kurumsal hesabımla ilgili aradım.", "tr", 0.93, "tr"),
                ("Mobil login ve password sıfırlama yapamıyorum.", "en", 0.86, "tr"),  # loanword trap
                ("İki dakika önce SMS kodu gelmedi.", "tr", 0.91, "tr"),
                ("Actually, could we continue this call in English please?", "en", 0.92, "en"),
                ("I am sharing my screen with our London finance manager right now.", "en", 0.94, "en"),
                ("Please reset the administrator credentials and send the link.", "en", 0.93, "en"),
                ("Tamam, I see the confirmation email in my inbox.", "tr", 0.83, "en"),  # post-switch filler
                ("Thank you, everything is working cleanly now.", "en", 0.95, "en"),
            ],
        ),
        (
            17,
            "tr",
            "en",
            [
                ("İyi günler, faturamda yüksek bir tutar görünüyor.", "tr", 0.92, "tr"),
                ("Yurt dışı roaming package tanımlıydı ama yine ücret yazılmış.", "en", 0.85, "tr"),
                ("Müşteri numaramı söyleyeyim hemen.", "tr", 0.90, "tr"),
                ("Let us switch to English so my colleague can listen in.", "en", 0.91, "en"),
                ("Can you itemize the roaming charges from October twelfth?", "en", 0.94, "en"),
                ("Yes, please issue a credit adjustment for the overcharge.", "en", 0.93, "en"),
                ("We received the updated invoice notification.", "en", 0.94, "en"),
                ("Thanks for handling this promptly.", "en", 0.95, "en"),
            ],
        ),
        (
            18,
            "tr",
            "en",
            [
                ("Selamlar, fiber modem bağlantım sabah kesildi.", "tr", 0.91, "tr"),
                ("Router üzerinde error ışığı yanıyor, wifi offline.", "en", 0.87, "tr"),
                ("Tekrar kontrol ettim hala bağlanmıyor.", "tr", 0.92, "tr"),
                ("I prefer to explain the network topology in English now.", "en", 0.90, "en"),
                ("We have a static IP block routed behind a custom firewall.", "en", 0.94, "en"),
                ("Could you verify whether BGP peering dropped on your edge?", "en", 0.92, "en"),
                ("Inshallah the technician can inspect it before noon.", "ar", 0.80, "en"),
                ("Great, we will wait for the ticket update.", "en", 0.95, "en"),
            ],
        ),
        (
            19,
            "ar",
            "en",
            [
                ("مرحبا، لدي استفسار عن التحويل الدولي.", "ar", 0.93, "ar"),
                ("ظهرت رسالة error عند إدخال رقم IBAN.", "en", 0.86, "ar"),
                ("المبلغ لم يُخصم من الرصيد بعد.", "ar", 0.91, "ar"),
                ("Actually, let us switch to English to speed this up.", "en", 0.92, "en"),
                ("The beneficiary bank is in Frankfurt and uses SEPA instant.", "en", 0.94, "en"),
                ("Could you check whether the compliance hold cleared?", "en", 0.93, "en"),
                ("Shukran, I see the reference number on my screen.", "ar", 0.83, "en"),
                ("Thank you very much for confirming.", "en", 0.95, "en"),
            ],
        ),
        (
            20,
            "ar",
            "en",
            [
                ("السلام عليكم، أحتاج تفعيل باقة الأعمال.", "ar", 0.94, "ar"),
                ("حاولت من mobile app لكن زر upgrade لا يعمل.", "en", 0.85, "ar"),
                ("الخط باسم الشركة منذ عامين.", "ar", 0.90, "ar"),
                ("Please continue in English, I need to read the contract ID.", "en", 0.91, "en"),
                ("Our enterprise agreement number is nine zero four seven.", "en", 0.94, "en"),
                ("We need twenty additional eSIM seats provisioned today.", "en", 0.93, "en"),
                ("Yes, please email the signed addendum to billing.", "en", 0.95, "en"),
                ("Appreciate your assistance, goodbye.", "en", 0.96, "en"),
            ],
        ),
    ]
    for call_idx, init_lang, target_lang, raw_turns in bilingual_switch_specs:
        turns = tuple(
            SyntheticTurn(
                turn_index=idx + 1,
                timestamp_ms=idx * 4100,
                transcript=text,
                detected_language=det_lang,
                confidence=conf,
                expected_language=exp_lang,
                agent_response=(
                    "Confirmed, your verification and ticket reference are updated."
                    if idx == len(raw_turns) - 1
                    else "Understood, processing your request."
                ),
                agent_latency_ms=320 + (idx % 3) * 35,
                barge_in_yield_ms=260 if idx == 4 else None,
            )
            for idx, (text, det_lang, conf, exp_lang) in enumerate(raw_turns)
        )
        calls.append(
            SyntheticCall(
                call_id=f"call_{call_idx:02d}",
                scenario=f"genuine_switch_{init_lang}_to_{target_lang}",
                initial_language=init_lang,
                turns=turns,
                expected_switches=((4, target_lang),),
                required_keywords=("Confirmed", "reference"),
            )
        )

    # ------------------------------------------------------------------
    # Scenario E (Calls 21-25): Trilingual escalation (EN -> TR -> AR)
    # ------------------------------------------------------------------
    trilingual_scripts = [
        [
            ("Hello, I am calling about our regional office telecom bill.", "en", 0.94, "en"),
            ("Tamam, let me pull up the Istanbul branch ID first.", "tr", 0.83, "en"),  # filler trap
            ("Here is the account code: TR nine nine four one.", "en", 0.93, "en"),
            ("Şimdi Türkçe devam edebiliriz, şube müdürümüz hatta.", "tr", 0.91, "tr"),
            ("İstanbul faturasında vergi kalemi iki kez hesaplanmış görünüyor.", "tr", 0.94, "tr"),
            ("Lütfen bu hatayı düzeltip yeni fatura düzenleyin.", "tr", 0.92, "tr"),
            ("Sorry, bad echo on the line.", "en", 0.64, "tr"),  # low-confidence noise
            ("الآن سينضم زميلنا من مكتب الرياض لمتابعة الدفع.", "ar", 0.91, "ar"),
            ("هل يمكن إرسال الفاتورة المعدلة إلى البريد المالي فوراً؟", "ar", 0.94, "ar"),
            ("شكراً جزيلاً لكم على سرعة الاستجابة.", "ar", 0.95, "ar"),
        ],
        [
            ("Hi, I need support with a multi-country logistics shipment.", "en", 0.93, "en"),
            ("Inshallah the customs manifest synced overnight.", "ar", 0.82, "en"),
            ("Can you verify the tracking number in your portal?", "en", 0.94, "en"),
            ("Merhaba, gümrük ekibimiz Türkçe bilgi rica ediyor.", "tr", 0.90, "tr"),
            ("İhracat beyannamesi sistemde onaylı mı şu anda?", "tr", 0.93, "tr"),
            ("Depo çıkış saatini teyit edebilir misiniz lütfen?", "tr", 0.92, "tr"),
            ("Router wifi uyarısı değil, sadece ses yankılandı.", "en", 0.82, "tr"),  # loanword trap
            ("من فضلك نكمل بالعربية مع مسؤول المستودع.", "ar", 0.91, "ar"),
            ("نحتاج تأكيد وصول الشاحنة إلى الميناء قبل المساء.", "ar", 0.94, "ar"),
            ("ممتاز، تم استلام التحديث بنجاح.", "ar", 0.95, "ar"),
        ],
        [
            ("Good morning, we have an enterprise SSO outage.", "en", 0.94, "en"),
            ("Password reset links are timing out for three teams.", "en", 0.92, "en"),
            ("Yalla, let us check the identity provider status page.", "ar", 0.81, "en"),
            ("Türkçe anlatayım, Ankara ekibi şu an giriş yapamıyor.", "tr", 0.91, "tr"),
            ("Kullanıcıların tamamında iki faktörlü doğrulama takılıyor.", "tr", 0.93, "tr"),
            ("Sertifika süresini uzatmamız gerekiyor olabilir mi?", "tr", 0.92, "tr"),
            ("Ok, ticket numarasını aldım.", "en", 0.79, "tr"),
            ("أهلاً، أريد التحقق بالعربية من جاهزية الخادم الاحتياطي.", "ar", 0.90, "ar"),
            ("هل عاد تسجيل الدخول للعمل في جميع المناطق الآن؟", "ar", 0.94, "ar"),
            ("الحمد لله، شكراً جزيلاً على الحل السريع.", "ar", 0.95, "ar"),
        ],
        [
            ("Hello, I want to transfer ownership of our cloud workspace.", "en", 0.95, "en"),
            ("Pardon, one second while I check the admin email.", "tr", 0.80, "en"),
            ("The billing contact needs to move to our Ankara entity.", "en", 0.93, "en"),
            ("Buradan itibaren Türkçe devam edelim lütfen.", "tr", 0.91, "tr"),
            ("Yeni fatura unvanını sistem üzerinden paylaşacağım.", "tr", 0.94, "tr"),
            ("Vergi numaramızı da sözleşmeye eklemeniz gerekiyor.", "tr", 0.92, "tr"),
            ("Please check error.", "en", 0.62, "tr"),
            ("الآن سنؤكد الموافقة النهائية باللغة العربية مع المدير.", "ar", 0.91, "ar"),
            ("أؤكد نقل الملكية والموافقة على الشروط الجديدة.", "ar", 0.94, "ar"),
            ("شكراً لكم، ننتظر رسالة التفعيل.", "ar", 0.95, "ar"),
        ],
        [
            ("Hi support, our payment gateway webhook is returning 502.", "en", 0.94, "en"),
            ("Shukran for picking up so quickly.", "ar", 0.81, "en"),
            ("We tested from two regions and both failed TLS handshake.", "en", 0.93, "en"),
            ("Türkçe devam edelim, ödeme ekibi burada bekliyor.", "tr", 0.92, "tr"),
            ("Canlı ortamdaki müşteriler şu an kartla ödeme yapamıyor.", "tr", 0.94, "tr"),
            ("Acil olarak yedek sunucu yönlendirmesi açabilir misiniz?", "tr", 0.93, "tr"),
            ("Tamam.", "tr", 0.90, "tr"),
            ("نعم، من فضلك أكد بالعربية لفريقنا في دبي أن الخدمة عادت.", "ar", 0.91, "ar"),
            ("الطلبات الجديدة تمر الآن بدون أي أخطاء.", "ar", 0.95, "ar"),
            ("شكراً جزيلاً على الدعم الممتاز.", "ar", 0.96, "ar"),
        ],
    ]
    for idx_offset, raw_turns in enumerate(trilingual_scripts):
        call_idx = 21 + idx_offset
        turns = tuple(
            SyntheticTurn(
                turn_index=idx + 1,
                timestamp_ms=idx * 4400,
                transcript=text,
                detected_language=det_lang,
                confidence=conf,
                expected_language=exp_lang,
                agent_response=(
                    "Escalation resolved and verification summary logged."
                    if idx == len(raw_turns) - 1
                    else "Acknowledged, coordinating across regions now."
                ),
                agent_latency_ms=350 + (idx % 3) * 45,
                barge_in_yield_ms=280 if idx == 5 else None,
            )
            for idx, (text, det_lang, conf, exp_lang) in enumerate(raw_turns)
        )
        calls.append(
            SyntheticCall(
                call_id=f"call_{call_idx:02d}",
                scenario="trilingual_escalation_en_tr_ar",
                initial_language="en",
                turns=turns,
                expected_switches=((4, "tr"), (8, "ar")),
                required_keywords=("resolved", "verification"),
            )
        )

    # ------------------------------------------------------------------
    # Scenario F (Calls 26-30): Temporal decay + transient acoustic spikes
    # ------------------------------------------------------------------
    decay_scripts = [
        ("en", "tr", "Bu hatayla ilgili kontrol istiyorum ama biraz bekleyin.", "en"),
        ("tr", "en", "I want to verify my card settings quickly.", "tr"),
        ("ar", "en", "Could you check my billing statement right away?", "ar"),
        ("en", "ar", "أريد معرفة رصيد الباقة الحالية من فضلك.", "en"),
        ("tr", "ar", "فقط أريد التأكد من رقم الحساب الخاص بي.", "tr"),
    ]
    for offset, (init_lang, spike_lang, spike_text, alt_lang) in enumerate(decay_scripts):
        call_idx = 26 + offset
        base_utterances = {
            "en": [
                "Hello, I need help updating my security questions.",
                "Yes, I have my account number ready.",
                "Sorry, background noise in the cafe for a moment.",
                "Let me read the verification digits again.",
                "Can you confirm the update saved on my profile?",
                "Great, thank you very much.",
            ],
            "tr": [
                "Merhaba, güvenlik sorularımı güncellemek istiyorum.",
                "Evet, hesap numaram yanımda hazır.",
                "Kusura bakmayın, dışarıda biraz gürültü vardı.",
                "Doğrulama kodunu tekrar paylaşabilirim.",
                "Güncellemenin kaydedildiğini teyit eder misiniz?",
                "Çok teşekkürler, iyi günler.",
            ],
            "ar": [
                "مرحبا، أريد تحديث أسئلة الأمان لحسابي.",
                "نعم، رقم الحساب جاهز معي الآن.",
                "عذراً، كان هناك بعض الضوضاء في الخلفية.",
                "دعني أقرأ أرقام التحقق مرة أخرى.",
                "هل يمكنك تأكيد حفظ التحديث في ملفي؟",
                "شكراً جزيلاً لك.",
            ],
        }[init_lang]

        # Construct 8 turns with a single isolated spike, a 25s temporal gap (decay),
        # and a low-confidence transient burst in a third language.
        raw_seq = [
            (0, base_utterances[0], init_lang, 0.94),
            (4000, base_utterances[1], init_lang, 0.92),
            (8000, spike_text, spike_lang, 0.84),  # 1-turn spike, then long pause!
            (34000, base_utterances[2], init_lang, 0.65),  # +26s pause + low conf -> decays candidate
            (38000, base_utterances[3], init_lang, 0.91),
            (42000, "um maybe check", alt_lang, 0.64),  # low-confidence noise
            (46000, base_utterances[4], init_lang, 0.93),
            (50000, base_utterances[5], init_lang, 0.95),
        ]
        turns = tuple(
            SyntheticTurn(
                turn_index=idx + 1,
                timestamp_ms=ts_ms,
                transcript=text,
                detected_language=det_lang,
                confidence=conf,
                expected_language=init_lang,
                agent_response=(
                    "Security update verified and saved."
                    if idx == len(raw_seq) - 1
                    else "Sure, standing by to confirm."
                ),
                agent_latency_ms=305 + (idx % 3) * 30,
                barge_in_yield_ms=230 if idx == 4 else None,
            )
            for idx, (ts_ms, text, det_lang, conf) in enumerate(raw_seq)
        )
        calls.append(
            SyntheticCall(
                call_id=f"call_{call_idx:02d}",
                scenario="temporal_decay_and_noise_spikes",
                initial_language=init_lang,
                turns=turns,
                expected_switches=(),
                required_keywords=("verified", "saved"),
            )
        )

    assert len(calls) == 30, f"Expected 30 synthetic calls, got {len(calls)}"
    return calls


@dataclass(frozen=True, slots=True)
class RouterBenchmarkSummary:
    """Aggregated benchmark metrics for one routing strategy across 30 calls."""

    strategy_name: str
    calls_evaluated: int
    total_turns: int
    total_switches: int
    true_switches: int
    false_switches: int
    expected_switches: int
    true_switch_recall_pct: float
    false_switch_rate_pct: float
    mean_confirm_lag_turns: float
    router_compute_p50_ms: float
    router_compute_p95_ms: float
    total_swap_overhead_ms: float
    per_turn_overhead_p50_ms: float
    per_turn_overhead_p95_ms: float


def _evaluate_router_strategy(
    calls: Sequence[SyntheticCall],
    use_hysteresis: bool,
) -> RouterBenchmarkSummary:
    total_turns = 0
    total_switches = 0
    true_switches = 0
    false_switches = 0
    expected_switches = 0
    confirm_lags: list[int] = []
    compute_latencies_ms: list[float] = []
    per_turn_overheads_ms: list[float] = []
    total_swap_overhead_ms = 0.0

    for call in calls:
        if use_hysteresis:
            router = LanguageHysteresisRouter(
                initial_language=call.initial_language,
                required_consecutive_turns=2,
                confidence_threshold=0.78,
                decay_factor=0.5,
                decay_half_life_ms=15_000.0,
            )
        else:
            router = NaiveSingleTurnRouter(
                initial_language=call.initial_language,
                min_confidence=0.55,
            )

        expected_switches += len(call.expected_switches)
        matched_expected_indices: set[int] = set()

        for turn in call.turns:
            total_turns += 1
            decision = router.process_turn(
                detected_language=turn.detected_language,
                confidence=turn.confidence,
                transcript=turn.transcript,
                timestamp_ms=turn.timestamp_ms,
            )
            compute_latencies_ms.append(decision.decision_latency_ms)
            per_turn_overheads_ms.append(
                decision.decision_latency_ms + decision.switch_overhead_ms
            )
            total_swap_overhead_ms += decision.switch_overhead_ms

            if decision.switched:
                total_switches += 1
                # Determine if this switch matches an active unfulfilled expected transition.
                matched_idx: int | None = None
                for exp_idx, (start_turn, target_lang) in enumerate(call.expected_switches):
                    if exp_idx in matched_expected_indices:
                        continue
                    next_start = (
                        call.expected_switches[exp_idx + 1][0]
                        if exp_idx + 1 < len(call.expected_switches)
                        else 10_000
                    )
                    if (
                        start_turn <= turn.turn_index < next_start
                        and decision.active_language.value == target_lang
                    ):
                        matched_idx = exp_idx
                        confirm_lags.append(turn.turn_index - start_turn)
                        break

                if matched_idx is not None:
                    matched_expected_indices.add(matched_idx)
                    true_switches += 1
                else:
                    false_switches += 1

    recall_pct = (true_switches / expected_switches * 100.0) if expected_switches else 100.0
    false_rate_pct = (false_switches / total_turns * 100.0) if total_turns else 0.0
    mean_lag = (sum(confirm_lags) / len(confirm_lags)) if confirm_lags else 0.0

    return RouterBenchmarkSummary(
        strategy_name=(
            "Two-Turn Hysteresis + Loanword Guard" if use_hysteresis else "Naive Single-Turn Switching"
        ),
        calls_evaluated=len(calls),
        total_turns=total_turns,
        total_switches=total_switches,
        true_switches=true_switches,
        false_switches=false_switches,
        expected_switches=expected_switches,
        true_switch_recall_pct=round(recall_pct, 2),
        false_switch_rate_pct=round(false_rate_pct, 2),
        mean_confirm_lag_turns=round(mean_lag, 2),
        router_compute_p50_ms=round(_percentile(compute_latencies_ms, 50.0), 4),
        router_compute_p95_ms=round(_percentile(compute_latencies_ms, 95.0), 4),
        total_swap_overhead_ms=round(total_swap_overhead_ms, 1),
        per_turn_overhead_p50_ms=round(_percentile(per_turn_overheads_ms, 50.0), 4),
        per_turn_overhead_p95_ms=round(_percentile(per_turn_overheads_ms, 95.0), 4),
    )


def _evaluate_voice_episodes(calls: Sequence[SyntheticCall]) -> dict[str, float]:
    """Run deterministic turn-taking & barge-in scoring across all 30 calls."""
    compliance_rates: list[float] = []
    overlap_rates: list[float] = []
    barge_in_yields: list[int] = []
    barge_in_pass_rates: list[float] = []
    keyword_rates: list[float] = []
    passed_episodes = 0

    cfg = EvalConfig()
    for call in calls:
        events: list[TranscriptEvent] = []
        for turn in call.turns:
            c_start = turn.timestamp_ms
            c_end = c_start + 1800
            events.append(
                TranscriptEvent(
                    turn_id=f"{call.call_id}_c{turn.turn_index}",
                    speaker="caller",
                    start_ms=c_start,
                    end_ms=c_end,
                    text=turn.transcript,
                    language=turn.expected_language,
                )
            )
            a_start = c_end + turn.agent_latency_ms
            a_end = a_start + 1300
            if turn.barge_in_yield_ms is not None:
                # Simulate caller barge-in interrupting the next agent segment cleanly.
                a_end = a_start + 1500
                b_start = a_start + 900
                events.append(
                    TranscriptEvent(
                        turn_id=f"{call.call_id}_a{turn.turn_index}",
                        speaker="agent",
                        start_ms=a_start,
                        end_ms=b_start + turn.barge_in_yield_ms,
                        text=turn.agent_response,
                        language=turn.expected_language,
                    )
                )
                events.append(
                    TranscriptEvent(
                        turn_id=f"{call.call_id}_barge{turn.turn_index}",
                        speaker="caller",
                        start_ms=b_start,
                        end_ms=b_start + 750,
                        text="One moment, please check that again.",
                        language=turn.expected_language,
                        is_barge_in=True,
                    )
                )
            else:
                events.append(
                    TranscriptEvent(
                        turn_id=f"{call.call_id}_a{turn.turn_index}",
                        speaker="agent",
                        start_ms=a_start,
                        end_ms=a_end,
                        text=turn.agent_response,
                        language=turn.expected_language,
                    )
                )

        ev = score_voice_episode(events, required_keywords=call.required_keywords, config=cfg)
        compliance_rates.append(ev.response_latency_compliance_rate)
        overlap_rates.append(ev.harmful_overlap_rate)
        barge_in_pass_rates.append(ev.barge_in_yield_pass_rate)
        keyword_rates.append(ev.keyword_coverage_rate)
        for b in ev.barge_in_events:
            barge_in_yields.append(b.yield_time_ms)
        if ev.passed:
            passed_episodes += 1

    return {
        "episodes_passed": float(passed_episodes),
        "total_episodes": float(len(calls)),
        "mean_latency_compliance_pct": round(sum(compliance_rates) / len(calls) * 100.0, 2),
        "mean_harmful_overlap_pct": round(sum(overlap_rates) / len(calls) * 100.0, 2),
        "barge_in_pass_pct": round(sum(barge_in_pass_rates) / len(calls) * 100.0, 2),
        "barge_in_yield_p50_ms": round(_percentile([float(x) for x in barge_in_yields], 50.0), 1),
        "barge_in_yield_p95_ms": round(_percentile([float(x) for x in barge_in_yields], 95.0), 1),
        "mean_keyword_coverage_pct": round(sum(keyword_rates) / len(calls) * 100.0, 2),
    }


def run_benchmark() -> dict[str, object]:
    """Execute the full 30-call comparative benchmark and return structured results."""
    calls = generate_synthetic_calls()
    naive = _evaluate_router_strategy(calls, use_hysteresis=False)
    hysteresis = _evaluate_router_strategy(calls, use_hysteresis=True)

    false_switch_reduction_pct = (
        ((naive.false_switches - hysteresis.false_switches) / naive.false_switches) * 100.0
        if naive.false_switches > 0
        else 0.0
    )
    swap_overhead_reduction_pct = (
        ((naive.total_swap_overhead_ms - hysteresis.total_swap_overhead_ms) / naive.total_swap_overhead_ms)
        * 100.0
        if naive.total_swap_overhead_ms > 0
        else 0.0
    )
    episode_summary = _evaluate_voice_episodes(calls)

    return {
        "naive": naive,
        "hysteresis": hysteresis,
        "false_switch_reduction_pct": round(false_switch_reduction_pct, 2),
        "swap_overhead_reduction_pct": round(swap_overhead_reduction_pct, 2),
        "episode_eval": episode_summary,
    }


def format_markdown_report(results: dict[str, object]) -> str:
    """Format benchmark results into clean Markdown tables."""
    naive: RouterBenchmarkSummary = results["naive"]  # type: ignore[assignment]
    hyst: RouterBenchmarkSummary = results["hysteresis"]  # type: ignore[assignment]
    false_red = results["false_switch_reduction_pct"]
    swap_red = results["swap_overhead_reduction_pct"]
    ep: dict[str, float] = results["episode_eval"]  # type: ignore[assignment]

    lines = [
        "### LID Hysteresis Benchmark (30 Bilingual/Trilingual Calls, EN/TR/AR)",
        "",
        "| Metric | Naive Single-Turn | Two-Turn Hysteresis | Delta / Improvement |",
        "| --- | ---: | ---: | ---: |",
        f"| Calls / Caller Turns | {naive.calls_evaluated} / {naive.total_turns} | {hyst.calls_evaluated} / {hyst.total_turns} | — |",
        f"| Total Language Switches | {naive.total_switches} | {hyst.total_switches} | {hyst.total_switches - naive.total_switches:+d} switches |",
        f"| False Switches (Flaps) | {naive.false_switches} | {hyst.false_switches} | **-{false_red:.2f}%** reduction |",
        f"| False-Switch Rate | {naive.false_switch_rate_pct:.2f}% | {hyst.false_switch_rate_pct:.2f}% | {hyst.false_switch_rate_pct - naive.false_switch_rate_pct:+.2f} pp |",
        f"| True Switch Recall | {naive.true_switch_recall_pct:.2f}% ({naive.true_switches}/{naive.expected_switches}) | {hyst.true_switch_recall_pct:.2f}% ({hyst.true_switches}/{hyst.expected_switches}) | {hyst.true_switch_recall_pct - naive.true_switch_recall_pct:+.2f} pp |",
        f"| Mean Confirmation Lag | {naive.mean_confirm_lag_turns:.2f} turns | {hyst.mean_confirm_lag_turns:.2f} turns | +{hyst.mean_confirm_lag_turns - naive.mean_confirm_lag_turns:.2f} turns |",
        f"| Router Compute Latency p50 | {naive.router_compute_p50_ms:.4f} ms | {hyst.router_compute_p50_ms:.4f} ms | {hyst.router_compute_p50_ms - naive.router_compute_p50_ms:+.4f} ms |",
        f"| Router Compute Latency p95 | {naive.router_compute_p95_ms:.4f} ms | {hyst.router_compute_p95_ms:.4f} ms | {hyst.router_compute_p95_ms - naive.router_compute_p95_ms:+.4f} ms |",
        f"| Per-Turn Total Latency Overhead p50 | {naive.per_turn_overhead_p50_ms:.4f} ms | {hyst.per_turn_overhead_p50_ms:.4f} ms | {hyst.per_turn_overhead_p50_ms - naive.per_turn_overhead_p50_ms:+.4f} ms |",
        f"| Per-Turn Total Latency Overhead p95 | {naive.per_turn_overhead_p95_ms:.4f} ms | {hyst.per_turn_overhead_p95_ms:.4f} ms | **{hyst.per_turn_overhead_p95_ms - naive.per_turn_overhead_p95_ms:+.4f} ms** |",
        f"| Total STT/TTS Profile-Swap Overhead | {naive.total_swap_overhead_ms:.1f} ms | {hyst.total_swap_overhead_ms:.1f} ms | **-{swap_red:.2f}%** overhead |",
        "",
        "### Turn-Taking & Barge-In Harness Summary (30 Calls)",
        "",
        "| Evaluation Metric | Result | Target SLA |",
        "| --- | ---: | ---: |",
        f"| Episodes Passing All SLAs | {int(ep['episodes_passed'])} / {int(ep['total_episodes'])} | 100% |",
        f"| Response Latency Compliance (<=800ms) | {ep['mean_latency_compliance_pct']:.2f}% | >= 90.00% |",
        f"| Mean Harmful Overlap Rate | {ep['mean_harmful_overlap_pct']:.2f}% | <= 5.00% |",
        f"| Barge-In Yield Compliance (<600ms) | {ep['barge_in_pass_pct']:.2f}% (p50={ep['barge_in_yield_p50_ms']:.1f} ms, p95={ep['barge_in_yield_p95_ms']:.1f} ms) | 100% (<600 ms) |",
        f"| Required Keyword Coverage | {ep['mean_keyword_coverage_pct']:.2f}% | 100.00% |",
    ]
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 30-call bilingual/trilingual LID hysteresis & voice eval benchmark."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON instead of Markdown tables.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    results = run_benchmark()
    if args.json:
        serializable = {
            "naive": asdict(results["naive"]),  # type: ignore[arg-type]
            "hysteresis": asdict(results["hysteresis"]),  # type: ignore[arg-type]
            "false_switch_reduction_pct": results["false_switch_reduction_pct"],
            "swap_overhead_reduction_pct": results["swap_overhead_reduction_pct"],
            "episode_eval": results["episode_eval"],
        }
        print(json.dumps(serializable, indent=2))
    else:
        print(format_markdown_report(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
