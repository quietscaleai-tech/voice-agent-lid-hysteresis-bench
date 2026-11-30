import {
  type EpisodeEvaluation,
  type EvalConfig,
  type HysteresisConfig,
  type LanguageCode,
  LanguageHysteresisRouter,
  NaiveSingleTurnRouter,
  percentile,
  type RoutingDecision,
  scoreVoiceEpisode,
  type TranscriptEvent,
} from './voicePipeline';

export type ScenarioId =
  | 'tr_with_en_loanwords'
  | 'ar_with_en_tr_loanwords'
  | 'en_with_tr_ar_interjections'
  | 'genuine_bilingual_switch'
  | 'trilingual_escalation_en_tr_ar'
  | 'temporal_decay_and_noise_spikes';

export const SCENARIO_LABELS: Record<ScenarioId, string> = {
  tr_with_en_loanwords: 'TR + EN Loanwords',
  ar_with_en_tr_loanwords: 'AR + Loanwords',
  en_with_tr_ar_interjections: 'EN Interjections',
  genuine_bilingual_switch: 'Bilingual Switch',
  trilingual_escalation_en_tr_ar: 'Trilingual (EN/TR/AR)',
  temporal_decay_and_noise_spikes: 'Temporal Decay',
};

export interface SyntheticTurn {
  turnIndex: number;
  timestampMs: number;
  transcript: string;
  detectedLanguage: LanguageCode;
  confidence: number;
  expectedLanguage: LanguageCode;
  agentResponse: string;
  agentLatencyMs: number;
  bargeInYieldMs: number | null;
}

export interface SyntheticCall {
  callId: string;
  scenario: ScenarioId;
  initialLanguage: LanguageCode;
  turns: SyntheticTurn[];
  expectedSwitches: Array<[number, LanguageCode]>;
  requiredKeywords: string[];
}

export function generateSyntheticCalls(): SyntheticCall[] {
  const calls: SyntheticCall[] = [];

  const trScripts: Array<Array<[string, LanguageCode, number]>> = [
    [
      ['Merhaba, internet bankacılığı şifremi sıfırlamak istiyorum.', 'tr', 0.93],
      ['Telefondan login yapamıyorum, password reset ekranı hata veriyor.', 'en', 0.87],
      ['Evet, yeni şifre için SMS ile OTP kodu gelmedi.', 'en', 0.84],
      ['Tamam, mobil uygulamayı yeniden başlattım ama aynı sorun devam ediyor.', 'tr', 0.91],
      ['Müşteri numaramı ve IBAN bilgimi paylaşabilirim.', 'en', 0.82],
      ['Şu an sistemde error mesajı görünüyor, kontrol eder misiniz?', 'en', 0.85],
      ['Alo, sesim geliyor mu?', 'ar', 0.61],
      ['Harika, yeni şifre bağlantısı geldi, çok teşekkürler.', 'tr', 0.94],
    ],
    [
      ['İyi günler, evdeki modem ve router bağlantısı sürekli kopuyor.', 'tr', 0.92],
      ['WiFi sinyali var ama internet offline görünüyor.', 'en', 0.88],
      ['Modemi restart yaptım fakat ışık hala kırmızı yanıyor.', 'en', 0.86],
      ['Arıza kaydı için ticket açabilir miyiz?', 'en', 0.83],
      ['Adres bilgim sistemde kayıtlı, doğrulayabilirsiniz.', 'tr', 0.9],
      ['Teknik ekip için uygun saat yarın sabah.', 'tr', 0.91],
      ['Tamam, SMS bildirimini bekliyorum.', 'tr', 0.89],
      ['Teşekkür ederim, iyi çalışmalar.', 'tr', 0.95],
    ],
    [
      ['Merhaba, kredi kartı limit artış talebim hakkında aradım.', 'tr', 0.94],
      ['Mobil app üzerinden limit update yapamadım.', 'en', 0.85],
      ['Kartımın son dört hanesi ile verify edebiliriz.', 'en', 0.83],
      ['Önceki faturamın payment onayını da göremiyorum.', 'en', 0.84],
      ['Evet, gelir belgem güncel durumda.', 'tr', 0.92],
      ['E-posta ile invoice kopyası alabilir miyim?', 'en', 0.81],
      ['Yani yarın aktif olur mu yeni limit?', 'tr', 0.89],
      ['Çok sağ olun, görüşmek üzere.', 'tr', 0.93],
    ],
    [
      ['Selamlar, yurt dışı roaming paketi hakkında bilgi alacaktım.', 'tr', 0.91],
      ['Mevcut package içinde kaç GB internet var?', 'en', 0.86],
      ['SIM kart ayarlarında özel bir profile yüklemem gerekir mi?', 'en', 0.84],
      ['Otomatik upgrade olmasın lütfen, sadece haftalık plan istiyorum.', 'en', 0.85],
      ['Ücretlendirme faturama mı yansıyacak?', 'tr', 0.92],
      ['Tamam, onaylıyorum.', 'en', 0.79],
      ['SMS onayı geldi, kontrol ettim.', 'tr', 0.91],
      ['Yardımınız için teşekkürler.', 'tr', 0.94],
    ],
    [
      ['Merhaba, kurumsal hesabımız için fatura iptali talep ediyorum.', 'tr', 0.93],
      ['Yanlış kesilen order için refund süreci nasıl işliyor?', 'en', 0.87],
      ['Muhasebe birimine billing link göndermeniz mümkün mü?', 'en', 0.85],
      ['Kullanıcı username bilgisini güncelledik ama mail düşmedi.', 'en', 0.82],
      ['Pardon, bir saniye hatta kalabilir misiniz?', 'ar', 0.62],
      ['Evet buradayım, referans numarasını not aldım.', 'tr', 0.92],
      ['İade üç iş günü içinde hesaba geçer değil mi?', 'tr', 0.91],
      ['Çok teşekkürler, iyi günler.', 'tr', 0.95],
    ],
  ];

  trScripts.forEach((script, i) => {
    calls.push({
      callId: `call_${String(i + 1).padStart(2, '0')}`,
      scenario: 'tr_with_en_loanwords',
      initialLanguage: 'tr',
      expectedSwitches: [],
      requiredKeywords: ['doğruladım', 'güvenlik'],
      turns: script.map(([text, detLang, conf], idx) => ({
        turnIndex: idx + 1,
        timestampMs: idx * 4200,
        transcript: text,
        detectedLanguage: detLang,
        confidence: conf,
        expectedLanguage: 'tr',
        agentResponse:
          idx === script.length - 1
            ? 'Talebinizi doğruladım, güvenlik kontrolü tamamlandı.'
            : 'Anladım, hemen kontrol ediyorum.',
        agentLatencyMs: 310 + (idx % 3) * 45,
        bargeInYieldMs: idx === 3 ? 210 : null,
      })),
    });
  });

  const arScripts: Array<Array<[string, LanguageCode, number]>> = [
    [
      ['السلام عليكم، أريد إعادة تعيين كلمة المرور لحسابي.', 'ar', 0.93],
      ['عندما أضغط login يظهر خطأ في password.', 'en', 0.86],
      ['لم يصلني رمز OTP على هاتفي حتى الآن.', 'en', 0.84],
      ['تمام، سأنتظر دقيقة واحدة.', 'tr', 0.81],
      ['هل يمكنك إرسال link التفعيل عبر البريد الإلكتروني؟', 'en', 0.83],
      ['نعم، هذا هو نفس البريد المسجل في النظام.', 'ar', 0.91],
      ['ممتاز، وصل الرمز الآن وتم الدخول بنجاح.', 'ar', 0.94],
      ['شكراً جزيلاً على المساعدة.', 'ar', 0.95],
    ],
    [
      ['مرحبا، عندي مشكلة في جهاز router الإنترنت المنزلي.', 'ar', 0.92],
      ['إشارة WiFi ضعيفة جداً والشبكة offline.', 'en', 0.88],
      ['قمت بعمل restart للجهاز مرتين بدون فائدة.', 'en', 0.85],
      ['هل يمكن فتح ticket للصيانة الفنية غداً؟', 'en', 0.84],
      ['نعم العنوان المسجل في الفاتورة صحيح.', 'ar', 0.91],
      ['تمام، هل هناك أي رسوم إضافية؟', 'tr', 0.79],
      ['جيد جداً، سأكون متواجداً في الفترة الصباحية.', 'ar', 0.93],
      ['شكراً لك، مع السلامة.', 'ar', 0.95],
    ],
    [
      ['أهلاً، أرغب في إلغاء باقة التجوال الدولي على رقمي.', 'ar', 0.93],
      ['لا أحتاج roaming حالياً وأريد cancel للاشتراك.', 'en', 0.87],
      ['هل سيتم تطبيق refund على الفاتورة القادمة؟', 'en', 0.84],
      ['شريحة SIM تعمل بشكل طبيعي داخل الدولة.', 'en', 0.82],
      ['ايوه، أؤكد رغبتي في الإلغاء.', 'ar', 0.9],
      ['ألو، الصوت تقطع لحظة، هل تسمعني؟', 'tr', 0.64],
      ['نعم وصلتني رسالة التأكيد على الجوال.', 'ar', 0.92],
      ['ممتاز، شكراً لخدمتكم.', 'ar', 0.94],
    ],
    [
      ['مرحبا، أحتاج مساعدة بخصوص الفاتورة الشهرية.', 'ar', 0.91],
      ['تظهر قيمة إضافية في قسم billing داخل mobile app.', 'en', 0.86],
      ['هل يمكنك التحقق من آخر payment تم خصمه؟', 'en', 0.85],
      ['رقم البطاقة ينتهي بأربعة أرقام معروفة، لا أحتاج limit جديد.', 'en', 0.81],
      ['تمام، فهمت سبب الرسوم الإضافية.', 'tr', 0.8],
      ['أرجو إرسال نسخة invoice PDF إلى بريدي.', 'en', 0.83],
      ['نعم وصلت النسخة الآن.', 'ar', 0.92],
      ['شكراً جزيلاً، يوم سعيد.', 'ar', 0.95],
    ],
    [
      ['السلام عليكم، حسابي البنكي متوقف مؤقتاً.', 'ar', 0.94],
      ['حاولت الدخول من mobile banking وظهر error.', 'en', 0.87],
      ['يبدو أن token الأمان يحتاج update.', 'en', 0.85],
      ['هل أتواصل مع support الفني أم تحلونه الآن؟', 'en', 0.83],
      ['نعم، تاريخ ميلادي ورقم الهوية جاهزان للتحقق.', 'ar', 0.91],
      ['طيب، انتهيت من التحقق.', 'ar', 0.89],
      ['تم تفعيل الحساب بنجاح، جربت الدخول الآن.', 'ar', 0.93],
      ['بارك الله فيكم، شكراً.', 'ar', 0.95],
    ],
  ];

  arScripts.forEach((script, i) => {
    calls.push({
      callId: `call_${String(i + 6).padStart(2, '0')}`,
      scenario: 'ar_with_en_tr_loanwords',
      initialLanguage: 'ar',
      expectedSwitches: [],
      requiredKeywords: ['التحقق', 'التأكيد'],
      turns: script.map(([text, detLang, conf], idx) => ({
        turnIndex: idx + 1,
        timestampMs: idx * 4300,
        transcript: text,
        detectedLanguage: detLang,
        confidence: conf,
        expectedLanguage: 'ar',
        agentResponse:
          idx === script.length - 1
            ? 'تم التحقق من الحساب وإرسال التأكيد.'
            : 'بكل سرور، جاري مراجعة الطلب الآن.',
        agentLatencyMs: 330 + (idx % 3) * 40,
        bargeInYieldMs: idx === 4 ? 240 : null,
      })),
    });
  });

  const enScripts: Array<Array<[string, LanguageCode, number]>> = [
    [
      ['Merhaba, I would like to check my monthly fiber invoice.', 'tr', 0.83],
      ['Yes, my account number ends in four eight two one.', 'en', 0.94],
      ['There is an extra roaming charge I did not authorize.', 'en', 0.92],
      ['Tamam, please go ahead and waive that fee.', 'tr', 0.86],
      ['Could you send the updated PDF statement to my email?', 'en', 0.93],
      ['Inshallah it reflects before Friday autopay.', 'ar', 0.84],
      ['I see the credit pending in the portal now.', 'en', 0.95],
      ['Shukran, have a great rest of your day.', 'ar', 0.82],
    ],
    [
      ['Ahlan, good morning, I need help resetting my router.', 'ar', 0.85],
      ['The broadband light has been blinking amber since midnight.', 'en', 0.93],
      ['Yes, I already unplugged the power cable for thirty seconds.', 'en', 0.94],
      ['Yalla, let us run a remote line diagnostic right now.', 'ar', 0.83],
      ['Okay, it looks like the port needs a refresh from your side.', 'en', 0.92],
      ['Alo, can you still hear me clearly?', 'tr', 0.63],
      ['Perfect, the connection is back online at full speed.', 'en', 0.94],
      ['Thanks so much for your help today.', 'en', 0.96],
    ],
    [
      ['Hello, I want to dispute a duplicate charge on my card.', 'en', 0.94],
      ['The merchant billed me twice yesterday afternoon.', 'en', 0.93],
      ['Evet, the transaction amount was forty two dollars.', 'tr', 0.84],
      ['Please block only the duplicate settlement if possible.', 'en', 0.92],
      ['I do not want to cancel my primary debit card.', 'en', 0.95],
      ['Khalas, that covers everything I needed to confirm.', 'ar', 0.85],
      ['Will I receive an email confirmation with the case ID?', 'en', 0.93],
      ['Wonderful, thank you very much.', 'en', 0.95],
    ],
    [
      ['Hi there, I am calling to upgrade my mobile data plan.', 'en', 0.95],
      ['Currently I have twenty gigabytes and need unlimited.', 'en', 0.93],
      ['Marhaba, sorry my toddler was shouting in the background.', 'ar', 0.81],
      ['Does the unlimited tier include international roaming?', 'en', 0.94],
      ['Tamam, ten days of EU roaming included sounds great.', 'tr', 0.84],
      ['Please keep my current billing cycle date unchanged.', 'en', 0.92],
      ['I just approved the change in the mobile app.', 'en', 0.94],
      ['Tesekkurler, goodbye.', 'tr', 0.85],
    ],
    [
      ['Good afternoon, my SIM card stopped registering on the network.', 'en', 0.94],
      ['No bars at all since I landed in London this morning.', 'en', 0.93],
      ['Wallah, I already toggled airplane mode three times.', 'ar', 0.82],
      ['Can you reprovision my eSIM profile over the air?', 'en', 0.94],
      ['Pardon, hold on while I check the settings screen.', 'tr', 0.8],
      ['Yes, I see the carrier update prompt now and clicked install.', 'en', 0.93],
      ['Signal bars just came back at 5G.', 'en', 0.95],
      ['Awesome, thank you for resolving that quickly.', 'en', 0.96],
    ],
  ];

  enScripts.forEach((script, i) => {
    calls.push({
      callId: `call_${String(i + 11).padStart(2, '0')}`,
      scenario: 'en_with_tr_ar_interjections',
      initialLanguage: 'en',
      expectedSwitches: [],
      requiredKeywords: ['verified', 'confirmation'],
      turns: script.map(([text, detLang, conf], idx) => ({
        turnIndex: idx + 1,
        timestampMs: idx * 4000,
        transcript: text,
        detectedLanguage: detLang,
        confidence: conf,
        expectedLanguage: 'en',
        agentResponse:
          idx === script.length - 1
            ? 'Your account update is verified and confirmation has been sent.'
            : 'Certainly, checking your account details right now.',
        agentLatencyMs: 295 + (idx % 4) * 40,
        bargeInYieldMs: idx === 2 ? 190 : null,
      })),
    });
  });

  const bilingualSpecs: Array<[number, LanguageCode, LanguageCode, Array<[string, LanguageCode, number, LanguageCode]>]> = [
    [
      16, 'tr', 'en',
      [
        ['Merhaba, kurumsal hesabımla ilgili aradım.', 'tr', 0.93, 'tr'],
        ['Mobil login ve password sıfırlama yapamıyorum.', 'en', 0.86, 'tr'],
        ['İki dakika önce SMS kodu gelmedi.', 'tr', 0.91, 'tr'],
        ['Actually, could we continue this call in English please?', 'en', 0.92, 'en'],
        ['I am sharing my screen with our London finance manager right now.', 'en', 0.94, 'en'],
        ['Please reset the administrator credentials and send the link.', 'en', 0.93, 'en'],
        ['Tamam, I see the confirmation email in my inbox.', 'tr', 0.83, 'en'],
        ['Thank you, everything is working cleanly now.', 'en', 0.95, 'en'],
      ],
    ],
    [
      17, 'tr', 'en',
      [
        ['İyi günler, faturamda yüksek bir tutar görünüyor.', 'tr', 0.92, 'tr'],
        ['Yurt dışı roaming package tanımlıydı ama yine ücret yazılmış.', 'en', 0.85, 'tr'],
        ['Müşteri numaramı söyleyeyim hemen.', 'tr', 0.9, 'tr'],
        ['Let us switch to English so my colleague can listen in.', 'en', 0.91, 'en'],
        ['Can you itemize the roaming charges from October twelfth?', 'en', 0.94, 'en'],
        ['Yes, please issue a credit adjustment for the overcharge.', 'en', 0.93, 'en'],
        ['We received the updated invoice notification.', 'en', 0.94, 'en'],
        ['Thanks for handling this promptly.', 'en', 0.95, 'en'],
      ],
    ],
    [
      18, 'tr', 'en',
      [
        ['Selamlar, fiber modem bağlantım sabah kesildi.', 'tr', 0.91, 'tr'],
        ['Router üzerinde error ışığı yanıyor, wifi offline.', 'en', 0.87, 'tr'],
        ['Tekrar kontrol ettim hala bağlanmıyor.', 'tr', 0.92, 'tr'],
        ['I prefer to explain the network topology in English now.', 'en', 0.9, 'en'],
        ['We have a static IP block routed behind a custom firewall.', 'en', 0.94, 'en'],
        ['Could you verify whether BGP peering dropped on your edge?', 'en', 0.92, 'en'],
        ['Inshallah the technician can inspect it before noon.', 'ar', 0.8, 'en'],
        ['Great, we will wait for the ticket update.', 'en', 0.95, 'en'],
      ],
    ],
    [
      19, 'ar', 'en',
      [
        ['مرحبا، لدي استفسار عن التحويل الدولي.', 'ar', 0.93, 'ar'],
        ['ظهرت رسالة error عند إدخال رقم IBAN.', 'en', 0.86, 'ar'],
        ['المبلغ لم يُخصم من الرصيد بعد.', 'ar', 0.91, 'ar'],
        ['Actually, let us switch to English to speed this up.', 'en', 0.92, 'en'],
        ['The beneficiary bank is in Frankfurt and uses SEPA instant.', 'en', 0.94, 'en'],
        ['Could you check whether the compliance hold cleared?', 'en', 0.93, 'en'],
        ['Shukran, I see the reference number on my screen.', 'ar', 0.83, 'en'],
        ['Thank you very much for confirming.', 'en', 0.95, 'en'],
      ],
    ],
    [
      20, 'ar', 'en',
      [
        ['السلام عليكم، أحتاج تفعيل باقة الأعمال.', 'ar', 0.94, 'ar'],
        ['حاولت من mobile app لكن زر upgrade لا يعمل.', 'en', 0.85, 'ar'],
        ['الخط باسم الشركة منذ عامين.', 'ar', 0.9, 'ar'],
        ['Please continue in English, I need to read the contract ID.', 'en', 0.91, 'en'],
        ['Our enterprise agreement number is nine zero four seven.', 'en', 0.94, 'en'],
        ['We need twenty additional eSIM seats provisioned today.', 'en', 0.93, 'en'],
        ['Yes, please email the signed addendum to billing.', 'en', 0.95, 'en'],
        ['Appreciate your assistance, goodbye.', 'en', 0.96, 'en'],
      ],
    ],
  ];

  for (const [callIdx, initLang, targetLang, rawTurns] of bilingualSpecs) {
    calls.push({
      callId: `call_${String(callIdx).padStart(2, '0')}`,
      scenario: 'genuine_bilingual_switch',
      initialLanguage: initLang,
      expectedSwitches: [[4, targetLang]],
      requiredKeywords: ['Confirmed', 'reference'],
      turns: rawTurns.map(([text, detLang, conf, expLang], idx) => ({
        turnIndex: idx + 1,
        timestampMs: idx * 4100,
        transcript: text,
        detectedLanguage: detLang,
        confidence: conf,
        expectedLanguage: expLang,
        agentResponse:
          idx === rawTurns.length - 1
            ? 'Confirmed, your verification and ticket reference are updated.'
            : 'Understood, processing your request.',
        agentLatencyMs: 320 + (idx % 3) * 35,
        bargeInYieldMs: idx === 4 ? 260 : null,
      })),
    });
  }

  const trilingualScripts: Array<Array<[string, LanguageCode, number, LanguageCode]>> = [
    [
      ['Hello, I am calling about our regional office telecom bill.', 'en', 0.94, 'en'],
      ['Tamam, let me pull up the Istanbul branch ID first.', 'tr', 0.83, 'en'],
      ['Here is the account code: TR nine nine four one.', 'en', 0.93, 'en'],
      ['Şimdi Türkçe devam edebiliriz, şube müdürümüz hatta.', 'tr', 0.91, 'tr'],
      ['İstanbul faturasında vergi kalemi iki kez hesaplanmış görünüyor.', 'tr', 0.94, 'tr'],
      ['Lütfen bu hatayı düzeltip yeni fatura düzenleyin.', 'tr', 0.92, 'tr'],
      ['Sorry, bad echo on the line.', 'en', 0.64, 'tr'],
      ['الآن سينضم زميلنا من مكتب الرياض لمتابعة الدفع.', 'ar', 0.91, 'ar'],
      ['هل يمكن إرسال الفاتورة المعدلة إلى البريد المالي فوراً؟', 'ar', 0.94, 'ar'],
      ['شكراً جزيلاً لكم على سرعة الاستجابة.', 'ar', 0.95, 'ar'],
    ],
    [
      ['Hi, I need support with a multi-country logistics shipment.', 'en', 0.93, 'en'],
      ['Inshallah the customs manifest synced overnight.', 'ar', 0.82, 'en'],
      ['Can you verify the tracking number in your portal?', 'en', 0.94, 'en'],
      ['Merhaba, gümrük ekibimiz Türkçe bilgi rica ediyor.', 'tr', 0.9, 'tr'],
      ['İhracat beyannamesi sistemde onaylı mı şu anda?', 'tr', 0.93, 'tr'],
      ['Depo çıkış saatini teyit edebilir misiniz lütfen?', 'tr', 0.92, 'tr'],
      ['Router wifi uyarısı değil, sadece ses yankılandı.', 'en', 0.82, 'tr'],
      ['من فضلك نكمل بالعربية مع مسؤول المستودع.', 'ar', 0.91, 'ar'],
      ['نحتاج تأكيد وصول الشاحنة إلى الميناء قبل المساء.', 'ar', 0.94, 'ar'],
      ['ممتاز، تم استلام التحديث بنجاح.', 'ar', 0.95, 'ar'],
    ],
    [
      ['Good morning, we have an enterprise SSO outage.', 'en', 0.94, 'en'],
      ['Password reset links are timing out for three teams.', 'en', 0.92, 'en'],
      ['Yalla, let us check the identity provider status page.', 'ar', 0.81, 'en'],
      ['Türkçe anlatayım, Ankara ekibi şu an giriş yapamıyor.', 'tr', 0.91, 'tr'],
      ['Kullanıcıların tamamında iki faktörlü doğrulama takılıyor.', 'tr', 0.93, 'tr'],
      ['Sertifika süresini uzatmamız gerekiyor olabilir mi?', 'tr', 0.92, 'tr'],
      ['Ok, ticket numarasını aldım.', 'en', 0.79, 'tr'],
      ['أهلاً، أريد التحقق بالعربية من جاهزية الخادم الاحتياطي.', 'ar', 0.9, 'ar'],
      ['هل عاد تسجيل الدخول للعمل في جميع المناطق الآن؟', 'ar', 0.94, 'ar'],
      ['الحمد لله، شكراً جزيلاً على الحل السريع.', 'ar', 0.95, 'ar'],
    ],
    [
      ['Hello, I want to transfer ownership of our cloud workspace.', 'en', 0.95, 'en'],
      ['Pardon, one second while I check the admin email.', 'tr', 0.8, 'en'],
      ['The billing contact needs to move to our Ankara entity.', 'en', 0.93, 'en'],
      ['Buradan itibaren Türkçe devam edelim lütfen.', 'tr', 0.91, 'tr'],
      ['Yeni fatura unvanını sistem üzerinden paylaşacağım.', 'tr', 0.94, 'tr'],
      ['Vergi numaramızı da sözleşmeye eklemeniz gerekiyor.', 'tr', 0.92, 'tr'],
      ['Please check error.', 'en', 0.62, 'tr'],
      ['الآن سنؤكد الموافقة النهائية باللغة العربية مع المدير.', 'ar', 0.91, 'ar'],
      ['أؤكد نقل الملكية والموافقة على الشروط الجديدة.', 'ar', 0.94, 'ar'],
      ['شكراً لكم، ننتظر رسالة التفعيل.', 'ar', 0.95, 'ar'],
    ],
    [
      ['Hi support, our payment gateway webhook is returning 502.', 'en', 0.94, 'en'],
      ['Shukran for picking up so quickly.', 'ar', 0.81, 'en'],
      ['We tested from two regions and both failed TLS handshake.', 'en', 0.93, 'en'],
      ['Türkçe devam edelim, ödeme ekibi burada bekliyor.', 'tr', 0.92, 'tr'],
      ['Canlı ortamdaki müşteriler şu an kartla ödeme yapamıyor.', 'tr', 0.94, 'tr'],
      ['Acil olarak yedek sunucu yönlendirmesi açabilir misiniz?', 'tr', 0.93, 'tr'],
      ['Tamam.', 'tr', 0.9, 'tr'],
      ['نعم، من فضلك أكد بالعربية لفريقنا في دبي أن الخدمة عادت.', 'ar', 0.91, 'ar'],
      ['الطلبات الجديدة تمر الآن بدون أي أخطاء.', 'ar', 0.95, 'ar'],
      ['شكراً جزيلاً على الدعم الممتاز.', 'ar', 0.96, 'ar'],
    ],
  ];

  trilingualScripts.forEach((script, idxOffset) => {
    const callIdx = 21 + idxOffset;
    calls.push({
      callId: `call_${String(callIdx).padStart(2, '0')}`,
      scenario: 'trilingual_escalation_en_tr_ar',
      initialLanguage: 'en',
      expectedSwitches: [
        [4, 'tr'],
        [8, 'ar'],
      ],
      requiredKeywords: ['resolved', 'verification'],
      turns: script.map(([text, detLang, conf, expLang], idx) => ({
        turnIndex: idx + 1,
        timestampMs: idx * 4400,
        transcript: text,
        detectedLanguage: detLang,
        confidence: conf,
        expectedLanguage: expLang,
        agentResponse:
          idx === script.length - 1
            ? 'Escalation resolved and verification summary logged.'
            : 'Acknowledged, coordinating across regions now.',
        agentLatencyMs: 350 + (idx % 3) * 45,
        bargeInYieldMs: idx === 5 ? 280 : null,
      })),
    });
  });

  const decaySpecs: Array<[LanguageCode, LanguageCode, string, LanguageCode]> = [
    ['en', 'tr', 'Bu hatayla ilgili kontrol istiyorum ama biraz bekleyin.', 'en'],
    ['tr', 'en', 'I want to verify my card settings quickly.', 'tr'],
    ['ar', 'en', 'Could you check my billing statement right away?', 'ar'],
    ['en', 'ar', 'أريد معرفة رصيد الباقة الحالية من فضلك.', 'en'],
    ['tr', 'ar', 'فقط أريد التأكد من رقم الحساب الخاص بي.', 'tr'],
  ];

  const baseUtterances: Record<LanguageCode, string[]> = {
    en: [
      'Hello, I need help updating my security questions.',
      'Yes, I have my account number ready.',
      'Sorry, background noise in the cafe for a moment.',
      'Let me read the verification digits again.',
      'Can you confirm the update saved on my profile?',
      'Great, thank you very much.',
    ],
    tr: [
      'Merhaba, güvenlik sorularımı güncellemek istiyorum.',
      'Evet, hesap numaram yanımda hazır.',
      'Kusura bakmayın, dışarıda biraz gürültü vardı.',
      'Doğrulama kodunu tekrar paylaşabilirim.',
      'Güncellemenin kaydedildiğini teyit eder misiniz?',
      'Çok teşekkürler, iyi günler.',
    ],
    ar: [
      'مرحبا، أريد تحديث أسئلة الأمان لحسابي.',
      'نعم، رقم الحساب جاهز معي الآن.',
      'عذراً، كان هناك بعض الضوضاء في الخلفية.',
      'دعني أقرأ أرقام التحقق مرة أخرى.',
      'هل يمكنك تأكيد حفظ التحديث في ملفي؟',
      'شكراً جزيلاً لك.',
    ],
  };

  decaySpecs.forEach(([initLang, spikeLang, spikeText, altLang], offset) => {
    const callIdx = 26 + offset;
    const base = baseUtterances[initLang];
    const rawSeq: Array<[number, string, LanguageCode, number]> = [
      [0, base[0], initLang, 0.94],
      [4000, base[1], initLang, 0.92],
      [8000, spikeText, spikeLang, 0.84],
      [34000, base[2], initLang, 0.65],
      [38000, base[3], initLang, 0.91],
      [42000, 'um maybe check', altLang, 0.64],
      [46000, base[4], initLang, 0.93],
      [50000, base[5], initLang, 0.95],
    ];
    calls.push({
      callId: `call_${String(callIdx).padStart(2, '0')}`,
      scenario: 'temporal_decay_and_noise_spikes',
      initialLanguage: initLang,
      expectedSwitches: [],
      requiredKeywords: ['verified', 'saved'],
      turns: rawSeq.map(([tsMs, text, detLang, conf], idx) => ({
        turnIndex: idx + 1,
        timestampMs: tsMs,
        transcript: text,
        detectedLanguage: detLang,
        confidence: conf,
        expectedLanguage: initLang,
        agentResponse:
          idx === rawSeq.length - 1
            ? 'Security update verified and saved.'
            : 'Sure, standing by to confirm.',
        agentLatencyMs: 305 + (idx % 3) * 30,
        bargeInYieldMs: idx === 4 ? 230 : null,
      })),
    });
  });

  return calls;
}

export function buildTranscriptEventsForCall(
  call: SyntheticCall,
  injectBargeInFailureMs: number | null = null,
): TranscriptEvent[] {
  const events: TranscriptEvent[] = [];
  for (const turn of call.turns) {
    const cStart = turn.timestampMs;
    const cEnd = cStart + 1800;
    events.push({
      turnId: `${call.callId}_c${turn.turnIndex}`,
      speaker: 'caller',
      startMs: cStart,
      endMs: cEnd,
      text: turn.transcript,
      language: turn.expectedLanguage,
    });

    const aStart = cEnd + turn.agentLatencyMs;
    if (turn.bargeInYieldMs !== null) {
      const effectiveYield = injectBargeInFailureMs ?? turn.bargeInYieldMs;
      const bStart = aStart + 900;
      events.push({
        turnId: `${call.callId}_a${turn.turnIndex}`,
        speaker: 'agent',
        startMs: aStart,
        endMs: bStart + effectiveYield,
        text: turn.agentResponse,
        language: turn.expectedLanguage,
      });
      events.push({
        turnId: `${call.callId}_barge${turn.turnIndex}`,
        speaker: 'caller',
        startMs: bStart,
        endMs: bStart + 750,
        text: 'One moment, please check that again.',
        language: turn.expectedLanguage,
        isBargeIn: true,
      });
    } else {
      events.push({
        turnId: `${call.callId}_a${turn.turnIndex}`,
        speaker: 'agent',
        startMs: aStart,
        endMs: aStart + 1300,
        text: turn.agentResponse,
        language: turn.expectedLanguage,
      });
    }
  }
  return events;
}

export interface StrategySummary {
  strategyName: string;
  callsEvaluated: number;
  totalTurns: number;
  totalSwitches: number;
  trueSwitches: number;
  falseSwitches: number;
  expectedSwitches: number;
  trueSwitchRecallPct: number;
  falseSwitchRatePct: number;
  meanConfirmLagTurns: number;
  routerComputeP50Ms: number;
  routerComputeP95Ms: number;
  totalSwapOverheadMs: number;
  perTurnOverheadP50Ms: number;
  perTurnOverheadP95Ms: number;
}

export interface CallBenchmarkRow {
  call: SyntheticCall;
  naiveSwitches: number;
  naiveFalseSwitches: number;
  naiveDecisions: RoutingDecision[];
  hysteresisSwitches: number;
  hysteresisFalseSwitches: number;
  hysteresisLoanwordSuppressions: number;
  hysteresisDecisions: RoutingDecision[];
  episodeEval: EpisodeEvaluation;
}

export interface BenchmarkRunResult {
  naive: StrategySummary;
  hysteresis: StrategySummary;
  falseSwitchReductionPct: number;
  swapOverheadReductionPct: number;
  rows: CallBenchmarkRow[];
  episodesPassed: number;
  totalEpisodes: number;
  meanLatencyCompliancePct: number;
  meanHarmfulOverlapPct: number;
  bargeInPassPct: number;
  bargeInYieldP50Ms: number;
  bargeInYieldP95Ms: number;
  meanKeywordCoveragePct: number;
}

function evaluateCallForRouter(
  call: SyntheticCall,
  decisions: RoutingDecision[],
): { totalSwitches: number; trueSwitches: number; falseSwitches: number; confirmLags: number[] } {
  let totalSwitches = 0;
  let trueSwitches = 0;
  let falseSwitches = 0;
  const confirmLags: number[] = [];
  const matched = new Set<number>();

  for (const decision of decisions) {
    if (!decision.switched) continue;
    totalSwitches += 1;
    let matchedIdx: number | null = null;
    for (let i = 0; i < call.expectedSwitches.length; i += 1) {
      if (matched.has(i)) continue;
      const [startTurn, targetLang] = call.expectedSwitches[i];
      const nextStart =
        i + 1 < call.expectedSwitches.length ? call.expectedSwitches[i + 1][0] : 10000;
      if (
        decision.turnIndex >= startTurn &&
        decision.turnIndex < nextStart &&
        decision.activeLanguage === targetLang
      ) {
        matchedIdx = i;
        confirmLags.push(decision.turnIndex - startTurn);
        break;
      }
    }
    if (matchedIdx !== null) {
      matched.add(matchedIdx);
      trueSwitches += 1;
    } else {
      falseSwitches += 1;
    }
  }

  return { totalSwitches, trueSwitches, falseSwitches, confirmLags };
}

export function runBenchmarkSuite(
  hysteresisConfig: Partial<HysteresisConfig> = {},
  evalConfig: Partial<EvalConfig> = {},
): BenchmarkRunResult {
  const calls = generateSyntheticCalls();
  const rows: CallBenchmarkRow[] = [];

  let totalTurns = 0;
  let expectedSwitches = 0;

  let naiveTotalSwitches = 0;
  let naiveTrueSwitches = 0;
  let naiveFalseSwitches = 0;
  const naiveLags: number[] = [];
  const naiveComputeLatencies: number[] = [];
  const naivePerTurnOverheads: number[] = [];
  let naiveSwapTotal = 0;

  let hystTotalSwitches = 0;
  let hystTrueSwitches = 0;
  let hystFalseSwitches = 0;
  const hystLags: number[] = [];
  const hystComputeLatencies: number[] = [];
  const hystPerTurnOverheads: number[] = [];
  let hystSwapTotal = 0;

  const complianceRates: number[] = [];
  const overlapRates: number[] = [];
  const bargeInYields: number[] = [];
  const bargeInPassRates: number[] = [];
  const keywordRates: number[] = [];
  let episodesPassed = 0;

  for (const call of calls) {
    const naiveRouter = new NaiveSingleTurnRouter(call.initialLanguage, 0.55);
    const hystRouter = new LanguageHysteresisRouter({
      ...hysteresisConfig,
      initialLanguage: call.initialLanguage,
    });

    expectedSwitches += call.expectedSwitches.length;

    const naiveDecisions: RoutingDecision[] = [];
    const hystDecisions: RoutingDecision[] = [];

    for (const turn of call.turns) {
      totalTurns += 1;
      const nd = naiveRouter.processTurn(
        turn.detectedLanguage,
        turn.confidence,
        turn.transcript,
        turn.timestampMs,
      );
      naiveDecisions.push(nd);
      naiveComputeLatencies.push(nd.decisionLatencyMs);
      naivePerTurnOverheads.push(nd.decisionLatencyMs + nd.switchOverheadMs);
      naiveSwapTotal += nd.switchOverheadMs;

      const hd = hystRouter.processTurn(
        turn.detectedLanguage,
        turn.confidence,
        turn.transcript,
        turn.timestampMs,
      );
      hystDecisions.push(hd);
      hystComputeLatencies.push(hd.decisionLatencyMs);
      hystPerTurnOverheads.push(hd.decisionLatencyMs + hd.switchOverheadMs);
      hystSwapTotal += hd.switchOverheadMs;
    }

    const nEval = evaluateCallForRouter(call, naiveDecisions);
    const hEval = evaluateCallForRouter(call, hystDecisions);

    naiveTotalSwitches += nEval.totalSwitches;
    naiveTrueSwitches += nEval.trueSwitches;
    naiveFalseSwitches += nEval.falseSwitches;
    naiveLags.push(...nEval.confirmLags);

    hystTotalSwitches += hEval.totalSwitches;
    hystTrueSwitches += hEval.trueSwitches;
    hystFalseSwitches += hEval.falseSwitches;
    hystLags.push(...hEval.confirmLags);

    const events = buildTranscriptEventsForCall(call);
    const ep = scoreVoiceEpisode(events, call.requiredKeywords, evalConfig);
    complianceRates.push(ep.responseLatencyComplianceRate);
    overlapRates.push(ep.harmfulOverlapRate);
    bargeInPassRates.push(ep.bargeInYieldPassRate);
    keywordRates.push(ep.keywordCoverageRate);
    for (const b of ep.bargeInEvents) bargeInYields.push(b.yieldTimeMs);
    if (ep.passed) episodesPassed += 1;

    rows.push({
      call,
      naiveSwitches: nEval.totalSwitches,
      naiveFalseSwitches: nEval.falseSwitches,
      naiveDecisions,
      hysteresisSwitches: hEval.totalSwitches,
      hysteresisFalseSwitches: hEval.falseSwitches,
      hysteresisLoanwordSuppressions: hystDecisions.filter((d) => d.loanwordSuppressed).length,
      hysteresisDecisions: hystDecisions,
      episodeEval: ep,
    });
  }

  const falseSwitchReductionPct =
    naiveFalseSwitches > 0
      ? Number((((naiveFalseSwitches - hystFalseSwitches) / naiveFalseSwitches) * 100).toFixed(2))
      : 0;

  const swapOverheadReductionPct =
    naiveSwapTotal > 0
      ? Number((((naiveSwapTotal - hystSwapTotal) / naiveSwapTotal) * 100).toFixed(2))
      : 0;

  return {
    naive: {
      strategyName: 'Naive Single-Turn Switching',
      callsEvaluated: calls.length,
      totalTurns,
      totalSwitches: naiveTotalSwitches,
      trueSwitches: naiveTrueSwitches,
      falseSwitches: naiveFalseSwitches,
      expectedSwitches,
      trueSwitchRecallPct: Number(((naiveTrueSwitches / expectedSwitches) * 100).toFixed(2)),
      falseSwitchRatePct: Number(((naiveFalseSwitches / totalTurns) * 100).toFixed(2)),
      meanConfirmLagTurns:
        naiveLags.length > 0
          ? Number((naiveLags.reduce((a, b) => a + b, 0) / naiveLags.length).toFixed(2))
          : 0,
      routerComputeP50Ms: Number(percentile(naiveComputeLatencies, 50).toFixed(4)),
      routerComputeP95Ms: Number(percentile(naiveComputeLatencies, 95).toFixed(4)),
      totalSwapOverheadMs: Number(naiveSwapTotal.toFixed(1)),
      perTurnOverheadP50Ms: Number(percentile(naivePerTurnOverheads, 50).toFixed(4)),
      perTurnOverheadP95Ms: Number(percentile(naivePerTurnOverheads, 95).toFixed(4)),
    },
    hysteresis: {
      strategyName: 'Two-Turn Hysteresis + Loanword Guard',
      callsEvaluated: calls.length,
      totalTurns,
      totalSwitches: hystTotalSwitches,
      trueSwitches: hystTrueSwitches,
      falseSwitches: hystFalseSwitches,
      expectedSwitches,
      trueSwitchRecallPct: Number(((hystTrueSwitches / expectedSwitches) * 100).toFixed(2)),
      falseSwitchRatePct: Number(((hystFalseSwitches / totalTurns) * 100).toFixed(2)),
      meanConfirmLagTurns:
        hystLags.length > 0
          ? Number((hystLags.reduce((a, b) => a + b, 0) / hystLags.length).toFixed(2))
          : 0,
      routerComputeP50Ms: Number(percentile(hystComputeLatencies, 50).toFixed(4)),
      routerComputeP95Ms: Number(percentile(hystComputeLatencies, 95).toFixed(4)),
      totalSwapOverheadMs: Number(hystSwapTotal.toFixed(1)),
      perTurnOverheadP50Ms: Number(percentile(hystPerTurnOverheads, 50).toFixed(4)),
      perTurnOverheadP95Ms: Number(percentile(hystPerTurnOverheads, 95).toFixed(4)),
    },
    falseSwitchReductionPct,
    swapOverheadReductionPct,
    rows,
    episodesPassed,
    totalEpisodes: calls.length,
    meanLatencyCompliancePct: Number(
      ((complianceRates.reduce((a, b) => a + b, 0) / calls.length) * 100).toFixed(2),
    ),
    meanHarmfulOverlapPct: Number(
      ((overlapRates.reduce((a, b) => a + b, 0) / calls.length) * 100).toFixed(2),
    ),
    bargeInPassPct: Number(
      ((bargeInPassRates.reduce((a, b) => a + b, 0) / calls.length) * 100).toFixed(2),
    ),
    bargeInYieldP50Ms: Number(percentile(bargeInYields, 50).toFixed(1)),
    bargeInYieldP95Ms: Number(percentile(bargeInYields, 95).toFixed(1)),
    meanKeywordCoveragePct: Number(
      ((keywordRates.reduce((a, b) => a + b, 0) / calls.length) * 100).toFixed(2),
    ),
  };
}
