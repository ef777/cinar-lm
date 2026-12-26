# ÇINAR V5.2 — P8b Ek 2: AD-BAĞIMSIZ okuma (ad-sırası işaretçisi + ad göstergesi) — ÖN KAYIT

_Yazıldı: 2026-12-26 ~17:10 (commit `d02b586`), Ek 2 eğitiminden ÖNCE. P8b çizgisinin **üçüncü ve son** hipotezi (§15: üç anlamlı hipotezden sonra çizgi
kapanır). Bilinenler: P8b FAIL (ood 28,1); Ek 1 tohum 0 TEST: iid 99,8 / ood 57,6 / ood_len 77,7 / ood_name 93,2, randproc 22,9,
noproc_e2e 27,1, lm_only 20,5, oracle paketle ood 94,1. Ek 1 tohum 1–2 test sonuçları bu belge yazılırken BİLİNMİYOR. Tasarım
yalnızca DOĞRULAMA teşhisine dayanır (`diag_fields_p8b_bridge_st_s0.json`, n=128/rejim; op türüne göre döküm):_

| doğrulama (Ek 1 s0) | iid | ood | ood_len | ood_name |
|---|---|---|---|---|
| kaçan olay / gerçek olay | 0/1013 | **55/1863** (54'ü 9. olaydan sonra; **50'si COPY**, 374 COPY'nin %13'ü) | 4/1857 | 1/978 |
| src1 doğruluğu | 100 | 87,8 (**SWAP src1 hatası 83/307**) | 97,7 | 91,3 |

Örnek hatalar: `takas(s, p` → src1 = p olmalı, işaretçi s'yi (ilk adı) seçiyor; `q = r` COPY olayı ayrıştırıcıda p(NOP) 0,92–0,95.
Neden (tokenizasyon incelemesi): ekintok adı bağlama göre farklı böler — `takas(a, b` → `'(a' ',' ' b'`; `takas(k, m` → `'(' 'k' ',' ' m'`;
`takas(q, s` → `'(' 'q' ', s'`. Ek 1 işaretçisi göreli TOKEN konumu + içerik anahtarı kullandığı için görülmemiş adların farklı
bölünmesinde yanlış ada bakıyor; COPY olayı (ad token'ı) tespiti uzun + yeni adlı programlarda bozuluyor.

## 1. Hipotez
H-P8b-E2: okuma tarafı AD-BAĞIMSIZ yapılırsa (işaretçi "kaçıncı en yakın ad" üzerinden seçer, ad kimliğini/token biçimini görmez;
ayrıştırıcı gövdesi token'ın ad olup olmadığını açıkça görür), köprü yeni adlar + uzun programlarda (resmî `ood`) G8b kapılarını geçer.

## 2. Mekanizma (`symtab.py`, `mode=2`; Ek 1'den tek fark okuma tarafı)
* **Ad-sırası işaretçisi:** α^f_{t,s} ∝ exp(q_f(a_t)·E[r(t,s)]), yalnız ad token'larında (ad değil → −5e3; bant dışı → −1e4),
  r(t,s) = (s, t] aralığındaki ad token'ı sayısı; E ∈ R^{16×32} öğrenilir. Ek 1'in içerik anahtarı `pk` ve göreli-token yanlılığı `rel` YOK.
* **Ad göstergesi girdisi:** ayrıştırıcı gövdesine 1[token ad]·u eklenir (u ∈ R^256 öğrenilir, 0'dan başlar).
* "Ad" tanımı Ek 1 ile aynı sabit önsel (alfabetik içeriği 1–2 harf); yazma tarafı (tanım kapısı, önek-toplam sayaç, yuva) aynı.
* Parametre: ayrıştırıcı 1.865.146 (Ek 1: 1.872.650). Akışta kesin (161M + ParserS mode 2, C=1 / 37: |Δlogit| ≤ 2,9e-5).
* Çıkarım: harici Python / ayrıştırıcı / sembolik tablo YOK.

## 3. Deney (Ek 1 ile AYNI; tek fark `--symtab 2`, etiket `_st2`)
1.000 adım, aynı veri/tohumlar/lr, aynı varyantlar (`bridge`, `randproc`, `noproc_e2e` — üçü de ParserS mode 2; `lm_only`,
`v52p_zeroshot`, `bridge@oracle`). Test: `eval_p8b.py --tag _st2` (n=512/rejim); program unutma (4 rejim × 2 biçim, n=256);
yanlış etkinlik `diag_false_activation.py --model PN:p8b_bridge_st2_s{s}` (min_events=0).

## 4. Kapılar (P8b / Ek 1 ile AYNEN; TEST, 3 tohum ortalaması)
* **G8b-1:** bridge ood ≥ 80 ve ≥ lm_only + 30 ve ≥ noproc_e2e + 20.
* **G8b-2:** randproc ood ≤ bridge − 40.   **G8b-3:** bridge iid ≥ 95.
* **G8b-4:** program unutma (8 hücre ort.) ≥ −2.   **G8b-5:** diğer 5 NL alanı açık ≥ kapalı − 2, ort. ≥ kapalı − 1.
* Karar: hepsi → PASS; G8b-1 geçer, diğerlerinden biri düşer → PARTIAL; G8b-1 düşer → FAIL.
* **Erken durdurma (önceden):** tohum 0 TEST bridge ood < 40 → tohum 1–2 koşulmaz.
* İkincil (betimsel, doğrulama): kaçan olay oranı ve SWAP/COPY src1 doğruluğu (Ek 1 ile aynı döküm).
* Ek 1 ile kıyas raporlanır; Ek 2'nin Ek 1'den kötü çıkması da raporlanır (seçim yapılmaz — iki ek de ayrı kayıttır).

## 5. Kaynak
A770; Ek 1 kuyruğu bittikten hemen sonra (`run_p8b_ek2.sh`, PAUSE_QUEUE_FIX ile V5.2a Faz B bekletilir); ~3,5–4 sa.
