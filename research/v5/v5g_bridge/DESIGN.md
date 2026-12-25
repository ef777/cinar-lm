# V5-G — Köprü: LM Token Akışından Öğrenilmiş İşlemciye (ÖN KAYIT)

**Tarih:** 2026-12-25 · **Dal:** `research/v5` · **Durum:** ön kayıt (sonuçlardan ÖNCE yazıldı)

## 1. Neden bu deney?

V5-F'de 161M LM içindeki `V5NeuralExecLayer` köşegen bir skaler taramadır (taşıma / yazmaç adresi / bitler arası etkileşim yok);
V5-A'daki `CinarTensorAutomatonCPU` ile **hiç bağlanmadı**. V5-A'nın `%98` ham-metin sonucu ise üç kolaylığa dayanıyordu:

1. Satırlar model DIŞINDA bölünüyordu (`stmt_ids (B, L, S)`).
2. Kelime-düzeyi özel sözlük (sayılar tek token → `ood_num %4`).
3. `ENDIF` Python'da `pass` satırı olarak yazılıyordu (gerçek Python değil).

V5.2'ye (161M LM + gerçek işlemci) geçmeden önce cevaplanması gereken soru:

> **Nedensel bir LM gövdesi, düz token akışını (ekintok, `V=64.064`) okurken, satır sınırlarını ve girintiden blok sonlarını kendisi bularak
> donmuş V5-A işlemcisini token-senkron sürebilir mi?**

## 2. Kurulum

- **Girdi:** `[SORU] <talimat>\n<program> [CEVAP]` — tek düz token dizisi. Python biçimi **gerçek girintili Python**
  (`pass` işareti yok; `ENDIF` yalnız girinti azalmasından anlaşılır). Türkçe biçim V5-A `render_turkish` (açık `BİTİR`).
- **Tokenizer:** ekintok + **rakam bölme** (her rakam ayrı token; LLaMA/Qwen tokenizer'larındaki standart uygulama). Yapısal önsel olarak belgelenir.
- **Gövde:** ÇINAR SWA blok matematiği (RMSNorm, qk-norm, RoPE, SwiGLU), `W=64` kayan pencere, nedensel. Parçalı (`C=256`) hesap → uzun dizilerde `(L,L)` maske yok.
- **İşlemci:** `v5a_cinar_tensor_cpu_core_final_mm0_s0.pt` (V5-A, `sup=final`) — **donmuş**. Her token'da bir yumuşak komut paketi
  `(p_op, p_dst, p_src1, p_src2, p_imm, ·)` üretilir ve işlemci HER token'da bir adım atar. `NOP` paketi yapısal olarak "hiçbir şey yazma, yığını değiştirme" demektir
  (`(1 − p_NOP)` kapısı; yapısal önsel, belgelenir). Sorgu yazmacı `[CEVAP]` konumunda seçilir; cevap 64 sınıflı yazmaç okumasıdır.
- **Çıkarımda:** satır bölme, ayrıştırıcı, Python, oracle YOK. Yalnız ham metin → token → model.
- **Eğitimde (yalnız eğitim):** token-düzeyi hizalama etiketleri (`parse_w`): her satırın son token'ı o satırın komutu; girinti azalmasında
  sonraki satırın ilk `k` token'ı `k` adet `ENDIF`; diğer tüm token'lar `NOP`. İz kaybı (`trace_w`) olay konumlarında.

## 3. Modeller (eşit veri, eşit adım, tek tohum → kapı geçerse 3 tohum)

| Ad | Açıklama |
|---|---|
| `bridge` | gövde + paket başları + donmuş V5-A işlemci (ana model) |
| `body_aux` | **aynı gövde + aynı hizalama etiketleri (yardımcı kayıp)**, cevap gövdeden 64-sınıf başla. İşlemci yok. Adil kontrol. |
| `bridge_noalign` | `bridge`, `parse_w = trace_w = 0` (yalnız son cevap) — hizalama gerekli mi? |
| `bridge_lit` | `bridge` + sayı okuryazarlığı: örneklerin `%25`'i `0..63` değerli programlar, bunlara **yalnız hizalama kaybı** (yürütme/cevap kaybı yok). |
| `oracle_packet` | doğru paketler (etiketlerden one-hot) → aynı donmuş işlemci. **Tavan**, eğitimsiz. |

Eğitim: `R=4`, uzunluk `4..16`, değerler `0..15`, derinlik-1 IF/ELSE, Python + Türkçe dönüşümlü.

## 4. Değerlendirme (`n=256` / rejim / biçim, son değerlendirme)

`iid` (L16) · `len32` · `len64` · `len128` · `struct` (V5-A'nın 4 görülmemiş ailesi, derinlik-2 iç içe dahil, L24) · `num` (değerler `16..63`, L16).

## 5. Ön kayıtlı kapılar

| Kapı | Ölçüt |
|---|---|
| **G1 köprü** | `bridge` Python IID ≥ 95 **ve** Türkçe IID ≥ 95 |
| **G2 uzunluk** | `bridge` len32 ≥ 85 ve len64 ≥ 70 (Python ve Türkçe ortalaması) |
| **G3 yapı** | `bridge` struct ≥ 75 (ortalama) |
| **G4 kontrol farkı** | `bridge − body_aux` ≥ +30 puan (len32 ve struct, ortalama) |
| **G5 sayı (keşif)** | `bridge_lit` num ≥ 80 — `bridge` (okuryazarlıksız) num ayrıca raporlanır |

Başarısız kapılar silinmez; ham JSON `results/v5/v5g_bridge/`, ağırlıklar `E:\cinar_cikti\v5\v5g_bridge\`.

## 6. Kapsam dışı (dürüst sınırlar)

Yazmaç sayısı OOD (R8/R16) — paket başları sabit `R_max=8` boyutlu, `r4..r7` eğitimde görülmez → bu deneyde ölçülmez.
Döngü / liste / negatif sayı (V4 `code_exec`) — **V5-G2**'nin konusu (ISA genişletmesi + eğitim-içi derleyici).

---

## Ek A — Keşif deneyi v4d (sonuçlardan ÖNCE yazıldı, 2026-12-25)

**Gözlem (v4c, tohum 0):** Python `struct`'taki kayıp tamamen eğitimde görülmemiş sözdiziminden geliyor:
ELSE'siz IF (`running_max`, `countdown_swap`) ve çift girinti azalması (`nested_clamp`, derinlik-2). Türkçe'de (açık `BİTİR`) dört aile de tavanda.

**Soru:** Gövde, girinti azalmasından `ENDIF` çıkarmayı *sözdizimi biçimi* olarak bir kez görürse (ELSE'siz IF), görülmemiş
anlamsal ailelere (koşullu maksimum, geri sayım) genelleyebilir mi? Çift azalmayı (derinlik-2) hiç görmeden çıkarabilir mi?

**Değişiklik (yalnız eğitim verisi):** Eğitim örneklerinin `%50`'sinde derinlik-1 bloklardan ELSE dalı çıkarılır (oracle ile yeniden yürütülür).
Derinlik-2 iç içe yapı eğitime **eklenmez** (held-out ailenin tanımlayıcı özelliği). Değerlendirme rejimleri ve kapılar değişmez.

**Ön kayıtlı beklenti / ölçüt (keşif, kapı değil):** Python `running_max` ve `countdown_swap` segmentasyonu ≥ %90; `nested_clamp` segmentasyonu raporlanır
(çift azalma görülmediği için düşük beklenir). Bu deney G1–G5 kapılarının yerine geçmez; ayrı satır olarak raporlanır.
