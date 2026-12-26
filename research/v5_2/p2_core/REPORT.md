# ÇINAR V5.2 — P2 İşlemci kararlılığı: RAPOR

_2026-12-26. Ön kayıt: `DESIGN.md` (~06:45, H4 eğitimlerinden önce). Tablolar `results/v5_2/p2_core/SUMMARY.md` dosyasından
(`summarize_p2.py`, ham JSON `p2_test_p2h4_and_refs.json`). Eğitim JSON'ları: `results/v5_2/v52a_plus/core_v2_*.json`.
Ağırlıklar: `E:\cinar_cikti\v5_2\core_v2_*.pt`._

## Hüküm: **H4 = FAIL** (Q1, Q2, Q3 başarısız). Mekanizma tek başlatmada kusursuz, ama başlatmaya karşı güvenilir değil.

| Kapı (H4, 3 tohum, TEST) | Değer | Durum |
|---|---|---|
| Q1 her tohum 0..63 kapsamlıda 0 hata | s0 0/0 · s1 861/0 · s2 797/547 (IF_GT/IF_EQ yanlış, 4096'şar) | **FAIL** |
| Q2 snap kapalı L128 ≥ 95, L1024 ≥ 85 | 72,91 ± 24,28 · 68,75 ± 27,61 | **FAIL** |
| Q3 snap açık deep / ladder / cascade ≥ 95 | 86,85 ± 19,81 · 89,32 ± 15,23 · 85,68 ± 18,75 | **FAIL** |

Başarılı başlatmada (`core_v2_p2h4_s0`, test) her şey %100:
- 0..63 kapsamlıda 0 hata.
- Rastgele programlar L128, L256 ve L1024'te snap kapalı ve açık %100.
- P1 test rejimleri iid, deep, deep_long, ladder ve cascade (derinlik 3–8, tek token'da 8 kapanış) %100.

Aynı tasarımın aday sürümü (`cand_s0`) snap kapalıyken deep %94,1, deep_long %68,0, cascade %97,3; snap açıkken %100. Karşılaştırıcı-sonuç gözetimi (H4) bu tohumda snap gereksinimini kaldırdı.

## Ne ölçüldü
- **Çekirdek:** V5-A'nın aritmetik tabloları donmuş (`W_fwd`), karşılaştırıcı `W_cmp` ve kontrol yığını `cf_stack` rastgele başlatılıp yeniden öğrenildi (2.800 öğrenilmiş parametre, eğitim CPU'da).
- **Değerlendirme yalnız oracle paketlerle yapıldı:** Ayrıştırıcı yok; bu bir yürütme tavanı ölçümü.
- **Değişmezlik ölçümü:** ELSE/ENDIF/NOP komutlarının kullanılmayan alanları rastgele dolduruldu.

## Bulgular
1. **Başarı başlatmaya bağlı.** Kusursuz çekirdek (0..63 kapsamlıda 0 hata) oranı tarifelere göre:

   | Tarife | Kusursuz / toplam |
   |---|---|
   | `cf` (yeniden başlatmalar dahil) | 2/6 |
   | `cand` | 1/3 |
   | `p2h4` | 1/3 |
   | `prod` | 0/3 |
   | `msb` | 0/3 |
   | `local` | 0/1 |
   | `eq50` | 0/1 |

   Başarılı olanların hepsi aynı başlatma tohumundan (s0) ya da bir yeniden başlatmadan (`cf_r1_s2`). Başarısızlar iki tür yerel minimuma düşüyor:
   - **Eşitlik minimumu:** IF_EQ, a==b durumlarının 64/64'ünde yanlış.
   - **Büyüktür bozulması:** IF_GT yüzlerce çiftte yanlış.
2. **Ara-sonuç gözetimi (H4) güvenilirliği artırmadı.** Gözetim eşitlik minimumunu çözdü (s1'de EQ 0 hata), ama IF_GT'yi bozdu (s1 861, s2 797 hata). Yani karşılaştırıcı durumuna anlam yüklemek tek başına yetmiyor; sorun gradyan manzarasında.
3. **Değişmezlik kusuru (önemli, kapı değil).** ELSE/ENDIF/NOP'un kullanılmayan alanları rastgele doldurulunca kusursuz çekirdekte bile rand_L128 %100'den %44,5'e, P1 deep %100'den %88,7'ye düştü. Nedeni V5-A'dan donmuş yazma kapıları: kontrol işlemleri yazmaçlardan bağımsız değil.
   - V5.2b, bu yüzden ENDIF mikro-olaylarına sabit "çağrı kuralı" paketi (alanlar 0) verir.
   - Ayrıştırıcının ürettiği ELSE paketleri parse eğitimiyle aynı kurala uyar (V5-G `--conv 1`).
4. **Snap (ayrıklaştırma) iki yönlü.** Kusursuz çekirdekte zararsız. Kusurlu çekirdeklerde rastgele uzun programları çökertiyor (ör. `cand_s1` L128: %85,9 → %7,8), ama derin yuvalamada yardımcı oluyor. V5.2b'de snap kapalı (ön kayıt).

## Başarısız ve yarım bırakılan denemeler (keşif, ön kayıt dışı; hepsi korunuyor)

| Hipotez | Sonuç |
|---|---|
| H1 eşitlik müfredatı %50 (`v2eq50_s1`) | EQ 98 hata |
| H2 karşılaştırıcı bağlama (`tie_cmp`) | Daha kötü; 1500. adımda durduruldu (`logs/core_v52b_tie_STOPPED_st1500_s*.log`) |
| H3 MSB→LSB tarama (`msb_s*`) | GT 1026–2445 hata; 0..63 genellemesi bozuldu |
| H4 (ön kayıtlı) | Yukarıda: FAIL |

Görev belgesi §15'e göre başlatma güvenilirliği çizgisi H1–H4 ile **kapatıldı**; bu yönde yeni ayar yapılmayacak.

## Sonuç ve kullanım
- **V5.2b çekirdeği:** V5.2b, tek bir çekirdek ağırlığını tüm tohumlarda kullanır. Ağırlık yalnız doğrulamayla seçilir (`v52b/DESIGN.md` Ek 1). Bu bir **mühendislik seçimidir**: P2'nin cevabı "başlatmaya karşı güvenilir değil"dir ve V5.2b raporunda aynen yazılacaktır.
- **Önerilen alternatifler (sıra önerim):**
  - **(a) Yeniden başlatma + doğrulamayla seçim protokolü.** Gözlenen başarı oranı yaklaşık 1/3; R bağımsız başlatmada başarı olasılığı 1 − (2/3)^R (R=5'te yaklaşık %87). Bu bir eğitim protokolüdür, mekanizma iddiası değildir.
  - **(b) H5: değişmezlik eğitimi.** Yazma kapılarını da öğrenilebilir yap ve kullanılmayan alanları eğitimde rastgele doldur. Hem 3. bulguyu hem çağrı kuralı bağımlılığını hedefler.
  - **(c) Karşılaştırıcıyı ayrık kısıtla (cebirsel yol).** 3 durumlu tarama geçişini öğrenilmiş permütasyon/ayrık seçim olarak parametrele (ör. Gumbel-sinkhorn); yerel minimumun kaynağı olan yumuşak karışımı ortadan kaldırır.

## Kaynak
- **CPU, 1 iş parçacığı:**
  - Koşu başına 900–1.230 saniye (`elapsed_s`).
  - P2 test değerlendirmesi (9 çekirdek × snap 0/1 + değişmezlik) yaklaşık 25 dakika (06:48 → 07:13, log zaman damgaları).
- **GPU:** kullanılmadı.
