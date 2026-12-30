# ÇINAR V6 — Nihai mimari önerisi (V5.2 kanıtından)

_Durum: **NİHAİ ÖNERİ** (2026-12-30 TSİ). V5.2 kuyrukları tamamlandı; it2 (FAIL), P3b (PASS) ve P4 (PASS; G4-F0 FAIL) sonuçları
ham JSON'dan işlendi, BEKLEMEDE satırı kalmadı. Bu belge bir ön kayıt DEĞİLDİR; V6 ön-eğitim ön kaydı
`research/v6/DESIGN.md`'dir ve onu değiştirmez. V6 eğitimi kullanıcı onayıyla, kullanıcı tarafından başlatılır._

## 0. İlke
Her bileşen için tek soru: **V5.2'de ön kayıtlı, 3 tohumlu, eşit bütçeli kontrollü bir kanıt var mı?** Varsa V6'ya girer; kanıt
FAIL ise girmez; kanıt PARTIAL ise sınırıyla birlikte girer ve sınırı raporda yazılır. Yeni araştırma dalı açılmaz.

## 1. İki katmanlı yapı

```
            ┌──────────────────────── V6-A: dil gövdesi (ön-eğitim, research/v6/DESIGN.md) ───────────────────────┐
 metin ──►  │ EKİN ekintok → SWA W=64 (halka tampon) + HP-SO(6) Lie [2,4] + seyrek delta hipokamp + monoid/yuva/yığın │ ──► LM çıkışı
            │ + uyarlamalı düşünme (ACT, k ölçeklenir) · sabit boyutlu durum · kesin akış motoru (P9)               │      ▲
            └──────────────────────────────────────────────┬───────────────────────────────────────────────────────┘      │ enjeksiyon
                                                           │ gizli durumlar (donmuş)                                       │ (kanıt kapılı)
            ┌──────────────────────────────────────────────▼──── V6-B: işlemci köprüsü (sonradan takılır) ───────────────┴──┐
            │ ayrıştırıcı (SWA d=256 n=2 + Horner sayı okuyucu + girinti sayacı) → komut paketleri → DONMUŞ sertifikalı    │
            │ çekirdek (ISA, yazmaç, yığın, PC) → okuma → kapı · sembol tablosu + ad-sırası işaretçisi (doğal dil)         │
            └──────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Neden ikiye ayrı: V5.2'de kanıtlanan yol "önce LM, sonra donmuş gövdeye köprü"dür (V5.2a A6 3 tohum PASS: LM birebir korunur).
Ortak eğitim Türkçe tekrarla zararsızdır (Faz B: BPB 1,6034 → 1,5964; tekrarsız 1,6116) ama gerekli değildir.

## 2. Bileşen kararları

| Bileşen | Karar | Kanıt (rapor) | Sınır |
|---|---|---|---|
| SWA W=64 + halka tampon | **GİRER** | V5-F 161M BPB 1,6034; P9 65K'da 353 MB sabit | — |
| HP-SO(6) Lie katmanları | **GİRER** | V3.2 S5 4.096 hamle %100; V5.2'de V3.2 metrikleri birebir korunur (A6) | 161M içinde 5 nesne %79,2 < V3.2 %95,8 → V6 Ek 1 (%1 sentetik V3.2 verisi, K6) |
| Seyrek delta hipokamp | **GİRER** | V5-F; P9 kesin akış | 256 token eğitimin ötesinde doyma (P9-4 FAIL) → V6 T=1024 (K3) |
| Monoid/yuva/yığın (gövde içi) | **GİRER** (V5 ile aynı) | V5-F | Sözdizimi için yeterli değil (P1: SoftStack derinlikte %0) |
| Uyarlamalı düşünme (ACT) | **GİRER** | V5-C; P6 G6-1 PASS (+28,5, eşit bütçe) | Öz-denetim (P6 G6-2) üç iterasyonda FAIL → **girmez** |
| Kesin akış motoru | **GİRER** (çıkarım) | P9-1/2/3 PASS (|Δlogit| ≤ 3,7e-5) | Python döngülü üretim 6,2 tok/s |
| V5 köşegen exec katmanı | V6-A'da **kalır** (161M ile temiz kıyas için), işlemci sayılmaz | V5-F code_exec OOD %4,2 | Gerçek yürütme V6-B'de |
| V5-B yönlendirici / P5 bileşim | **GİRMEZ** | V5-B ×3 + P5 FAIL (C4 ≤ %32,6) | — |
| Donmuş sertifikalı çekirdek (`core_v2_*`) | **GİRER** (V6-B) | P2-W W1/W2 PASS (6–32 bit 0 hata, ε_R = 0,013); P2-S oracle tavanı 14/14 %100 | Çekirdek eğitimi başlatmaya hassas (P2 H4 FAIL, P2-R 4/15) → bir kez seçilip sertifikalanır, yeniden eğitilmez |
| Ayrıştırıcı + Horner sayı okuyucu + rakam bölme | **GİRER** | V5.2a+ P1–P6 PASS (num_held 95,8; V5.2a 40) | — |
| P8a kanıt kapısı (`min_events=1`) | **GİRER, varsayılan AÇIK** (çıkarım kuralı, belgeli) | P8a PASS (NL 29,1 → 31,0 = köprü kapalı; program farkı 0,00); V5.2b ve it2'de kapıyla NL_OOD 26,67 → 29,33, k-eğrisi farkları ≥ −1 (`v52b/REPORT_it2.md` §5) | Elle kural, öğrenilmiş değil |
| Sembol tablosu + ad-sırası işaretçisi | **GİRER** | P8b Ek 2 PARTIAL: ood 84,6 ± 3,1 (işlemcisiz 26,2; rastgele 22,0) | G8b-5 FAIL; kontrollü üreteç |
| Girinti sayacı (`counter2_ctx`) | **GİRER** | P1 iterasyon 2 PASS (≥ %96, derinlik 3–8) | V5.2b'de 161M içinde Python derinlikte tohuma bağlı kısa yol (FAIL) |
| Sayım kapısı gözetimi (it2, `g → [sayım > 0]`) | **GİRMEZ** | it2 FAIL, H-it2 desteklenmedi (I1 FAIL: Python deep 72,0 ± 0,5; I2/I3 PASS; `v52b/REPORT_it2.md`) | Kısa yolu eledi (yanlış kapanış %0) ama kapı derin gerçek kapanışlarda %26–55 açık kaldı. **Önerilen (denenmedi, ayrı ön kayıt):** kapıyı token türüne bağlayan yapısal önsel (girinti birimi / satır başı), V5.2b tohum 0'ın kendiliğinden bulduğu ve her derinliğe genellenen çözüm |
| Öğrenilmiş PC + program belleği (döngü) | **GİRER** | P3a PASS (it63 %100); **P3b PASS** (161M, 3 tohum, B1–B6): eğitim ≤ 8 yineleme → it63 Py 99,9 / TR 100, iç içe / dal içi / art arda ≥ 98,2, durma %100; it32'de programsıza +89,5/+91,4, işlemcisize +82,2/+83,9; LM korunur (BPB +0,0001) | Gecikme: NL soru başına 394 → 1.921 ms (çekirdek döngüsü Python'da; V6'da toplu yürütme + kanıt kapısı); ISA sentetik; P3b ağırlıkları V5.2b kısa yolunu taşıyor (derinlik ≤ 2'de tetiklenmez) |
| ISA-8 + gerçek `code_exec` | **PARTIAL** ile girer | P3c-b: OOD 54,0 ± 5,2 (işlemcisiz 21,0), IID 77,4 < 90 | IID kapısı FAIL |
| Matematik modülleri (P7a/P7b) | Görev modülü olarak **GİRER** | P7a it2 ood_coeff 99,02; P7b Ek 1 ood_tree/coeff 100 | Sentetik; ood_sym ~%58 |
| Fizik (`hnn_dim`) | **Önsel olarak**, ayrı modül | P7c Ek 1 (boyut analizi elle) | Yasa keşfi değil; Kepler ood_ic zayıf |
| Gözetim düzeyi | **Küçük etiketli küme + yalnız-parse** (çekirdekten cevap gradyanı YOK; cevapla sözde etiket YOK) | P4 PASS: 4.000 etiketli program (f=0,02) tam gözetime eşit (M 94,08, Z 99,81; 3 tohum); G4-F0 FAIL: yalnız cevap = sabit taban; `evst`/`self` kısa yol (Z = 0), `final` cevap gradyanı ayrıştırıcıyı bozar (oran 17,6) | 14M sentetik köprüde ölçüldü; 161M köprüde ve doğal dilde etiket eğrisi ölçülmedi. Önerilen (denenmedi): çok girdili doğrulama |

## 3. Bellek bütçesi (sabit çekirdek ≤ 500 KB)
V5.2b R7: köprü dahil sabit çekirdek **409,5 KB**; işlemci durumu 576 B, program uzunluğundan bağımsız. 65K akış 353 MB sabit (P9).
V6-B aynı köprüyü kullandığı için bütçe aynı kalır. P3b ölçümü (`regress_L_s0.json`, L=256): sabit çekirdek 419.424 B + program belleği
13.260 B + PC çerçeveleri 4.052 B = 436.736 B < 512.000 B. Sembol tablosu (P8b Ek 2) eki V6-B'de aynı profille ölçülür.

## 4. Arayüz (eğitim ve çıkarım)
* **Eğitim:** token-düzeyi komut etiketleri (op/yazmaç/sabit/sorgu) yalnız sentetik görev akışında; LM ön-eğitimine görev verisi
  girmez (tek istisna V6 Ek 1: V3.2 üreteci). Çekirdekten gradyan yok (yalnız-parse eğitimi).
* **Çıkarım:** harici Python, sembolik çözücü, oracle veya doğrulayıcı YOK. İşlemci modelin içindeki donmuş sinir ağıdır; komutlar
  modelin kendi ayrıştırıcısından gelir; enjeksiyon kanıt kapısından geçer.

## 5. V6 sırası (öneri)
1. V6-A ön-eğitim (Colab A100, 8 sa; `research/v6/DESIGN.md` K1–K4, K6) — kullanıcı başlatır.
2. Yerelde V6-A ölçümleri (K2 161M karşılığı, K3 kesin akış, K4 bellek).
3. V6-B: donmuş V6-A gövdesine V5.2 köprüsü, P8b Ek 2 reçetesi, 3 tohum (K5). Ayarlar §2'de kesinleşti: sayım kapısı gözetimi
   yok (it2 FAIL); öğrenilmiş PC + program belleği var (P3b PASS); ayrıştırıcı birkaç bin etiketli programla yalnız-parse (P4);
   kanıt kapısı varsayılan açık (P8a); çekirdek adımları toplu yürütülür (P3b gecikmesi).

## 6. Açık riskler
* Tek tohumlu ön-eğitim (bütçe).
* Yalnız nihai cevaptan öğrenme yok (P4 G4-F0): doğal dil görevleri için birkaç bin etiketli örnek gerekir.
* Gecikme: P3b köprüsüyle NL soru başına 394 → 1.921 ms (çekirdek döngüsü Python'da).
* Python derin iç içe blok tohuma bağlı (V5.2b); önerilen yapısal önsel denenmedi.
* Sentetik görev dilleri: genel benchmark (HumanEval/GSM8K) iddiası yok.
* A100 gerçek hızı ölçülmedi; 8 sa bütçe sayacı aşımı engeller ama token sayısını garanti etmez.
