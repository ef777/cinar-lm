# V5.2a — V5-G Köprüsü 161M `CinarV5LM` İçinde (ÖN KAYIT)

**Yazıldı:** 2026-12-26, **herhangi bir eğitim koşusundan önce** (yalnız 6+41 adımlık mühendislik duman testi yapıldı; sonuç üretmez).
**Dal:** `research/v5.2` (V5-G kapanışı `research/v5` @ `8307aa9`). **Ağırlıklar:** yalnız `E:\cinar_cikti\v5_2\`.
**Değişmez:** `E:\cinar_cikti\v5\cinar_160m_v5.pt` (SHA-256 `006c9d03…0938`) SALT OKUNUR; her koşu başında SHA doğrulanır.
**Kapsam dışı:** 500M/V6 eğitimi; ISA genişletme (döngü/liste — V5-G2); Python sözdizimi genellemesi (V5.2b).

---

## 1. Soru

V5-G'de 14M'lik, sıfırdan eğitilmiş, göreve özel bir gövde donmuş V5-A işlemcisini kayıpsız sürdü. **Aynı reçete, gerçek Türkçe
dil modelinin (161,3M `CinarV5LM`) gizli durumlarıyla çalışır mı; cevap LM'nin kendi çıkış başından token olarak üretilir mi; ve bu
sırada LM'nin dil yetenekleri (BPB, NL, V3.2, kod, adaptif düşünme) ve sabit belleği korunur mu?**

## 2. İşlemci arayüzü (çıkarım vs eğitim)

| Aşama | Çıkarımda (etiketsiz) | Yalnız eğitimde |
|---|---|---|
| Girdi | token id'leri (program metinlerinde ekintok + **rakam bölme**; Türkçe düzyazı/NL/V3.2/kod değerlendirmesinde LM'nin yerel tokenizasyonu) | — |
| LM | 161M `CinarV5LM` ileri geçişi; 14 özellik haritası (gömme, 12 blok, düşünme çıkışı) — `lm_features`, `forward` ile birebir (test) | — |
| Parser | katman başına RMS-eşitlemeli öğrenilen karışım → 832→256 → 2 × SWA (W=64) → token başına `op(13) · dst/src1/src2(8) · imm(6 bit) · q(8)` | parse etiketleri (V5-G v4c: olay konumu, op, yazmaç, sabit, **çağrı kuralı** `conv=1`, olay ağırlığı `ev_w=10`), q etiketi cevap konumlarında |
| Olay seçimi | **yalnız modelin kendi kararı** `p_NOP < 0,5` | + etiketli olay konumları (V5-G ile aynı) |
| Çekirdek | donmuş `CinarTensorAutomatonCPU` (2.813 p, V5-A `mm0_s0`), seçilen token'larda adım; **her zaman `no_grad`** | gradyan YOK (V5-G v3a "ödül sömürüsü" bulgusu) |
| Okuma | t konumunda **yalnız ≤ t olaylarından sonraki** durum (nedensel; test) → q ile yazmaç → 64 değerli dağılım `p_val` | — |
| Enjeksiyon | `z_son += σ(kapı(a)) · MLP([p_val, a])`, sonra LM'nin **kendi** `s` + `cik` başı → cevap token'ları (`"47"` → `'4','7',[SON]`) | cevap CE (okuma + kapı; köprüde parser girdisi `detach`), kapı BCE (cevap konumu 1, diğer her yer 0) |
| Durum | çekirdek **512 B** + adaptör halka tamponu (2 blok × K/V × W=64 × 256 × bf16 = 128 KB, "attention KV" sayılır) | — |

Çıkarımda harici Python, ayrıştırıcı, sembolik çözücü, oracle **yoktur**. `bridge_on=False` iken model birebir orijinal LM'dir (test).
Yapısal önseller (açıkça): rakam bölme; NOP = kimlik; `p_NOP<0,5` sert olay eşiği; geç-füzyon (enjeksiyon son katmanda); paket sıcaklığı 6.

## 3. Varyantlar ve ablasyonlar

**Faz A — gövde DONMUŞ** (her tohumda tek süreç; LM ileri geçişi üç varyant arasında paylaşılır → birebir aynı batch'ler, eşit bütçe):

| Varyant | Parser | Çekirdek | Eğitilen kayıplar |
|---|---|---|---|
| `bridge` | Parser_P | eğitilmiş V5-A (donmuş) | Parser_P: yalnız parse · okuma/kapı: cevap CE + kapı |
| `randproc` | **aynı** Parser_P | rastgele başlatılmış (V5-A başlangıç dağılımı, tohum'a bağlı), donmuş | okuma/kapı: cevap CE + kapı |
| `noproc` | ayrı Parser_N (aynı başlangıç) | yok | parse (yardımcı) + cevap CE + kapı, okuma girdisi detach DEĞİL (V5-G `body_aux` reçetesi) |
| `oracle-paket` | — | eğitilmiş V5-A | eğitim yok: değerlendirmede köprünün paketleri etiket paketleriyle değiştirilir (aynı okuma/kapı) = **tavan** |

`bridge` ve `randproc` parser paylaşımı meşrudur: parser yalnız parse kaybıyla eğitilir ve çekirdekten bağımsızdır; fark yalnız çekirdektir.

**Faz B — kontrollü ortak eğitim** (her tohumun Faz A `bridge` ağırlığından): LM açılır (AdamW `lr_lm=1e-5`, köprü `2e-4`, 800 adım,
program B=16 + Türkçe düzyazı B=8×256 + NL negatif B=4). `replay=1`: Türkçe LM CE (köprü AÇIK tam modelden, `k_think~U{1..4}`, V5-F gibi).
`replay=0` (1 tohum, keşif): Türkçe yalnız negatif (LM kaybı yok) → unutma ölçüsü.

## 4. Veri ve sayı ayrımı

- **Eğitim programları:** V5-G v4c akışı — adım başına tek biçim (sırayla Py/TR), `L~U[4,16]`, 4 yazmaç, sabitler **0..15**, MUL/MOD yok.
- **Sayı okuryazarlığı (`lit`, %25, yalnız eğitim):** **yalnız `SET` satırları** (2–6), aritmetik yok, sabitler **16..63 \ H**. Cevap bir sabitin kopyası.
  *V5-G'den sapma:* V5-G `lit` aritmetikli 0..63 programlardı; ayrım şartı için değiştirildi.
- **H (tutulan değerler):** `{19, 26, 34, 41, 47, 53, 58, 62}` — eğitimde hiçbir girdide görülmez (cevap olarak çıkabilir).
- **Negatifler (yalnız eğitim):** Türkçe düzyazı (`temiz_tr_egitim`, rastgele 256'lık dilim) ve V4 NL QA **IID** (`ood=False`) örnekleri:
  op etiketi her yerde NOP, kapı hedefi 0. **V3.2 ve kod görevleri negatif olarak KULLANILMAZ** (kapı seçiciliği için tam bağımsız test).
- **Tohum uzayları:** eğitim `5.200.000+…`, doğrulama `6.100.000+…`, test `6.900.000+…` (rejim × biçim ayrık). Pilot eğitim tohumu `100`; ana tohumlar `0,1,2`.
  Test–doğrulama–eğitim program-hash çakışması ölçülür ve raporlanır.
- **Doğrulama kümeleri** ara izleme ve pilot kararı içindir. **Test kümeleri yalnız eğitim bittikten sonra, bir kez** değerlendirilir.

| Test rejimi | L | Değerler | Ne ölçer |
|---|---|---|---|
| `iid` | 16 | 0..15 | eğitim dağılımı |
| `len32` / `len64` / `len128` | 32 / 64 / 128 | 0..15 | uzunluk (eğitimde ≤16) |
| `struct` | 24 | 0..15 | V5-A tutulan 4 yapı ailesi (görülmemiş Python sözdizimi içerir) |
| `num_arith` | 16 | 16..63 \ H | **aritmetik genelleme**: bu değerlerle aritmetik eğitimde yok |
| `num_held` | 16 | yalnız H | **görülmemiş sabit** okuma + aritmetik |

Her rejim × biçim (Python, Türkçe) için **n=256** test, n=128 doğrulama (izlemede n=64).

## 5. Ölçütler

- **gen** (birincil): LM başından cevap — öğretmen zorlamalı tüm cevap token'ları + `[SON]` doğru ⟺ açgözlü üretim tam eşleşmesi
  (değerlendirmede 32 örnek/biçim gerçek açgözlü üretimle karşılaştırılır; uyum raporlanır).
- **reg**: `[CEVAP]` konumunda `p_val` argmax'ı (V5-G ile kıyaslanabilir; yalnız çekirdekli varyantlar).
- **seg**: modelin seçtiği olay konumları == etiketli olaylar (tam eşleşme).
- **LM gerileme paketi** (taban = orijinal 161M, aynı kod/aynı örnekler, eşleştirilmiş): Türkçe BPB kanonik (`val_bpb_olc`, 24×8×256, V5-F ile
  kıyaslanabilir) + genişletilmiş (96×8×256, val[0:196.608]); NL_OOD (`n=50`/alan); `k_think∈{0,1,2,4}` NL_OOD (`n=25`/alan); V3.2
  (`run_v32_regression_check`, 9 metrik); kod paketi IID/OOD (`n=24`/alan); kapı etkinliği (Türkçe val'de ortalama kapı, olay oranı).
- **Bellek:** `memory_profile(256)` + akış `L∈{1.024, 4.096, 16.384, 65.536}` (gerçek Türkçe val token'ları, `C=256`, B=1, köprü AÇIK ve KAPALI):
  tepe VRAM, prefill/decode hızı. Ek (kapısız): `len64` testinin 64 örneği/biçim akış modunda (256'lık parçalar) gen doğruluğu.
- Faz B izleme BPB dilimi `val[600.000:]` (test BPB dilimiyle çakışmaz).

## 6. Pilot (yalnız doğrulama kümeleri) ve sabit kararlar

- Sabit: `d_a=256`, `n_a=2`, `lr=1e-3` AdamW (cosine, 100 ısınma, %5 taban), B=48, `ev_w=10`, `conv=1`, `lit_frac=0,25`,
  negatif 8 Türkçe + 8 NL / adım, varyant başına ayrı gradyan kırpma (1,0), bf16 autocast.
- **Pilot:** eğitim tohumu 100, **2.500 adım**, her 250 adımda doğrulama (n=64). Ana koşular aynı ayarla 2.500 adım.
- **Tek izinli geri dönüş (önceden ilan):** pilotun 2.500. adımında doğrulama köprü IID gen (Py ve TR) < %90 ise adaptör `n_a=4` ile ikinci pilot
  (3.000 adım) koşulur ve ana koşular ondan ne çıkarsa onunla yapılır. Başka mimari değişiklik yapılmaz; yapılırsa raporda "ön kayıt dışı" diye işaretlenir.
- **Faz B tek geri dönüş:** tohum 0'ın 200. adımında izleme BPB > başlangıç + 0,03 ise tüm Faz B koşuları `lr_lm=3e-6` ile yeniden başlatılır.

## 7. Başarı kriterleri (test kümeleri, 3 tohum ortalaması, aksi belirtilmedikçe `gen`)

| Kapı | Ölçüt |
|---|---|
| **A1** IID | köprü Py **ve** TR IID ≥ %95 |
| **A2** Uzunluk | ort.(Py,TR) len32 ≥ %85 **ve** len64 ≥ %70 |
| **A3** Tavan verimi | köprü ≥ oracle-paket tavanı − 3 puan: IID, len32, len64 (her biri ort.(Py,TR)) |
| **A4** Sayılar | ort. `num_arith` ≥ %80 **ve** ort. `num_held` ≥ %80 |
| **A5** Ablasyon | köprü − noproc ≥ +30 (ort. len32 **ve** ort. num_arith); köprü − randproc ≥ +30 (ort. IID) |
| **A6** LM korunur (Faz A, köprü AÇIK vs taban) | BPB_kanonik ≤ taban + 0,005; NL_OOD ort. ≥ taban − 3; V3.2 9-metrik ort. ≥ taban − 3; kod IID ort. ve OOD ort. ≥ taban − 3; her `k∈{0,1,2,4}` ≥ taban − 3 |
| **A7** Bellek | sabit çekirdek (`fixed_core_bytes`, köprü dahil) < 500 KB (512.000 B); akış tepe VRAM `L=65.536` ≤ `L=1.024` × 1,01 (köprü AÇIK) |
| **B1** Ortak eğitim + tekrar (3 tohum) | köprü Py **ve** TR IID ≥ %95; BPB_kanonik ≤ **1,635**; NL_OOD ort., V3.2 ort., kod IID ort. ≥ taban − 3 |

`struct` raporlanır, **kapısı yoktur** (V5-G G3 bilinen FAIL; V5.2b hedefi). Beklenti: Python struct < %75.
**Karar:** A1–A7 ve B1 PASS → `PASS`. A1–A5 PASS, A6/A7/B1'den biri FAIL → `PARTIAL`. A1–A5'ten biri FAIL → `FAIL`.
**V5.2a "başarılı" (V5.2b tasarımı yazılır) = A1–A7 PASS** (Faz A çekirdek iddiaları); B1 ek iddiadır.

## 8. Hesap planı (A770, tek iş)

Pilot ~60 dk · Faz A 3×~60 dk · test + gerileme değerlendirmesi ~25 dk/model · Faz B 4×~30 dk · akış ~15 dk → toplam ~9–10 saat GPU.

## 9. Önceden bilinen riskler

- Donmuş 161M özellikleri rakam bölünmüş program metnini (eğitim dağılımı dışı) iyi temsil etmeyebilir → adaptör telafi eder mi pilotta görülür.
- Geç füzyon: işlemci sonucu LM katmanlarına geri girmez, yalnız çıkış başına eklenir (Faz B'de LM uyum sağlayabilir).
- Kapı NL/kod/V3.2 `[CEVAP]` konumlarında açılırsa gerileme olur (A6 bunu ölçer; kod/V3.2 negatif olarak görülmedi).
- LM'nin akış modu hipokamp/monoid/yığın katmanlarını parça-yerel işler; uzun programlarda akış doğruluğu tam ileri geçişten düşebilir (kapısız raporlanır).

## Ek B — V5.2b tasarımı

_(Yalnız A1–A7 PASS olursa, sonuçlardan sonra eklenecek.)_
