# ÇINAR V5.2 — P3c: V4 `code_exec` için sinirsel bilgisayar (ISA-8) — ÖN KAYIT

_Yazıldı: 2026-12-26 08:21 TSİ (dosya oluşturma zamanı; ilk REM koşusu 08:22). P3c-a'nın hiçbir eğitiminden (REM otomatı, ISA-8 W_pc) ÖNCE. P3c-b (161M LM'den ayrıştırıcı)
ayrı bir ön kayıtla, P3c-a sonuçlarından sonra yazılacak. Değişiklikler tarihli "Ek" olur._

## 0. Gerekçe
Ajan belgesi P3 hedefi: "V4 code_exec ile ortak test, en az 100 örnek/aile; OOD ≥ %50 ve eşit bütçeli kontrolden ≥ 15 puan üstünlük".
V5-F 161M: code_exec OOD %4,17 (1/24). V4 `code_exec` 4 aile: (0) `for range` + `if i % k == 0` + `else`, (1) tuple atama / takas /
`+=` / tek satır `if-else`, (2) liste filtre-toplam / çift sayısı / max−min, (3) `while x > 0` sayacı. Değerler −23..67 → 8-bit işaretli.

## 1. Önceden yapılmış doğrulamalar (eğitim YOK; bu ön kayda temel)
* Eğitim-zamanı derleyici (`isa8.compile_code`, Python `ast`; YALNIZ etiket üretimi): V4 üreticisinden 3.000 IID + 3.000 OOD örnekte
  derlenen ISA-8 programının cevabı Python ile %100 aynı. En uzun program 44 komut, en çok 156 yürütme adımı.
* DONMUŞ `core_v2_p2h4_s0` (6 bitte eğitildi) 8 bitte, 16 yazmaçta, tablolar değişmeden: ADD/SUB/ADDI 65.536/65.536, işaretli
  IF_GT/IF_EQ (MSB takası) 65.536/65.536, STORE/LOAD/SWAP/COPY 2.000/2.000 (elle W_pc ile tek düz programlar).

## 2. Mekanizma (bkz. `core8.py` başlığı — tüm yapısal önseller orada listelenir)
Öğrenilecekler: (a) REM kalan otomatı `T0 (16×2×8)`, `T (16×16×8)` = 2.304 param, rastgele başlatma; (b) ISA-8 `W_pc` (15×2×4 = 120
param, Walsh, P3a reçetesi: öğretmen zorlaması, tavlama, γ=2, `pcs_raw` kaybı). Geri kalan her şey donmuş/yapısal.

## 3. Veri ve ayrımlar
* REM: (x ∈ −128..127, m ∈ 2..8) = 1.792 çift; sabit tohumla %60 eğitim / %40 ayrık (held-out). Değerlendirme: TÜMÜ (ayrık dahil).
* W_pc eğitimi: P3a eğitim programları (n ≤ 8, 6-bit değerler 8-bit belleğe) + V4 `gen_code_exec(ood=False)` derlenmiş programları
  (eğitim tohumu 9_100_000). V4 OOD ayarları eğitimde YOK.
* Doğrulama: V4 IID tohum 9_200_000. TEST (kilitli): V4 `gen_code_exec` tohum 9_700_000, IID ve OOD, aile başına n=256
  (aileye göre reddederek örnekleme). Sızıntı denetimi: test kod metinleri ∩ eğitim kod metinleri raporlanır.

## 4. Ön kayıtlı kapılar (P3c-a; oracle paketler = derleyici çıktısı; 3 tohum: REM ve W_pc tohumları 0/1/2)
* **C1** REM: tüm 1.792 çiftte (ayrık %40 dahil) doğruluk ≥ %99,9 (3 tohum ortalaması; başarısız tohum sayısı raporlanır).
* **C2** ISA-8 W_pc: P3a kilitli test rejimlerinde (iid, it16, it32, it63, nested, nested_long, loop_in_if, seq2) her biri ≥ %99.
* **C3** Sinirsel tavan: V4 code_exec TEST, oracle paketlerle ProgramCore8 (öğrenilen REM + W_pc): her aile IID ve OOD ≥ %95; durma ≥ %99.
* Karar: C1–C3 → PASS (P3c-b ön kaydına geçilir); aksi FAIL/PARTIAL, nedeniyle raporlanır.

## 5. Sınırlar (önceden)
Bu faz yalnız YÜRÜTMEYİ ölçer; metinden paket üretimi (ayrıştırma, ad bağlama, işaretli sabit okuma, ondalık işaretli çıktı) P3c-b'dir.
Derleyici şablonları (for → SET/SET/IF*/…/ADDI/ENDIF, liste → STORE döngüsü) elle yazılmıştır ve yalnız eğitim etiketidir; P3c-b'de
ayrıştırıcının bunları token başına çoklu mikro-işlem olarak ÖĞRENMESİ gerekir. `for` sonrası döngü değişkeni Python'dan farklı
(b, b−1 değil); V4 ailelerinde gözlenmez.

## Ek 1 (2026-12-26 08:26, W_pc eğitiminden ÖNCE — ilk W_pc koşusu 08:27): REM eğitim yordamı iterasyonları
Kapılar değişmedi. Yordam sonuçlara bakılarak değişti (hepsi kayıtlı: `results/v5_2/p3c/rem*_s*.json`, `logs/rem*`):
* v1 (`rem_s0`): yalnız son kalan, mini-yığın 256, 3.000 adım, tavlama 1→12: tüm çiftler %88,2 (m=6 %67,6, m=7 %49,6; diğerleri %100).
* v2 (`rem_v2_s{0,1,2}`): tam yığın + kosinüs lr, 8.000 adım: eğitim ~%79, ayrık ~%73 (ezber; daha kötü). Tek m'li kalan otomatı
  permütasyon yapılıdır (r ↦ 2r+b, 2 tersinir); yalnız son etiketten gradyanla öğrenilmesi zor.
* v3 (`rem_v3_s{0,1,2}`): **önek-kalanı ara gözetimi** (yalnız eğitim; her MSB→LSB adımında r_k = P_k mod m), 3.000 adım, %60
  eğitim çiftleri: 3 tohumda tüm 1.792 çift (ayrık 717 dahil) %100. C1 değerlendirmesi v3 ile yapılır; v1/v2 başarısız iterasyon.
W_pc (C2/C3) eğitiminde REM tohumu = W_pc tohumu (`rem_v3_s{seed}`).

## Ek 2 (2026-12-26 08:30): derleyici `for` biçimi ve iptal edilen ilk W_pc koşuları
08:27'de başlatılan 3 W_pc koşusu ~2 dk sonra (adım 1'de; hiçbir doğrulama/test görülmeden) DURDURULDU: `for` indirgemesi
baş-artırım biçimine çevrildi (`v=a-1; L=b-1; while L>v: v+=1; gövde`), böylece blok kapanışları yalnız ENDIF olur (P3c-b'de
girinti sayımıyla üretilebilir) ve çıkıştaki `v` Python ile aynıdır. Derleyici yeniden doğrulandı (6.000 V4 örneği %100).
Ayrıca max/min döngüsünde koşul+COPY çapası argümanın sonuna alındı (token başına ≤ 4 mikro-işlem). Koşular 08:29'da yeniden başladı.
