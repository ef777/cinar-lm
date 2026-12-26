# ÇINAR V5.2 — P1 Hiyerarşik Sinirsel Sözdizimi: ÖN KAYIT (küçük pilot)

_Yazıldı: 2026-12-26 ~06:10 TSİ, herhangi bir P1 eğitiminden ÖNCE. Bu belge sonuçlara bakılarak değiştirilmez; değişiklik gerekirse ayrı "Ek" olarak tarihli eklenir._

## 0. Bağlam ve teşhis (V5.2a doğrulama kümesi, `diag_seg_struct_v52a_A_bridge_s0_python.json`)
V5.2a köprüsünde Python `struct` segmentasyonu ailelere göre: `running_max` %100, `countdown_swap` %100, `parity_acc` %100,
**`nested_clamp` %0** (çift girinti azalması: ikinci `ENDIF` kaçırılıyor, sahte `ELSE` üretiliyor). Ayrıca ekintok girintiyi
derinlik başına AYRI tek token yapar (`'   '`=259, `'       '`=261, `'           '`=263, …): derinlik-3+ girinti token'ı eğitimde hiç görülmez.
Sorun iki katmanlı: (i) temsil bileşimsel değil, (ii) "kaç blok kapandı" bilgisi sayma gerektirir.

## 1. Hipotez
H-P1: Girinti bileşimsel birimlerle temsil edildiğinde (tokenizer işlemi), **Z_D üzerinde öğrenilmiş ötelemeli iki sayaç**
(satır girintisi `c`, önceki satır girintisi `p`) ve **öteleme-eşdeğişimli fark okuması** (`n = max(0, p − c − s)`, `s` öğrenilmiş küçük öteleme karışımı)
eğitimde görülen derinlik (1–2) ve blok uzunluğundan (1–4) çok daha uzun bloklara (5–32) ve derinliklere (3–8) geneller; düz SWA,
daha geniş veri kapsamlı düz SWA ve V4 tarzı yumuşak yığın (SoftStack) genellemez.

Matematik (her token t, D=16):
* Eylemler (öğrenilmiş): `a_t = softmax(W_a f_t)` ∈ {koru, sıfırla, +1} (c için), `l_t = σ(w_l·f_t)` (p ← c mandalı),
  `g_t = σ(w_g·f_t)` (sayım kapısı), `s_t = softmax(W_s f_t)` ∈ {−2..+2} (öteleme karışımı).
* `p_t = l_t c_{t−1} + (1−l_t) p_{t−1}`; `c_t = a_keep c_{t−1} + a_reset δ_0 + a_inc S c_{t−1}` (S: doygun öteleme).
* `Δ_t(k) = Σ_j p_t(j+k) c_t(j)` (dağılımların korelasyonu, k ∈ [−15,15]); `m_t = Σ_s s_t(s)·shift_s(Δ_t)`;
  `n_t(0) = Σ_{k≤0} m_t(k)`, `n_t(k) = m_t(k)` (k ≥ 1); sayım dağılımı `q_t = g_t n_t + (1−g_t) δ_0`.
* **Yapısal önsel (açıkça):** sayaçların Z_D üzerinde öteleme cebiri ve fark okuması elle seçilmiş mimaridir (Horner okuyucu gibi);
  hangi token'ın sıfırladığı / artırdığı / mandalladığı ve `else` düzeltmesi **öğrenilir**. Hiçbir token kimliği kodda yazılı değildir.
* `counter` varyantında eylem başları yalnız yerel özellikleri görür: `f_t = [e_t, e_{t−1}]` (token gömmeleri; "yerel denetleyici önseli").
  `counter_ctx` ablasyonu: `f_t = [h_t, e_t, e_{t−1}]` (bağlamsal gövde çıktısı da) — önselin gerekip gerekmediğini ölçer.

## 2. Tokenizer işlemi ve olay kuralı (yeni, V5.2a/V5.2a+ kuralından AYRI)
* **Girinti birimleri:** her satırın baştaki girintisi 4-boşluk birimlerine bölünür ve her birim ekintok `'    '` (id 260) token'ı olur;
  satırın geri kalanı `DigitTokenizer` ile (rakamlar ayrı) kodlanır. Çözme (decode) metni birebir geri verir. Bu bir tokenizer
  işlemidir (rakam bölme gibi), açıkça raporlanır.
* **Çoklu ENDIF tek token'da:** bir satırdan önce kapanan blok sayısı `n` (0..15), satırın **ilk girinti-olmayan token'ına** sayım
  etiketi olarak yazılır (print satırı dahil: örtük kapanış). Bu token girintinin tamamını görmüş olduğundan nedenseldir. Çekirdek
  tarafında (161M entegrasyonu) bu, aynı token'da `n` adet ENDIF mikro-adımı olarak yürütülür (öğrenilmiş olay döngüsü:
  mikro-adım j'nin paketi `P(n>j)·ENDIF + (1−P(n>j))·NOP`).
* Satır işlemleri (SET/…/IF/ELSE) önceki gibi satırın `\n` (veya `:\n`) token'ında.

## 3. Veri (ayrık tohum uzayları; yalnız Python — Türkçe açık `BİTİR` ile V5.2a'da zaten %100)
Program üreteci `p1_data.py` (sürüm `p1-v1`): yuvalanmış IF/ELSE blokları; bir "omurga" IF zinciri hedef derinliğe ulaşır,
her blokta `b` satır (biri omurga, diğerleri basit atama 0..15 veya ek kardeş IF), ELSE olasılığı 0,5.

| Rejim | Derinlik | Blok uzunluğu | Rol |
|---|---|---|---|
| `train` | 1–2 | 1–4 | eğitim (tohum `8_100_000 + …`) |
| `iid` | 1–2 | 1–4 | görülen yapı (val `8_200_000`, test `8_300_000`) |
| `long_block` | 1–2 | 5–32 | yeni blok uzunluğu |
| `deep` | 3–8 | 1–4 | yeni derinlik |
| `deep_long` | 3–8 | 5–12 | ikisi birden |
| `ladder` | 3–6 | 1–3 | yeni anlamsal aile: else-if merdiveni (her IF bir öncekinin ELSE'inde) |
| `cascade` | 3–8 | 1–4 | çoklu-ENDIF: omurga her blokta son satır, tüm bloklar tek token'da kapanır (sayım = 3..8, eğitimde en çok 2) |
| `train_cov` | 1–3 | 1–8 | YALNIZ `flat_cov` veri-kapsamı kontrolü eğitimi |

Test n=256/rejim, doğrulama n=128/rejim (mimari/seçim kararları yalnız doğrulamada; bu pilotta seçim yok, son adım raporlanır).
Sızıntı denetimi: program hash'i ile eğitim/doğrulama/test kesişimi raporlanır.

## 4. Varyantlar (eşit gövde, eşit adım, eşit parti; parametre sayıları raporlanır)
Ortak gövde: sıfırdan küçük SWA (d=128, n=3, h=4, W=64; ÇINAR `SwaBlock` matematiği), op başı (13 sınıf) ve sayım başı.
Kompakt sözlük (verimlilik): eğitim rejimlerinden toplanan kapalı token kümesi → yerel indeks; test kümesinde bilinmeyen token sayısı raporlanır.

1. `flat` — op ve sayım başları `[h_t, e_t, e_{t−1}]` üzerinde (V5.2a tarzı).
2. `flat_cov` — `flat`, `train_cov` verisiyle (değişken/geniş veri kapsamı kontrolü; test derinlikleri 4–8 yine görülmemiş).
3. `softstack` — gövde + token başına V4 `CinarSoftStack` denklemleriyle yumuşak yığın (GRU denetleyici, K=16 yuva, NOOP/PUSH/POP/UPDATE),
   başlar `[h_t, ctrl_t, r0_t, r1_t, e_t, e_{t−1}]`.
4. `counter` — gövde + IndentScan (yerel eylem başları), sayım = IndentScan çıktısı.
5. `counter_ctx` — `counter`, eylem başları `[h_t, e_t, e_{t−1}]` görür.
6. `rule` — eğitimsiz ayrık yığın/sayaç önseli (token kimlikleri elle: `\n`-sonlu token sıfırlar, id 260 artırır, `el` başlangıcı −1);
   yalnız sözdizimi üst sınırı referansı, öğrenme iddiası YOK.

Eğitim: 1500 adım, B=24, AdamW lr 2e-3 (ısınma 100), olay ağırlığı `ev_w=10` (op≠NOP veya sayım>0 olan token'lar),
tohumlar 0,1,2; CPU (GPU ön kayıtlı V5.2a kuyruğunda meşgul; küçük pilot). Bütçe tahmini: koşu başına ~10–20 dk, toplam < 5 saat CPU.

## 5. Ölçütler
* **seg_exact**: programdaki tüm token'larda op argmax ve sayım argmax etiketle aynı (program başına %).
* ENDIF olay precision/recall (sayım-ağırlıklı), op olay precision/recall.
* Gerçek sayım değerine göre sayım doğruluğu (n=0..8) — derinlik genelleme eğrisi.
* Nihai yürütme ve oracle tavanı: bu pilotta **NOT RUN** (çekirdeğin derinlik >4 yığını P2'de doğrulanacak); 161M entegrasyonunda ölçülecek.

## 6. Ön kayıtlı kapılar (test, 3 tohum ortalaması, `counter` varyantı)
* **K1**: `iid` seg_exact ≥ %95.
* **K2**: `long_block`, `deep`, `deep_long`, `ladder`, `cascade` her biri seg_exact ≥ %90.
* **K3**: `deep` seg_exact'ta `counter` − `flat` ≥ 20 puan ve `counter` − `flat_cov` ≥ 20 puan.
* Karar: K1–K3 hepsi → PASS (161M entegrasyonuna geç); K1 ve K3 ama K2 kısmi → PARTIAL; aksi FAIL (teşhis, yeni ek tasarım).
* `counter_ctx`, `softstack`, `rule` kapı dışı; karşılaştırma için raporlanır.

## Ek 1 (2026-12-26 06:22, sonuç GÖRÜLMEDEN; yalnız eğitim kayıpları görülmüştü)
Ölçülen süre ön tahminin ~3 katı (5 paralel CPU işi + GPU besleyicisi çekişmesi): `softstack` ~4 s/adım (~100 dk/koşu), `flat_cov` ~3,4 s/adım.
CPU 5-saat sınırına uymak için **`softstack` yalnız tohum 0** ile koşulur (kapı dışı karşılaştırma varyantı; tablolarda tohum sayısı
gösterilir). Kapı varyantları (`counter`, `flat`, `flat_cov`) ve `counter_ctx` 3 tohumda kalır. Kapılar ve değerlendirme değişmedi.

## Ek 2 (2026-12-26 06:40) — v2 iterasyonu (TEST GÖRÜLMEDEN; yalnız doğrulama ara noktası görüldü)
**Görülen (doğrulama, n=64, 500. adım, tohum 0):** `counter` tüm rejimlerde %0 (iid dahil); `flat` ve `counter_ctx` iid/long_block %100, deep/ladder/cascade %0.
**Yapıcı kontrol:** IndentScan denetleyici ağırlıkları elle ayarlandığında (yerel özellikler: `\n`-sonlu token → mandal+sıfırla,
birim → +1, satırın ilk token'ı → kapı, `el` → −1) 6 rejimin hepsinde 32/32 tam doğru (derinlik 3–8, tek token'da 8 ENDIF dahil)
→ mekanizma matematiği doğru; v1 başarısızlığı **optimizasyon** (yerel) ve **kısa yol** (`counter_ctx`: +1/+2 ötelemesiyle sayaçları atlar).
**v2 değişiklikleri:** (a) sayaçlara ara gözetim (YALNIZ eğitim): `c` = satır başından beri girinti birimi sayısı, `p` = önceki satırın
girintisi (NLL, ağırlık 1); (b) öteleme kümesi {−2, −1, 0} (pozitif öteleme yok). Varyantlar `counter2`, `counter2_ctx`; diğer her şey aynı.
v1 sonuçları ön kayıtlı ilk koşu olarak aynen raporlanır; v2 ikinci iterasyondur. Kapılar K1–K3 `counter2` için aynı eşiklerle
değerlendirilir ve "iterasyon 2" olarak etiketlenir. Kaynak: v2 3 tohum, CPU (boşta öncelik).
