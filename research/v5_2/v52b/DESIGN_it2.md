# ÇINAR V5.2b İTERASYON 2 — Sayım kapısı ara gözetimi: ÖN KAYIT

_Yazıldı: 2026-12-27 ~20:40 TSİ (commit `b6be92d`), herhangi bir iterasyon-2 eğitiminden ÖNCE. Sonuçlara bakılarak değiştirilmez; değişiklik tarihli "Ek" olur._

## 0. Açıklama (iterasyon, test-sonrası)
Bu iterasyon, ön kayıtlı V5.2b'nin TEST sonucu (**FAIL**; `REPORT.md`) görüldükten sonra tasarlandı. Tasarım kararı yalnız
**doğrulama kümesindeki teşhise** dayanır (`diag_count.py`, `results/v5_2/v52b/diag_count_val_python*.json`):
* IndentScan sayaçları (c, p) ve "+1" girinti eylemi eğitimde görülmemiş derinliklerde (≥3) üç tohumda %100 doğru.
* Gerçek kapanışlarda (sayım ≥ 1) sayım üç tohumda %100 doğru.
* Hata yalnız **yanlış kapanış**: kapanış olmayan girinti-birimi token'larında, p − c ≥ 2 iken (eğitimde girinti token'larında p − c ≤ 1).
* Mekanizma: girinti token'larında (p − c = 1, eğitimde de görülen durum) tohum 0 sıfırı **kapıyla** üretiyor (kapı kapalı %100);
  tohum 1 ve 2 kapıyı %76–78 kapatıyor, kalanını **sabit kaydırmayla** sıfırlıyor (tohum 1: −2, tohum 2: −1). İki çözüm de eğitim
  verisine eşit uyuyor; yalnız kapı çözümü daha büyük p − c farklarına genelliyor (kaydırma çözümü p − c > |kaydırma| olunca bozulur).

Ön kayıtlı V5.2b hükmü (FAIL) bu iterasyondan bağımsızdır ve değişmez.

## 1. Hipotez
**H-it2:** Sayım kapısı `g` mevcut sayım etiketinden doğrudan gözetilirse (g → [sayım > 0]), sayım-0 token'larında sıfırı kapıyla
üretmek zorunlu olur; kaydırma kısa yolu elenir ve Python'da derinlik 3–8 tohumdan bağımsız çözülür.

## 2. Tek değişiklik
* Kayıp: V5.2b parse kaybına `cnt_gate_w · BCE(g_t, [cnt_t > 0])` eklenir; ağırlık V5.2b sayım kaybıyla aynı (`cnt > 0` token'larında 10,
  diğerlerinde 1), `cnt ≥ 0` maskesi. **`cnt_gate_w = 1,0`** (tek değer, tarama yok). Hem pozitif hem negatif batch'lerde, üç parser
  varyantında (bridge/randproc ortak parser, noproc ayrı parser) aynı.
* Hedef, zaten var olan `cnt` etiketinden türetilir: yeni bilgi veya yeni etiket yok. Çıkarım değişmez (etiketsiz; kapı modelin kendisi).
* Diğer her şey V5.2b ile aynı: mimari, veri, başlangıç `v52p_A_bridge_s{seed}`, 1.200 adım, B=48, lr, çekirdek `core_v2_p2h4_s0`,
  tohum 0/1/2, A770 tek iş. Etiket: `--tag _it2`. Bellek ayarı: adım başı `torch.xpu.empty_cache()` (sayısal etkisi yok).

## 3. Değerlendirme
* **Birincil: yeni bağımsız test kümesi `test2`** (V5.2a rejimleri taban 11.000.000, iç içe rejimler taban 11.500.000; eğitim,
  doğrulama ve eski testten ayrık — `tests/test_v52b.py::test_test2_split_is_new`). Rejimler, n ve varyantlar V5.2b §4 ile aynı.
* İkincil: eski `test` kümesi (V5.2b ile doğrudan kıyas için; görüldüğü için birincil değil).
* Mekanizma: `diag_count.py` doğrulama kümesinde (n=24/rejim, Python deep + cascade).

## 4. Ön kayıtlı kapılar (test2, 3 tohum ortalaması, Py ve TR ayrı)
* **R1–R7:** V5.2b DESIGN §5 ile **aynı eşikler ve aynı karar kuralı** (R5 dahil, değiştirilmez).
* **I1 (tohum sağlamlığı, hipotezin doğrudan testi):** Python `deep`, `ladder`, `cascade`, `deep_held` **her tohumda ayrı ayrı** ≥ %90.
* **I2 (mekanizma, doğrulama):** her tohumda yanlış kapanış oranı (sayım-0 token'larında tahmin > 0; deep + cascade) < %0,5.
* **I3 (gerileme yok):** Python ve Türkçe `iid`, `len128`, `num_held` 3 tohum ortalaması V5.2b'den en çok 2 puan düşük.
* **R6:** tohum 0 için `regress_v52a.py --model V:0 --tag _it2`.
* **Hüküm:** R1–R7 kuralı V5.2b ile aynı (PASS / PARTIAL / FAIL). Hipotez H-it2: I1 ve I2 PASS → **desteklendi**; aksi → desteklenmedi.

## 5. Raporlanacak ama kapı olmayan (test sonrası eklendiği için)
* Normalize ablasyon: (bridge − noproc) / (oracle − noproc), `deep` için. V5.2b'de Türkçe `noproc` `deep` %60,9 olduğu için R5'in
  `deep − noproc ≥ 40` eşiği Türkçede en çok 39,1 puanlık farka izin veriyordu. Bu gözlem test sonrası yapıldı; R5 değiştirilmez.

## 6. Sıra
GPU kuyruğunda P3b → P4 → V5.2b doğrulama eğrisinden **sonra** (`run_v52b_it2.sh`, `queue_v52b_val_done.txt` bekler). Tahmini süre:
3 × (~1,8 sa eğitim + ~45 dk test2 + ~45 dk test) + ~1 sa R6 ≈ 8,5 sa.

## Ek 1 — sıra (2026-12-27 ~21:05, commit `0296da8`; herhangi bir iterasyon-2 eğitiminden ÖNCE)
Kullanıcı talimatıyla sıra değişti: iterasyon 2, V5.2b kuyruğundan hemen sonra ve **P3b'den önce** koşar (`queue_v52b_done.txt` bekler).
Gerekçe: P3b başlangıç ağırlıkları kısa yolu taşıyor (`diag_count_p3b_val_python.json`). P3b'ye aktarım kuralı `DESIGN_P3b.md` Ek 2'de:
I1 ve I2 PASS ise P3b `v52b_bridge_it2_s{seed}` + `--cnt_gate_w 1.0` ile, aksi halde ön kayıtlı haliyle koşar. Bu raporun kapıları ve
değerlendirmesi değişmez.

## Ek 2 — P8a kanıt kapısıyla LM korunumu (raporlanır; 2026-12-27 ~21:30, iterasyon-2 eğitiminden ÖNCE)
V5.2b R6 tohum 0'da FAIL çıktı (`REPORT.md` §6): `nl_vars` 28 → 14 (n=25), `k2` −4,0. Aynı düşüş V5.2a/V5.2a+ köprülerinde görülmüş ve
P8a "kanıt kapısı" (işlemci en az bir komut yürütmediyse enjeksiyon yok; `min_events=1`, eğitimsiz, belgeli kural) ile kapanmıştı.
V5.2b arka ucunda bu kapı bağlı değildi; şimdi çıkarım bayrağı olarak bağlandı (varsayılan 0 → V5.2b ve it2 birincil ölçümleri birebir).
Ek ölçüm: `regress_v52a.py --model V:0 [--tag _it2] --min_events 1` (V5.2b ve it2, tohum 0). **Kapı değildir**; R6 birincil hükmü
`min_events=0` ile kalır. Program rejimlerinde kapının etkisi P8a'da 0,00 ölçülmüştü; V5.2b için ayrıca ölçülmez.

