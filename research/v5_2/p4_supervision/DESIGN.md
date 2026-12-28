# ÇINAR V5.2 — P4: gözetim bağımlılığını azaltma — ÖN KAYIT

_Yazıldı: 2026-12-26 ~10:30 (TSİ), ana koşulardan ÖNCE. Yalnız CPU duman koşuları (6 adım, d=64, n=8; sayılar kullanılmadı ve
silindi). Değişiklikler tarihli "Ek" olur._

## 1. Soru
V5-G köprüsü (ham Python/Türkçe → 14M SWA gövde → paket → DONMUŞ V5-A çekirdeği) her eğitim programında token-düzeyi ayrıştırma
etiketi (op/yazmaç/sabit/sorgu) kullandı (CLAUDE.md §4.8: "ağır gözetim"). Ajan belgesi P4: "%10 etiketle tam gözetimli
doğruluğun ≥%90'ını korumak; sıfır etiket ayrı keşif hedefi; yalnız doğru cevabı değil doğru işlem zincirini de değerlendir;
eşit bütçeli noalign kontrolü; nihai cevap kaybının işlemci üzerinden gradyanını ölç."

## 2. Kurulum (V5-G v4c reçetesi, değişmeden)
Gövde d=192, n=4 (14,1M; 12,3M gömme), donmuş V5-A çekirdeği (`v5a_cinar_tensor_cpu_core_final_mm0_s0.pt`), `conv=1`,
`ev_w=10`, `lit_frac=0.25`, 4.000 adım, B=48, lr 2e-3, A770 XPU. Eğitim akışı tohumları 81M+, doğrulama 82M+, test 83M+
(V5-G'den ayrık); test∩eğitim program özeti sayılır.

**Etiket oranı f:** her yığında tam olarak round(f·48) program etiketli (rastgele); diğerlerinin etiketleri modele, kayba ve olay
seçimine HİÇ ulaşmaz (yalnız ham metin + nihai cevap). Not: akış sonsuz olduğundan f=0,1 ≈ 19.200 etiketli program görür.

**Etiketsiz kısım için yöntemler**
* `lab` — yok sayılır.
* `self` — modelin kendi argmax ayrıştırması sözde etiket (doğrulamasız öz-eğitim; "öğretmen distilasyonu"nun öğretmen=öğrenci hali).
* `evst` — **yürütmeyle doğrulanmış öz-eğitim:** argmax + 3 örneklenmiş ayrıştırma donmuş çekirdekte koşulur; nihai cevabı doğru
  çıkan İLK aday sözde etiket olur. Yanlış-pozitif riski: cevaplar 64 değerde, IID'de cevap=0 olasılığı %8,9 (her şey-NOP ayrıştırması
  bu programlarda "doğrulanır"); sözde etiket hassasiyeti (gerçek zincirle tam eşleşme) eğitim boyunca ölçülür.
* `final` — etiketsiz programlarda cevap CE'si yumuşak çekirdek üzerinden geri yayılır (f=0 → **noalign** kontrolü). Baş
  parametrelerinde ‖∇ cevap‖ ve ‖∇ ayrıştırma‖ kaydedilir.

## 3. Ölçütler (test, n=256 / rejim / biçim; rejimler iid, len32, len64, struct, num; Python ve Türkçe)
* `hard` cevap doğruluğu (modelin argmax paketleri, model-seçimli olaylar) — birincil; `soft` da raporlanır.
* `chain` = **doğru işlem zinciri**: tüm token'larda op, kullanılan alanlar (conv=1) ve sorgu etiketle aynı.
* `spurious` = cevap doğru ama zincir yanlış.

## 4. Koşular (öncelik sırasıyla; GPU kuyruğunun sonunda)
3 tohum: `lab f=1,0` (referans), `lab f=0,1`, `evst f=0,1`, `self f=0,1`, `final f=0,1`.
1 tohum (keşif, kapı dışı): `evst f=0,5`, `lab f=0,5`, `evst f=0,02`, `lab f=0,02`, `evst f=0`, `final f=0` (noalign).

## 5. Ön kayıtlı kapılar
M = {iid, len32} × {Python, Türkçe} `hard` ortalaması; Z = aynı hücrelerde `chain` ortalaması; 3 tohum, test.
* **Yöntem seçimi (testten değil):** f=0,1 yöntemlerinden {lab, self, evst, final} doğrulama M'si en yüksek olan.
* **G4-1** seçilen f=0,1 yönteminin M'si ≥ 0,9 × `lab f=1,0` M'si.
* **G4-2** aynı yöntemin Z'si ≥ 0,9 × `lab f=1,0` Z'si (doğru işlem zinciri korunur).
* **G4-3** (raporlanır) doğrulamanın değeri: `evst` − `self` (M); `final` gradyan oranı; sözde etiket hassasiyeti; spurious oranları;
  struct/num/len64; f=0,5 / 0,02 / 0 keşif eğrisi.
* Karar: G4-1 + G4-2 → PASS; yalnız G4-1 → PARTIAL; aksi FAIL.

## 6. Önceden bilinen sınırlar
* Sonsuz sentetik akışta "%10" hâlâ ~19K etiketli program demektir; `f=0,02` (~3.800) bu yüzden ayrıca koşulur.
* `evst` cevap etiketini kullanır (zayıf gözetim); çıkarımda cevap, oracle veya doğrulayıcı YOK.
* Olay seçimi eğitimde de etiketsiz programlar için yalnız modelin kendi kararıdır (`final`'de etiketli satırlarda oracle olay
  konumları eklenir — V5-G ile aynı; etiketsiz satırlarda eklenmez).
* Yönlendirici (router) bu kurulumda yok → "yönlendirici kullanımı" NOT RUN.

## Ek 1 — Ara etiket bağımlılığı ve yalnız-nihai-cevap öğrenme kapasitesi (2026-12-27 ~21:05, commit `0296da8`; hiçbir P4 ana koşusundan ÖNCE)
Kullanıcı talimatı: P4'te özellikle ara etiketlere bağımlılığı ve yalnız nihai cevap üzerinden öğrenme kapasitesini araştır.
§4'teki keşif koşuları (1 tohum) bu iki soru için yetersiz; yeni yöntem eklenmez, var olan koşullar 3 tohuma tamamlanır.

**Ek koşular** (§4 listesinden SONRA, aynı reçete): tohum 1 ve 2 için `evst f=0`, `final f=0` (yalnız nihai cevap; hiç ara etiket yok),
`evst f=0,02`, `lab f=0,02`. Böylece f ∈ {0; 0,02; 0,1; 1,0} 3 tohum, f=0,5 1 tohum.

**Ek ön kayıtlı ölçütler** (test, 3 tohum; M ve Z §5'teki gibi):
* **G4-F0 (yalnız-cevap kapasitesi):** f=0 yöntemlerinden {evst, final} doğrulama M'si yüksek olan seçilir (testten değil).
  PASS ⇔ M ≥ 0,5 × M(`lab f=1,0`) **ve** Z ≥ 0,5 × Z(`lab f=1,0`) (cevap doğru ama zincir yanlışsa öğrenilmiş sayılmaz).
* **G4-D (etiket bağımlılık eğrisi, raporlanır):** `lab` ve `evst` için M(f), Z(f), spurious(f); f* = M ≥ 0,9 × M(`lab f=1,0`) olan en küçük f;
  cevap sinyalinin ara etiketin yerini tutma oranı ρ(f) = (M_evst(f) − M_lab(f)) / (M_lab(1,0) − M_lab(f)), f ∈ {0,02; 0,1}.
* **G4-G (raporlanır):** `final` koşularında ‖∇ cevap‖ / ‖∇ ayrıştırma‖ (kayıtlı), `evst`'te doğrulanma oranı ve sözde etiket hassasiyeti eğitim boyunca.
* Taban (raporlanır): test cevaplarında en sık cevabın oranı (sabit-cevap tabanı) ve f=0'da eğitimsiz ayrıştırıcının M'si (ilk değerlendirme).
* §5'teki G4-1/G4-2 ve karar kuralı DEĞİŞMEZ; G4-F0 ayrı hüküm olarak raporlanır.

## Ek 2 — XPU uygulama düzeltmesi (2026-12-28 ~23:40; hiçbir P4 ana koşusu tamamlanmadan ÖNCE; yöntem/veri/kapı DEĞİŞMEDİ)
İlk kuyruk denemesinde (23:35) bütün koşular A770'te saniyeler içinde çöktü (rc=139, `AssertHandler::printMessage`;
günlükler `logs/*_xpufail2336.log`). Duman testleriyle (20 adım) iki bağımsız neden ayrıldı:
1. **Boolean / fancy indeksleme** (`safe_ce`'de `logits[m]`, `parse_loss_rows`'ta `lg[...][rows]`, `labels_from_choice`'ta `tbl[op]`):
   eski kod kanca olmadan da çöküyor. Düzeltme: float maske (seçilmeyen satır/alan etiketi −100, ağırlıklı ortalama Σw·nll/Σw) ve
   `index_select`. Eski sürümle **matematiksel olarak birebir aynı**: `tests/test_p4.py::TestP4XpuSafeLoss` (float64, 10 ondalık;
   boş küme dahil).
2. **Adım-sonu `torch.xpu.empty_cache()` kancası** (`xpu_limit/sitecustomize.py`, 161M işler için eklenmişti): yeni kodla bile
   bu 14M modelde ilk eşitlemede `UR_RESULT_ERROR_DEVICE_LOST`. Kanca olmadan dört yöntem (`lab`, `evst`, `final`, `self`) sorunsuz.
   → P4 kuyruğunda kanca KAPALI (`run_p4.sh`, PYTHONPATH temizlenir); bellek bekçisi (`mem_wait`) aynen çalışır.
Duman çıktıları `results/v5_2/p4_supervision/smoke/` altında (etiket `_xpusmoke`; özet betiği okumaz).

## Ek 3 — `evst` doğrulamasının toplu yürütülmesi (2026-12-29 ~00:40; hiçbir `evst` koşusu tamamlanmadan ÖNCE; yöntem/veri/kapı DEĞİŞMEDİ)
İlk `evst` koşusu (`p4_evst_f010_s0`, eski kod) 2,18 sn/adım ölçtü (500 adım 1.091 sn) → koşu başına ~2,4 sa, 10 `evst` koşusuyla P4 ~27 sa.
Maliyetin çoğu donmuş çekirdeğin adım başına 4 kez sırayla koşması (argmax + 3 örnek). Çekirdek satır-bağımsız olduğundan dört aday tek
toplu çağrıda koşulur (`run_choices_batched`, `evst_verify`). Doğrulama kuralı aynı: önce argmax, sonra örnekler sırayla; satır ilk
doğrulayan adayı alır. Tek fark: örnekler (n_samp − 1) her adımda çekilir (eski döngü bütün etiketsiz satırlar doğrulanınca erken
kırılıyordu) → RNG akışı farklı, dağılım aynı. Eşdeğerlik: `tests/test_p4.py::TestP4BatchedEvst` (toplu = tek tek `run_choice`;
aynı örneklerle sıralı döngüyle birebir aynı seçim, doğrulanan satırlar ve sayaç). Eski kodla başlamış `p4_evst_f010_s0` durduruldu
(günlük `logs/p4_evst_f010_s0.log` saklandı) ve kuyruğun yeniden deneme adımıyla yeni kodla baştan koştu; bütün `evst` koşuları aynı koddan.
