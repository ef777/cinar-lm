# ÇINAR V5.2 — P3a Programlanabilirlik (çekirdek pilotu): ÖN KAYIT

_Yazıldı: 2026-12-26 ~07:30 TSİ, herhangi bir P3 eğitiminden ÖNCE (saatler kuyruk günlüğüne göre düzeltildi: ana koşular 07:53:15). Değişiklikler tarihli "Ek" olarak eklenir._

## 1. Soru
Token-senkron çekirdek her satırı bir kez yürütür; döngüler (satır ≠ adım) bu yüzden çözülemez (V5-F `code_exec` %4,2'nin bir nedeni).
**Hipotez H-P3:** Döngü = koşullu blok + **çerçeveye bağlı geri kenar**. Çekirdeğe (i) sınırlı program belleği, (ii) program belleği üzerinde
simpleks **program sayacı** (PC), (iii) kontrol çerçevelerine itildikleri adresi ve döngü bitini kaydetme eklenir; PC'nin eylemi
(ilerle / çerçeve adresine geri atla) **öğrenilmiş** bir otomatondur. Bu yapı, eğitimde ≤8 yinelemeyle öğrenilip 16/32/63 yinelemeye,
iç içe döngülere ve dallar içindeki döngülere genellenir.

## 2. Mekanizma (çıkarım; oracle yok)
* ISA: V5-A ISA + paket alanı `loop ∈ {0,1}` (yalnız `IF_GT`/`IF_EQ` için anlamlı: `while a > b:` ≡ `IF_GT` + loop=1). Yeni işlem kodu YOK;
  döngü kapanışı sıradan `ENDIF`'tir (Python'da girinti azalması; Türkçe `BİTİR`) → V5.2b sayım başı değişmeden kullanılabilir.
* Durum: yazmaç bitleri M (R×6×2), yığın çerçeveleri cf (K×4) + **adres** fa (K×(N+1)) + **döngü biti** fl (K×2), PC p ∈ Δ^{N+1}
  (N program yuvası + 1 DUR yuvası). N=48, K=12 → sabit durum (fp32) ≈ 6 KB (raporlanır).
* Her iç adım: getir (paket = pᵀ·Bellek, yumuşak) → V5.2b çekirdek adımı (donmuş: aritmetik, karşılaştırıcı, yığın eylemleri) →
  PC eylemi `π = softmax(it · W_pc[op] · ctx)`, `ctx = [exec, 1−exec] ⊗ [loop_top, 1−loop_top]` (exec: adım ÖNCESİ VE-monoidi etkinliği),
  `p' = π_ilerle · Kaydır(p) + π_atla · fa_top`. İtmede `fa ← p`, `fl ← paket.loop`. DUR yuvası soğurucu (paket boş).
* **Yapısal önseller (açıkça):** Kaydır(+1) matrisi; itmede adres/döngü bitinin çerçeveye yazılması; atlama hedefinin tepe çerçeve adresi
  olması; DUR soğurucu yuvası; sınırlı bellek N ve iç adım sınırı S. **Öğrenilen:** `W_pc` (13×2×4 = 104 parametre, rastgele başlatma).
  Aritmetik/karşılaştırıcı/yığın satırları DOĞRULAMAYLA seçilen V5.2b çekirdeğinden (Ek 1, `core_select_val.json`) donmuş.
* Bu pilot yalnız çekirdektir: paketler oracle (etiket) paketleridir. LM köprüsü P3b'dir (ayrı ön kayıt).

## 3. Veri (R=6 yazmaç, Z_64; değerler 0..15, sayaç sınırları ayrıca)
Aileler: `cnt_up` (a=n; i=0; while a>i: gövde; i+=1), `cnt_down` (c=n; z=0; while c>z: gövde; c−=1), `sub_while`
(x; t; k=0; while x>t: x−=adım; k+=1), `loop_if` (döngü gövdesinde faz sayacı + IF_EQ/ELSE; `code_exec` tür-0'ın ISA karşılığı).
Gövde: 1–3 basit işlem (SET/COPY/SWAP/ADD/SUB/ADDI) yalnız veri yazmaçlarında (döngü sonlanır). Ön/son ek 0–2 basit işlem.
Eğitime ayrıca %25 döngüsüz V5.2a tipi program (loop=0 çerçeveler atlamamalı).
* **Eğitim:** yineleme n ∈ 1..8, döngü derinliği 1, döngü dal içinde değil. Tohum uzayı `8_400_000`.
* **Doğrulama** `8_500_000`, **test** `8_600_000` (ayrık; sızıntı denetimi raporlanır).
* Test rejimleri (n=256 / rejim): `iid` (n 1..8), `it16` (9..16), `it32` (17..32), `it63` (33..63), `zero` (n=0),
  `nested` (dış 1..4 × iç 1..4), `nested_long` (dış 5..8 × iç 5..8), `loop_in_if` (döngü bir IF/ELSE kolunda; kol doğru/yanlış), `seq2`
  (ardışık iki döngü), `noloop` (V5.2a `iid` programları, loop=0).

## 4. Eğitim
`W_pc` yalnız; Adam lr 1e-2, 400 adım, B=32; kayıp = son yazmaç bit NLL (tüm yazmaçlar) + PC gözetimi (her iç adımda oracle PC'sine CE;
ağırlık 1). İç adım bütçesi eğitimde `oracle_adım + 8`. Tohum 0/1/2 (W_pc başlatma). CPU, 1–2 iş parçacığı.
**Kontroller (eşit veri):** `nopc` (aynı çekirdek, tek geçiş — mevcut V5.2 davranışı, döngü gövdesi bir kez), `gru_think`
(GRU d=96 paketleri okur + S düşünme adımı, son durumdan sorgulanan yazmaç değeri; aynı eğitim adımı/batch).
Ek ablasyon (raporlanır, kapı değil): `final_only` (PC gözetimi 0).

## 5. Ön kayıtlı kapılar (TEST, 3 tohum ortalaması; çıkarım iç adım sınırı S = 2·oracle_adım + 32)
* **L1** `iid` ≥ %99 ve `noloop` ≥ (aynı çekirdeğin tek-geçiş `noloop` doğruluğu) − 1.
* **L2** `it16`, `it32`, `it63` her biri ≥ %95.
* **L3** `zero`, `nested`, `nested_long`, `loop_in_if`, `seq2` her biri ≥ %95.
* **L4** Durma: tüm rejimlerde programların ≥ %99'u S içinde DUR yuvasına ulaşır (p_DUR > 0,5); sonlanmama oranı raporlanır.
* **L5** Kontroller: `it32`'de program çekirdeği − `nopc` ≥ 50 ve − `gru_think` ≥ 30.
* Karar: L1–L5 → PASS (P3b: 161M köprü); L1, L2, L4 PASS ve L3 veya L5'ten biri → PARTIAL; aksi FAIL.

## Ek 1 (2026-12-26 ~07:40, eğitim ve test ÖNCESİ) — sorgu yazmacı ve keskinleştirme
* **Ölçüm (yalnız doğrulama, n=32/rejim, elle kurulmuş W_pc ile mekanizma denetimi):** PC'nin doğrusal karışımı yığın itmesindeki yumuşak
  kütle kaybını biriktiriyordu (aktif kütle 0,996 → 0,94; it63 %62,5). PC'ye **yeniden normalleştirme + üstel keskinleştirme**
  `p ← p^γ / Σ p^γ` (γ=2; simpleks üzerinde softmax(γ·log p)) eklendi → elle kurulmuş W_pc tüm rejimlerde %100. Bu bir yapısal önseldir
  (işlemden bağımsız; tüm durum güncellemelerindeki softmax keskinleştirmesinin PC karşılığı). Öğrenilen kısım değişmedi (W_pc).
* Aynı ölçümde rastgele sorgu yazmacı (6 yazmaçtan) programların büyük kısmını döngüye duyarsız yapıyordu (`nopc` %47–90) → L5 anlamsız.
  **Sorgu artık en dış döngünün gövdesinde yazılan bir yazmaçtır** (`loop_written`; döngüsüz programlarda rastgele) ve **döngü gövdesi
  işlemleri birikimlidir** (ADDI d,d,c · ADD d,d,s · SUB d,d,s · SWAP; SET/COPY yalnız ön/son ekte) — idempotent gövdeler tek geçişle aynı
  sonucu veriyordu (`nopc` %25–68 sorgu düzeltmesinden sonra bile). Gövdenin ilk işlemi her zaman ADDI d,d,c (c ≥ 1); döngü SONRASI
  ek işlem yok (sorgu yazmacının üzerine yazıyordu; ön ek 0–2 işlem kalır). Kapılar değişmedi.

## Ek 2 (2026-12-26 ~07:50, ana koşulardan ÖNCE — 07:53:15) — öğretmen zorlaması, Walsh parametrelemesi, yeni kilitli test
* **Duman/keşif koşuları (tohum 99, 20–60 adım):** (i) serbest koşan PC ile rastgele `W_pc` öğrenmedi (PC kaybı ~3–9; tek hata tüm izi bozar).
  (ii) **Öğretmen zorlaması** (eğitimde getirme oracle PC'sinden; YALNIZ eğitim etiketi; çıkarımda PC serbest) ile 60 adımda doğrulamada
  iid/it16/it32/it63/zero/seq2/noloop %100, ama `nested` %25, `loop_in_if` %37,5. Teşhis: tablo `W_pc[op, bağlam]`'ın eğitimde görülmeyen
  (işlem, bağlam) hücreleri (ör. döngü başı `IF_GT` bir döngü çerçevesi içinde ya da etkisiz dalda) rastgele başlangıçta kalır.
* **Değişiklik (iterasyon 2):** bağlam bağımlılığı çok-doğrusal (Walsh) açılım: `logit = W₀[op] + W_e[op]·e + W_l[op]·l + W_el[op]·e·l`,
  etkileşim terimleri SIFIRDAN başlar (veri bir etkileşimi göstermedikçe işlemin temel davranışı geçerli; Occam önseli). Parametre sayısı aynı (104).
  Tablo sürümü `--param table` olarak korunur ve raporlanır.
* PC kaybı yeniden normalleştirme ÖNCESİ karışım üzerinde (`pcs_raw`): aksi halde boş hedefe (kök çerçeve) atlamanın kütle kaybı
  normalleştirmeyle silinir ve döngü başı `IF_GT` hiç gradyan almaz (duman koşusunda ağırlıklar ≈0 → iç içe döngüde %50 atlama).
* **Test sızıntısı notu:** duman koşuları test kümesini (tohum 8_600_000, n=16) de yazdırdı. O küme "yanmış" sayılır (`test_burned`);
  nihai P3a ölçümü YENİ kilitli test tohumuyla (`8_700_000`) yapılır. Keşif koşuları artık `--no_test 1` kullanır.
* Ana koşular: `pc` (Walsh, öğretmen zorlaması) · `final_only` (Walsh, PC etiketi yok, serbest PC) · `pc_table` (iterasyon-1 tablosu, ablasyon) ·
  `gru` · `nopc`; tohum 0/1/2; 400 adım. Kapılar değişmedi.
