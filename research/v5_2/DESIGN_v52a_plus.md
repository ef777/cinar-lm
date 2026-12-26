# V5.2a+ — Ön kayıt (V5.2a ana koşuları sürerken, V5.2a+ GPU eğitiminden ÖNCE yazıldı; 2026-12-26 ~04:50)

> **Durum:** V5.2a'nın ön kayıtlı deneyi (DESIGN.md) **değişmeden** sürüyor ve kendi kapılarıyla raporlanacak.
> V5.2a+ ayrı bir **geliştirme** deneyidir: tasarım kararları V5.2a pilotu ve tohum 0 eğitiminden sonra, **yalnız
> doğrulama kümesi teşhisleri ve kapsamlı mantık testleri** ile alındı. Bu belge V5.2a+ eğitimi başlamadan yazıldı.
>
> **Şeffaflık notu:** V5.2a tohum 0'ın **test** tablosu bu belgeden önce görüldü (sayı okuma zayıflığı ve Python
> IID'nin tavanda takılması orada da görünüyordu). Kararların dayandığı ölçümler aşağıda listelenen doğrulama/
> kapsamlı-test teşhisleridir; test kümesi yeni bir mimari seçimi için kullanılmadı (V5.2a+ tek bir yapılandırmayla
> koşulur, test üzerinde varyant karşılaştırması yapılmaz).

## 1. Teşhisler (yalnız doğrulama kümesi / kapsamlı testler)

| # | Bulgu | Kanıt |
|---|---|---|
| T1 | Donmuş V5-A çekirdeğinin oracle-paket hatalarının **tamamı ELSE içeren programlarda** | `diag_core.py` → `results/v5_2/v52a/diag_core_val.json` |
| T2 | Aritmetik (SET/COPY/SWAP/ADD/SUB/ADDI) 0..63'te **4096/4096 kusursuz**; öğrenilmiş karşılaştırıcı kusurlu: `IF_EQ` a==b **64/64 yanlış**, `IF_GT` 180/4096 yanlış | kapsamlı test (`train_core_v52.py: exhaustive_cmp`) |
| T3 | Kontrol yığını kanonik değil; pasif `s1` durumunun exec kapısı 0,138 (maskeli daldan %14 sızıntı) | `dump_core_tables.py` → `results/v5_2/v52a_plus/core_v5a_tables.txt` |
| T4 | Doymuş tablolar ince ayarla düzelmedi (genel iz-gözetimi; yalnız-W_cmp ± tavlama 3→12) | `logs/core_v2_*_STOPPED_s0.log` (durduruldu, silinmedi) |
| T5 | Sayı okuma (parser `imm` başı) bağlama bağlı: SET 16..63 %99, **ADDI 16..63 %0**, görülmemiş H %38–40 | `diag_num.py` → `results/v5_2/v52a/diag_num_v52a_A_bridge_pilot_s100.json` |
| T6 | Oracle paketle bile `num_held` gen %76 iken `reg` %95: okuma katmanı eğitimde cevap olmamış değerleri yazamıyor | V5.2a pilot doğrulama günlükleri |

## 2. Değişiklikler (üçü de yapısal; çıkarımda Python/ayrıştırıcı/oracle yok)

1. **Çekirdek v2** (`train_core_v52.py --reinit cf`): `W_cmp` + kontrol yığını (`W_act/W_push/W_upd/exec_head`)
   V5-A başlangıç dağılımıyla rastgele yeniden başlatılır, V5-A tavlamasıyla (inv_t 1,5→12) **iz gözetimli** öğrenilir.
   Aritmetik tablolar V5-A'dan donmuş. Veri: yalnız eğitim dağılımı (derinlik-1 IF/ELSE, L 4..16, değerler **0..15**)
   + aynı dağılım içinde karşılaştırma müfredatı (eşit/komşu çiftler sık). Tohum uzayı `SEED_CORE=7.300.000`.
   Seçim: doğrulama kümesi (oracle paket) + 0..15 kapsamlı karşılaştırma. **0..63 kapsamlı test = genelleme sınavı**
   (eğitimde 16..63 hiç yok). Çekirdek tohum s ↔ köprü tohum s. Durum boyutu değişmez (512 B).
2. **HornerReader** (`v52p_model.py`): Z₆₄ üzerinde afin-monoid sayı okuyucu + mandal; olay sabiti = mandal dağılımının
   bit marjinalleri. Sabit kısım yalnız ×10 ve Z₆₄ toplaması (yapısal önsel); başlat/devam/tut, rakam, mandal öğrenilir.
   Rakam yardımcı kaybı (rakam token'ının değeri; yalnız eğitim etiketi). Durum: 2×64 fp32 = 512 B.
3. **Ondalık çıkış kodlayıcısı**: okuma katmanı p_val yerine sabit 0/1 matrislerle onlar (0..6) + birler (0..9)
   marjinallerini görür.

Eğitim (Faz A′, `train_v52p.py`): LM 161M donmuş (sha kontrol); V5.2a Faz A köprüsünden (aynı tohum) başlatılır;
1.200 adım, B=48, aynı eğitim akış uzayı (adım indeksi +10.000; V5.2a'nın gördüğü adımlarla çakışmaz), lit_frac 0,25,
aynı negatifler. Varyantlar aynı ParserP'yi paylaşır: `bridge` (çekirdek v2), `randproc` (rastgele donmuş çekirdek).
`noproc` kontrolü V5.2a Faz A'dan (aynı LM, aynı veri; sayı okuyucu/çekirdek kullanmaz).

## 3. Kapılar (test kümesi, n=256/rejim, 3 tohum ortalaması, `gen`)

| Kapı | Ölçüt |
|---|---|
| **C1** Çekirdek | 3 çekirdek tohumunun her biri: 0..63 kapsamlı `IF_GT` ve `IF_EQ` 4096/4096 |
| **P1** IID | köprü Py **ve** TR IID ≥ %95 |
| **P2** Uzunluk | ort. len32 ≥ %85 **ve** ort. len64 ≥ %70 |
| **P3** Tavan verimi | köprü ≥ oracle-paket tavanı (çekirdek v2) − 3: IID, len32, len64 |
| **P4** Sayılar | ort. `num_arith` ≥ %80 **ve** ort. `num_held` ≥ %80 |
| **P5** Ablasyon | köprü − randproc ≥ +30 (ort. IID); köprü − noproc(V5.2a) ≥ +30 (ort. len32 ve ort. num_arith) |
| **P6** LM korunur (1 tohum, köprü AÇIK) | V5.2a A6 ile aynı ölçütler (`regress_v52a`-eşdeğeri) |

`struct` ve `len128` kapısız raporlanır. **Karar:** C1 + P1–P5 PASS → V5.2a+ yetenek iddiası `PASS`;
P6 ayrıca raporlanır. Başarısız tohum/deneme silinmez; V5.2a sonuçları ve kararları değişmez.

## Ek 1 (2026-12-26 ~05:15; çekirdek eğitimleri sürerken, YALNIZ doğrulama günlüklerine bakılarak)

Çekirdek tohum 0 500. adımda kusursuz (doğrulama %100, 0..15 kapsamlı 0 hata); **tohum 1 1.000. adımda yerel minimumda**
(tüm IF'ler ters dala: 256/256), tohum 2 yavaş iyileşiyor. Rastgele başlatılan ayrık otomat öğreniminde yerel minimum
beklenen bir optimizasyon olgusudur. **Kural:** her çekirdek tohumu s için en çok 3 başlatma (r=0,1,2; init üreteci
4242+s+1000r). Ölçüt: seçilen adımda 0..15 kapsamlı karşılaştırma 0 hata. Ölçütü sağlayan ilk başlatma seçilir; hiçbiri
sağlamazsa doğrulama skoru en iyi olan seçilir ve C1 o tohum için FAIL sayılır. **Tüm başlatmalar raporlanır**
(`results/v5_2/v52a_plus/core_v2_cf*_s*.json`, seçim: `core_select.json`). 0..63 kapsamlı test seçimde kullanılmaz.
