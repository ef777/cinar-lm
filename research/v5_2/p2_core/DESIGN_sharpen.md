# ÇINAR V5.2 — P2-S: çıkarım-zamanı keskinleştirme (inv_t) — ÖN KAYIT

_Yazıldı: 2026-12-26 (dosya oluşturma zamanı geçerlidir), ölçümden ÖNCE. Eğitim YOK; yalnız donmuş çekirdekler ve oracle paketleri._

## Gerekçe (P2-W ve makine-düzeyi analizden)
Çekirdeğin her kararı softmax/sigmoid(inv_t · logit). Tek-sıcak girişte argmax kararları inv_t'den BAĞIMSIZDIR (aynı ayrık makine).
Sürekli makinenin ayrık makineden sapması (sızıntı) ise exp(−inv_t · marj) ile ölçeklenir: ör. çekirdek v2'de SUB için kontrol yığınına
POP sızıntısı adım başına 3,9e-3 (inv_t = 12). Yığın satırları ve yazılmayan yazmaçlar yenilenene kadar bu sızıntılar BİRİKİR; uzun
programlardaki "çekirdek tavanı" kaybının (V5.2a len128 oracle-paket tavanı ~%71–75) kaynağı bu birikim olabilir.

## Hipotez HS
Çıkarımda inv_t'yi büyütmek (ayrık makineyi değiştirmeden) sızıntıları üstel küçültür ve uzun programlarda oracle-paket doğruluğunu
yükseltir; ayrık makine doğruysa doğruluk inv_t ile monoton artıp %100'e yaklaşır. Plato < %100 kalırsa kalan hata ayrık karar hatasıdır.

## Ölçüm
Çekirdekler: (a) V5-A `v5a_cinar_tensor_cpu_core_final_mm0_s0.pt` (V5.2a/V5-G'de kullanılan); (b) çekirdek v2 `core_v2_p2h4_s0.pt`
(V5.2a+/V5.2b/P3). Oracle paketleri (çağrı kuralı), V5.2a rejimleri (iid, len32, len64, len128, struct, num_arith, num_held) × iki biçim
program kümesi, n = 256. Ölçüt: son olaydan sonra sorgulanan yazmacın argmax değeri = hedef (`reg_`, V5.2a `bridge@oracle` ile aynı tanım).
inv_t ∈ {12 (taban), 16, 24, 32, 48}.

## Seçim ve test (doğrulama ≠ test)
Her çekirdek için inv_t YALNIZ doğrulama kümesinde (tohum V5.2a val) seçilir: 14 hücrenin ortalaması en yüksek; eşitlikte küçük inv_t.
Test (V5.2a test tohumu) bir kez: taban (12) ve seçilen inv_t.

## Kapılar
* **S1** V5-A çekirdeği: seçilen inv_t'de test len128 (Py/TR ortalaması) ≥ taban + 10 puan.
* **S2** Hiçbir çekirdekte seçilen inv_t herhangi bir test hücresini tabana göre > 1 puan düşürmez.
* Raporlanır: inv_t eğrileri (val), çekirdek v2 için aynı tablo.

## Sınırlar
Bu, çıkarım-zamanı bir hiperparametredir; daha önce kaydedilmiş ön kayıtlı V5.2a sonuçları DEĞİŞMEZ (olduğu gibi kalır). Köprülü
(LM-paketli) modellerde inv_t değişikliğinin etkisi ayrıca ölçülmeden iddia edilmez.
