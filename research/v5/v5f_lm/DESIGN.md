# ÇINAR V5-F — Tek Dil Modeline Cerrahi Entegrasyon ve Gerçek O(1) Akış (DESIGN.md)

**Tarih:** 2026-12-24  
**Dal:** `research/v5`  
**Konum:** `research/v5/v5f_lm/`  
**Donanım:** Intel Arc A770 16 GB XPU (`bf16`)

---

## 1. Cerrahi Aşılama ve Sıfır-Bozulma İlkesi

`CinarV5LM`, `CinarV4LM` ve `CinarV3.2`'nin birebir üst kümesidir (`strict=False` ile tüm `150M V3.2` ve `160M V4` ağırlıkları 1-e-1 yüklenir; mevcut ağırlıklar salt okunur kalır, yeni ağırlıklar yalnız `E:\cinar_cikti\v5\` dizinine kaydedilir):

- **Korunan V3.2/V4 Çekirdekleri:** `Anchored HP-SO(6)` ($\det=+1$), `Hippocampus`, `SWAX (W=64)`, `MonoidSlotCore`, `NeuralSoftStackLayer`, `LatentRecurrentRefiner`.
- **Cerrahi V5 Eklentileri (sıfıra yakın kapalı rezidüel kapı `gate_bias = -3.0` ile 0. adımda BPB bozulması ~0):**
  1. `V5NeuralExecLayer` (**V5-A**): Katman 4'te öğrenilebilir 4-yazmaç × 6-bit diferansiyellenebilir ikili durum taraması (**+224 Byte** dinamik durum!).
  2. `V5SparseOperatorRouterLayer` (**V5-B**): Katman 8'de görev-ID'siz **gerçek Top-1 koşullu seyrek yönlendirici** (çıkarımda token başına yalnız 1 uzman çalışır, **+128 Byte** sabit durum!).
  3. `AdaptiveLatentRefiner` (**V5-C**): Mevcut `LatentRecurrentRefiner` ağırlıklarını birebir koruyarak öğrenilmiş ACT durma başlığı + sıfır-parametreli Sabit-Nokta erken durma ekler (`k=0/1/2/4/8` + adaptif mod!).
- **Bölüm 8 Gerçek $O(1)$ Halka-Tamponlu Akış Motoru (`stream_forward`):**
  - SWA katmanları için sabit `(B, h, W=64, dh)` halka-tamponu (ring-buffer) KV önbelleği + `C=256` parçalı prefill; hiçbir zaman `(L, L)` yoğun dikkat maskesi ayırmaz!
  - `L = 256, 1024, 4096, 16384, 65536` uzunluklarının tamamında **sabit VRAM** ile çalışır!

## 2. Aşamalı Doğrulama Planı (Önce 22M Ablasyon, Yalnız Olumlu Kanıtta 160M!)

1. **22M Kontrollü Ablasyonlar (`train_v5f_small.py`, `d=256, n=6, V=64,064`, eşit bütçe):**
   - `transformer` (eşit bütçeli tam-dikkat Transformer kontrolü),
   - `cinar_v4` (V4 referansı),
   - `cinar_v5_exec` (`V4 + V5NeuralExecLayer`),
   - `cinar_v5_full` (`V4 + V5NeuralExecLayer + V5SparseOperatorRouter + AdaptiveLatentRefiner`).
   - Değerlendirme: Temiz Türkçe `val_BPB`, 6-alan NL (kısayolu düzeltilmiş `nl_graph` dahil!), `code_exec` (IID & OOD), bellek ve hız!
2. **160M Cerrahi Entegrasyon (`train_v5f_160m.py` -> `E:\cinar_cikti\v5\cinar_160m_v5.pt`):**
   - Başlangıç: Salt okunur `E:\cinar_cikti\cinar_150m_v4_code.pt` (160.51M) → adım-0 BPB & regresyon doğrulaması.
   - Faz 1 (Isınma — Donmuş Gövde): Yalnız yeni V5 katmanları + adaptif durma başlığı eğitilir.
   - Faz 2 (Diferansiyel LR Ortak Eğitim + Güçlü Replay):
     - `%25` Temiz Türkçe düz metin (BPB koruması $\le +2\%$),
     - `%25` V3.2 `5N-4h` + `yazmaç` + 6-alan V4 NL replay (V3.2 geri kazanımı!),
     - `%50` Kod (`code_exec` ağırlıklı! + `code_gen`, `code_algo`, `code_fix`) + sentetik matematik (`linear_eq`).
   - Kabul Kapıları (Önceden Kayıtlı):
     - Türkçe `val_BPB`: V4-Code (`1.6033`) / V4-SFT (`1.5934`) karşısında $\le +2\%$ ($\le 1.635$).
     - V3.2 Geri Kazanımı: `5N-4h` $\ge 75\%$ (V4-Code `66.7%` idi) ve `yazmaç` $\ge 35\%$ (V4-Code `20%` idi).
     - `code_exec`: V4-Code'a (`IID 30%, OOD 10%`) göre anlamlı sıçrama!
     - Bellek Kapısı: `L=256` toplam durum $\le 1.25\times$ V4 (`2.96 MB`), sabit çekirdek $\le 500$ KB!
