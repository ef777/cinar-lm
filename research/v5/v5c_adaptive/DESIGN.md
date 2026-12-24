# ÇINAR V5-C — Adaptif Gizli Düşünme ve Durma (DESIGN.md)

**Tarih:** 2026-12-24  
**Dal:** `research/v5`  
**Konum:** `research/v5/v5c_adaptive/`  
**Donanım:** Intel Arc A770 16 GB XPU (`xpu`)

---

## 1. V4 `k=1` Platosunun Matematiksel Teşhisi

V4 160M LM'de `k_think = 0 / 1 / 4` OOD doğruluğu `%4.67 / %30.67 / %30.67` ile **`k=1` noktasında tam plato** yaptı. Buna karşılık V4 P5 graf muhakemecisinde tekrarlı adımlar `+50` puan sıçrama vermişti. Bu çelişkinin üç temel matematiksel nedeni vardır:

1. **Girdi Çapalaması Eksikliği (Input-Anchoring Failure):** Saf tekrarlı güncelleme $h_{t+1} = h_t + g(h_t) \odot f(h_t)$ orijinal problem yapısını ($x_0$, kenar/kısıt matrisi) her adımda yeniden enjekte etmezse gizli durum $t \ge 2$'de problem kısıtlarından sürüklenir (drift).
2. **Sabit Derinlik Eğitimi (Fixed-$k$ Degeneracy):** Eğitimde yalnız sabit $k=1$ (veya tek bir küçük $k$) görülürse ağ 1 adımda doğrudan sınıflandırma kısayolu öğrenir ve $T_\theta$ bir sabit-nokta (*contractive fixed-point*) operatörü olmak yerine tek atımlık projeksiyon olur; $t > 1$ için ya kapı sıfırlanır (plato) ya da aşırı düşünme (*overthinking*) ile doğruluk çöker.
3. **Yerel Mesaj İletimi Çap Alt Sınırı (Diameter Lower Bound):** Çapı $D$ olan bir grafta en kısa yol (*Bellman-Ford*) veya kısıt yayılımı (*constraint propagation*) problemi, yerel komşuluk operatörleriyle $\Omega(D)$ iterasyon gerektirir. $k < D$ durumunda bilgi kaynaktan hedefe fiziksel olarak ulaşamaz!

---

## 2. Mimari Tasarım ve Adaptif Durma Alternatifleri

### A. Paylaşılan Girdi-Çapalı Tekrarlı Operatör (`CinarAdaptiveGraphReasoner`)
- Her düğüm $v \in \{1..N\}$ için girdi özelliği $x_v$ (kaynak/hedef/başlangıç değeri) + komşuluk/kısıt tensörü $E \in \mathbb{R}^{N \times N \times d_e}$ sabit kalır.
- Gizli düğüm durumu $H^{(0)} = \phi(x)$ her düşünme adımında ($t = 1 \dots K_{\max}$) **aynı paylaşılan** operatörle güncellenir:
  $$H^{(t)} = \text{LayerNorm}\Big(H^{(t-1)} + \alpha_t \odot \text{MsgUpdate}(H^{(t-1)}, x, E)\Big)$$
  - **Önemli:** Geçmiş gizli adımlar çıkarımda **saklanmaz** ($O(N \cdot d)$ in-place sabit bellek!).
- **Eğitim:**
  - **Rastgele Derinlik + Ara Adım Süpervizyonu:** Her batch'te rastgele $k \sim [1, K_{\text{train}}]$ ve ara adım kayıpları ($\sum_{t} w_t \mathcal{L}(H^{(t)}, y)$) ile operatörün hem hızlı yakınsaması hem de $t > d^*$ için **idempotent** ($H^{(t+1)} \approx H^{(t)}$) kalması sağlanır (*overthinking* önlenir!).

### B. Üç Durma Mekanizması (Çıkarımda SIFIR Oracle Durma!)
1. **`cinar_fixed_k`:** Sabit adım sayısı $k \in \{0, 1, 2, 4, 8, 16, 32, 64\}$ — tam doğruluk/FLOP/gecikme eğrisi!
2. **`cinar_act` (Öğrenilmiş ACT Halting Head):** Her adımda $h_t = \sigma(w_h^\top \text{pool}(H^{(t)}, q))$ durma olasılığı üretilir; Graves ACT ağırlıklı çıkış + hesaplama bütçesi cezası $\tau \cdot \mathbb{E}[k_{\text{used}}]$. Çıkarımda kümülatif olasılık $1 - \epsilon$ eşiğini geçtiği anda döngü **gerçekten durur** (gerçek FLOP ve duvar saati tasarrufu!).
3. **`cinar_fp_halt` (Sabit-Nokta + Entropi Tabanlı Durma):** Sıfır ek durma parametresi! Çıkış entropisi $H(p^{(t)}) < \epsilon_H$ **VE** göreli gizli durum değişimi $\|H^{(t)} - H^{(t-1)}\|_2 / (\|H^{(t)}\|_2 + 10^{-6}) < \epsilon_\Delta$ sağlandığında döngüyü keser.
4. **`fixed_depth_ctrl` (Eşit Ortalama Hesaplamalı Kontrol):** Sabit $L=4$ katmanlı, paylaşımsız (non-recurrent) derin mesaj-iletim/Transformer kontrolü — adaptif modelin ortalama adım sayısı $\bar{k} \approx 4$ iken aynı ortalama hesaplamada adil karşılaştırma!

---

## 3. Görev Aileleri ve Sıkı OOD Bölünmesi

İki bağımsız problem ailesi (`research/v5/v5c_adaptive/tasks.py`):
1. **En Kısa Yol (`shortest_path`):** Yönsüz/yönlü grafta `(src, dst)` en kısa yol uzunluğu $d \in \{0..15\}$ veya ulaşılamaz (`16`).
   - **Train:** $N \in [6, 10]$, gerçek mesafe $d \in \{0, 1, 2, 3, 4\}$ veya ulaşılamaz.
   - **Eval Easy (`iid_easy`):** $N \in [6, 10]$, $d \in \{1, 2\}$ (erken durma testi!).
   - **Eval Hard OOD (`ood_d6_10`):** $N \in [12, 18]$, $d \in \{6, 7, 8, 9, 10\}$ (eğitimde hiç görülmemiş derinlik!).
   - **Eval Extreme OOD (`ood_d12_16`):** $N \in [18, 24]$, $d \in \{12, 13, 14, 15\}$.
2. **Çok Adımlı Kısıt Yayılımı (`constraint_prop`):** Kısmi atamalı ikili kısıt grafında (`u == v` veya `u != v`) sorgu düğümü $q$'nun zorunlu değeri (`0`, `1`) veya çelişki (`2` — tek uzunluklu çelişkili döngü!).
   - **Train:** Zincir/graf derinliği $d \in [1, 4]$, $N \in [6, 10]$.
   - **Eval Easy (`iid_easy`):** $d \in [1, 2]$.
   - **Eval Hard OOD (`ood_d6_10`):** $d \in [6, 10]$, $N \in [12, 18]$.
   - **Eval Extreme OOD (`ood_d12_16`):** $d \in [12, 16]$, $N \in [18, 24]$.

## 4. Önceden Kayıtlı Kabul Kapıları (Preregistered)
- **Zor OOD Kazanımı:** `k > 1` (`k=16/32`) ile `k=1` arasında tekrarlanabilir **$\ge +10$ yüzde puan** kazanım (3 bağımsız tohum!).
- **Adaptif Tasarruf:** `cinar_act` ve/veya `cinar_fp_halt`, `iid_easy` rejiminde `ood_d12_16` rejimine göre istatistiksel olarak anlamlı biçimde **daha az ortalama adım ($\bar{k}_{\text{easy}} < \bar{k}_{\text{hard}}$)** kullanırken doğruluğu koruyacak.
- **Overthinking Kontrolü:** `k=64` doğruluğu `k=16` doğruluğuna göre $\le 3$ puan düşmeli (idempotent sabit-nokta kanıtı!).
- **Eşit Hesaplama Karşılaştırması:** Adaptif model, aynı ortalama hesaplama bütçesindeki `fixed_depth_ctrl` modelini zor OOD'de açık ara geçmeli.
