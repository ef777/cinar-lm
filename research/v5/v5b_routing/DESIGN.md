# ÇINAR V5-B — Compositional Multi-Operator Routing (DESIGN.md)

**Tarih:** 2026-12-24  
**Dal:** `research/v5`  
**Konum:** `research/v5/v5b_routing/`  
**Donanım:** Intel Arc A770 16 GB XPU (`xpu`)

---

## 1. Hipotez ve Matematiksel Gerekçe

V4'teki P4-v2 ortak modelinde tekil operatörler (permütasyon $S_n$, geometri $SO(3)$, aritmetik $\mathbb{Z}_m$) ayrı görevlerde çalışmış ancak aynı bağlamda **görev etiketi (task-ID) olmadan** ardışık 3–16 operatörlük çapraz-alan bileşimlerine (*compositional OOD*) tabi tutulmamıştı. Ayrıca V4'ün dense soft-gate yaklaşımı her token'da **tüm** uzmanları çalıştırıp çıkışları ağırlıklandırıyordu — bu gerçek seyrek yürütme (*conditional sparse dispatch*) değildir.

### Matematiksel Temel: Ayrık Cebirsel Dilim + Öğrenilmiş Çapraz-Alan Kuplajı
Ortak sabit boyutlu latent durum vektörümüz yalnız **32 float (128 Byte!)**:
$$S = [s_{\text{perm}} \in S^{15},\; s_{\text{geom}} \in S^{7},\; s_{\text{arith}} \in (S^1)^4] \in \mathbb{R}^{32}$$
Dört uzman aynı durum uzayına farklı geometrik dönüşümler uygular:
1. **Uzman 0 (`OrthogonalExpert`, $m=16$):** $s_{\text{perm}} \leftarrow H(v) H(u) s_{\text{perm}} \in SO(16)$ ($\det=+1$, norm sürüklenmesi sıfır; diğer dilimler değişmez).
2. **Uzman 1 (`OrthogonalExpert`, $m=8$):** $s_{\text{geom}} \leftarrow H(v) H(u) s_{\text{geom}} \in SO(8)$ ($\det=+1$, 3B küp/yönelim uzayı; diğer dilimler değişmez).
3. **Uzman 2 (`ModularCircleExpert`, $k=4$):** $s_{\text{arith}} \in (S^1)^4$ üzerinde çok-ölçekli $SO(2)^4$ dönüşleri + sıfırlama kapısı (norm sürüklenmesi sıfır).
4. **Uzman 3 (`CrossDomainCouplingExpert`, $d=32$):** Tüm 3 dilimi okuyup koşullu çapraz-alan geçişi (`XFLOW`) yazar ve her dilimi yeniden kendi manifolduna normalize eder.

### Gerçek Seyrek Yürütme (True Conditional Sparse Dispatch)
- **Eğitim:** Straight-Through Top-1 (`w = one_hot(argmax) - p.detach() + p`) + yük dengeleme kaybı $L_{\text{bal}} = 4 \sum_e (\bar{p}_e - 1/4)^2$ + token entropi keskinleştirmesi. **Görev etiketi veya oracle yönlendirme KESİNLİKLE YOKTUR!**
- **Çıkarım (`eval()`):** `cinar_sparse_topk` her token'da yalnız seçilen uzmanı çağırır (`expert_calls_per_tok = 1.00`), oysa `cinar_dense_soft` her token'da 4 uzmanı birden çağırır (`4.00`). Hem çağrı sayısı hem gerçek duvar saati (`eval_wall_ms`) ayrı ölçülür.

---

## 2. Veri Üreticisi, Bağımsız Oracle ve OOD Protokolü

- **4 Cebirsel Aile (`compositional_tasks.py`):** `PERM` ($S_4$ yer değiştirme), `GEOM` ($SO(3)$ 90° küp dönüşü), `ARITH` ($\mathbb{Z}_{16}$ modüler aritmetik), `XFLOW` (bir alandaki duruma bağlı olarak diğer alanı güncelleyen çapraz tetikleyiciler).
- **Sıkı Eğitim/Test Ayrımı:**
  - **Train / IID:** En fazla **2** operatör ailesi ve kısa diziler (`L = 4..12`).
  - **OOD Rejimleri (`n = 512` / rejim, ayrık tohum aralıkları):**
    1. `ood_single_long` ($L=32$ tekil aile — tekil beceride gerileme $\le 5$ puan kapısı),
    2. `ood_comp3` (3 farklı aile + `XFLOW`),
    3. `ood_comp4` (4 aile — hedef kabul kapısı: **$\ge 80\%$**),
    4. `ood_comp8` (8 segmentli uzun bileşim),
    5. `ood_comp16` (16 segmentli aşırı uzun bileşim).
- **Kontroller (Eşit Bütçe):**
  1. `cinar_sparse_topk` (gerçek top-1 conditional dispatch, `128 B` state),
  2. `cinar_dense_soft` (V4 tarzı dense soft gate, `128 B` state),
  3. `ffn_moe` (klasik 4 generic MLP uzmanlı Top-1 FFN-MoE, `192 B` state),
  4. `transformer` (eşit parametreli XPU-native causal Transformer, `O(L)` KV önbelleği).
- **Nedensel Müdahale (Causal Intervention):** Çıkarımda her uzman $e \in \{0,1,2,3\}$ tek tek devre dışı bırakılarak (`ablate_expert=e`) `ood_comp4` üzerindeki doğruluk düşüşü + $4\times 4$ `router_confusion` matrisi ölçülür.
