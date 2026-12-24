# ÇINAR V5-D — Matematiksel Muhakeme ve Semantic ProtoCE (DESIGN.md)

**Tarih:** 2026-12-24  
**Dal:** `research/v5`  
**Konum:** `research/v5/v5d_math/`  
**Donanım:** Intel Arc A770 16 GB XPU (`xpu`)

---

## 1. Kapsam ve Bilimsel Sınırlar

Bu pilot, **doğrusal denklem çözme** (`linear_eq`, $ax + b = cx + d$, alan/sıfıra-bölme koşulu dahil: benzersiz çözüm vs sonsuz çözüm vs çözümsüz!) ve **polinom cebirsel eşdeğerlik** (`poly_equiv`, iki açık/çarpanlı polinom ifadesinin aynı kanonik polinom olup olmadığı + yakın sahte negatifler!) görevlerini tek bir düşük bellekli sinir modelinde **Semantic ProtoCE** ile test eder.
- **Bağımsız Doğrulayıcı:** Kesin rasyonel / katsayı polinom kanonizasyonu **yalnız veri üretimi ve değerlendirmede** kullanılır; çıkarımda sıfır harici araç/SymPy vardır!
- **Sentetik Sınır Beyanı:** Bu pilot kontrollü cebirsel yapı genellemesini (görülmemiş katsayılar, görülmemiş değişken sembolleri, görülmemiş terim sırası/dağılma ağacı) ölçer; MATH/GSM8K genel matematik başarısı iddia etmez.

## 2. Semantic ProtoCE Hipotezi

Standart çapraz entropi (CE) ile eğitilen modeller yüzeysel sözdizimini ezberler: örneğin `2*(x+3) + x` ile `3*x + 6` arasındaki yapısal eşdeğerliği görülmemiş sembollerde (`y, z, t, u`) ve görülmemiş katsayılarda kaybeder.
- **Semantic ProtoCE:** İfade kodlayıcısının latent temsili $z(e) \in S^{d-1}$ üzerinde:
  1. **Eşdeğer İfadeler (Pozitif Çiftler):** Aynı kanonik çözüme/polinoma sahip farklı sözdizimsel formlar (`2*(x+3)` ve `2*x+6`, ya da `3*x - 5 = x + 7` ve `2*x = 12`) aynı birim küre prototipine çekilir (cosine similarity $\to 1$).
  2. **Yakın Sahte Negatifler (Hard Negatives):** Tek bir işaret/katsayı/parantez farkıyla eşdeğerliği bozulan ifadeler (`2*(x+3)` vs `2*x+3`, veya `2*x + 4 = 2*x + 5` [çözümsüz] vs `2*x + 4 = 2*x + 4` [sonsuz]) zıt yönlere itilir!
- **Kontroller:**
  1. `cinar_semantic_proto` (Semantic ProtoCE + cebirsel katsayı-toplayıcı sabit durumlu mimari, XPU-native),
  2. `cinar_ce_only` (aynı mimari, $\lambda_{\text{proto}} = 0$ ablasyonu!),
  3. `transformer_math` (eşit parametreli XPU-native Transformer kontrolü).

## 3. Sıkı OOD Bölünmesi (`n = 512` / rejim)
- **Train:** Değişkenler `{x, a}`, katsayılar `[-5, 5]`, 2–3 terimli ifadeler.
- **OOD-Symbol (`ood_sym`):** Görülmemiş değişken adları `{m, n, p, q, u, v}`.
- **OOD-Coeff (`ood_coeff`):** Görülmemiş katsayı büyüklükleri `[-12..-6] ∪ [6..12]`.
- **OOD-Tree (`ood_tree`):** Görülmemiş 4–5 terimli iç içe dağılma ve yeniden sıralanmış denklem ağaçları!
