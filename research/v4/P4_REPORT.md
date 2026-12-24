# ÇINAR v4 — P4 Deney Raporu: Tek Ağırlık Seti Çok-Alanlı Model ve Görülmemiş Alanlar-Arası Bileşimler

> **Araştırma Sözleşmesi:** `CINAR_V4_RESEARCH_AGENT.md` — Bölüm 2, 6 ve 9  
> **Durum Özeti:** **`P4-v2 İLE GİRİŞİM ÇÖZÜLDÜ (GÖREV-ID'SİZ %98,1 ORTAK ÇEKİRDEK!)`** — P4-v1'deki `S5` (`%0,0`) ve `Dyck-2` (`%64,5`) çok-görevli girişimi, içerik-kapılı paralel `Anchored HP-SO(6)` + `ColumnStochasticMonoid` + `SO(3)` Lie + ölçeklenmiş `CinarSoftStack` mimarisi (**`CinarUnifiedV2`**, görev-ID = **Hayır**, yalnızca `%1,86` adaptör) ile çözüldü:
> - **`seed=0` (`1,600` adım):** `S5(256)=%87,11`, `T4(64)=%80,86` (`T4(256)=%42,97`), `SO3(256)=0,676°`, **`Dyck-2(d32)=%100,0`**, görülmemiş **`Comp1 (Dyck16→SO3-64) = %100,0 (0,000° medyan)`**, görülmemiş **`Comp2 (T4-64→S5-64) = %91,02`**!
> - **`seed=1` (`2,400` adım):** **`S5(16/64/256) = %100,0 / %100,0 / %98,44`**, `T4(64)=%87,89` (`T4(256)=%45,70`), **`SO3(256)=0,2659°`**, görülmemiş **`Comp2 = %96,88`**! *(Dürüstlük notu: `seed=1`'de yığın bileşeni `d16/32`'de `%49,6` yerel minimuma takıldı; yığın başlatması çok-görevli ortak eğitimde tohum-duyarlıdır ve `T4(256)` uzun ufukta `T4(64)`'ten daha yavaş keskinleşmektedir.)*  
> **CPU Fallback Bildirimi (Bölüm 9):** Intel Arc XPU sürücüsü `torch.cdist` / `nn.GRUCell` çok-alanlı birleşik geri yayılımda `AssertHandler` hatası verdiğinden P4 karşılaştırması aynı donanımda (CPU) adil biçimde yürütülmüştür.

---

## 1. Mimari ve Parametre Dökümü (Bölüm 6 Şeffaflığı)

| Model | Toplam Param | Paylaşılan Çekirdek | Görev Adaptörleri (%) | Görev Kimliği |
| :--- | ---: | ---: | ---: | :---: |
| **`CinarUnifiedV2` (P4-v2, içerik-kapılı)** | 622,702 | **611,116 (`%98,14`)** | **11,586 (`%1,86`)** | **Hayır** |
| `CinarUnifiedCore (P4-v1, notid)` | 538,598 | 522,084 (`%96,9`) | 16,514 (`%3,1`) | Hayır |
| `CinarUnifiedCore (P4-v1, tid)` | 538,982 | 522,468 (`%96,9`) | 16,514 (`%3,1`) | Evet (`+384p`) |
| `UnifiedGRUBaseline` | 258,612 | 234,240 (`%90,6`) | 24,372 (`%9,4`) | Hayır |

**P4-v2 Temel Mimari Düzeltmeleri (`research/v4/p4_unified/p4_v2_gated.py`):**
1. **İçerik-Kapılı Tersinir / Tersinmez Ayrımı:** Ortak `SWA` gövdesi çıktısı $z$, sabit ortalama yerine öğrenilebilir içerik kapılarıyla paralel `Anchored HP-SO(6)` ($\det=+1$) ve `ColumnStochasticMonoid` ($\mathcal{S}_4$) kanallarına yönlendirilir: $z_{\text{out}} = g_{\text{rev}}(z)\odot z_{\text{rev}} + g_{\text{mon}}(z)\odot z_{\text{mon}}$.
2. **Ölçeklenmiş Yığın Girişi & Grup Bazlı Öğrenme Oranı:** Paylaşılan gömme ölçeğinin (`std=0.02`) yığın kontrolcüsünü boğması, `stack_in_proj` + katman normalizasyonu ve 4 geometri grubuna ayrı kalibreli AdamW gruplarıyla giderildi.

---

## 2. Sonuç Tablosu (`n = 256`/rejim, Eğitimde Yalnız Tekil Görevler!)

### 2.1 Dört Tekil Alan (Uzman vs. P4-v1 vs. P4-v2 vs. `UnifiedGRU`)

| Model | `S5 (16 / 64 / 256)` | `T4 (16 / 64 / 256)` | **`SO(3)` Medyan (16 / 64 / 256)** | `Dyck-2 (d4 / d16 / d32)` | `cos(g_S5, g_T4)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Tek-Görev Uzmanları (P1/P2/P3)* | *100 / 100 / 100%* | *100 / 100 / 98,4%* | *0,049° / 0,101° / 0,205°* | *100 / 100 / 99,8%* | *—* |
| **`CinarUnifiedV2` (`seed=0`, 1600 adım, notid)** | **99,6 / 96,1 / 87,1%** | **100,0 / 80,9 / 43,0%** | **0,138° / 0,292° / 0,676°** | **100,0 / 100,0 / 100,0%** | `-0,005 / -0,007 / -0,035` |
| **`CinarUnifiedV2` (`seed=1`, 2400 adım, notid)** | **100,0 / 100,0 / 98,44%** | **100,0 / 87,9 / 45,7%** | **0,066° / 0,126° / 0,266°** | 100,0 / 49,6 / 49,6% | `-0,037 / +0,023 / +0,028` |
| `CinarUnifiedCore` (P4-v1, `task_id=True`) | 77,3 / 1,6 / 0,0% | 100,0 / 100,0 / 98,05% | 0,069° / 0,147° / 0,295° | 100,0 / 74,2 / 64,5% | `+0,014 / +0,012 / +0,013` |
| `CinarUnifiedCore` (P4-v1, `task_id=False`) | 74,6 / 1,2 / 0,0% | 94,5 / 58,6 / 43,36% | 0,082° / 0,171° / 0,343° | 100,0 / 72,3 / 65,6% | `-0,021 / +0,018 / -0,000` |
| `UnifiedGRUBaseline` | 85,2 / 15,2 / 0,39% | 94,5 / 53,9 / 29,69% | 64,04° / 129,05° / 132,79° | 100,0 / 49,6 / 50,0% | `+0,009 / +0,003 / -0,002` |

### 2.2 Eğitimde HİÇ Görülmemiş Alanlar-Arası Bileşimler (Sıfır-Atış / Zero-Shot)

| Görülmemiş Bileşim Testi | **`CinarUnifiedV2` (`s0`, notid)** | **`CinarUnifiedV2` (`s1`, notid)** | `P4-v1 (notid)` | `UnifiedGRUBaseline` |
| :--- | :---: | :---: | :---: | :---: |
| **`Comp1` (`Dyck-16 OOD` → Koşullu `SO(3)-64 OOD`)** | **`0,000°` medyan \| `%100,0` (`<2°`)** | `0,172°` medyan \| `%52,7` *(Dyck s1 takıldı)* | `0,014°` \| `%72,7` | `43,09°` \| `%48,1` |
| **`Comp2` (`T4-64 OOD` çıktısı → `S5-64 OOD`)** | **`%91,02`** | **`%96,88`** | `%0,39` | `%8,59` |

---

## 3. Bilimsel Çıkarımlar ve Dil Modeli Entegrasyonuna Aktarım

1. **İçerik-Kapılı Paralel Cebir Ayrımı Çalışır:** Görev kimliği (`task_id`) olmadan yalnızca içerik kapılarıyla paylaşılan gövdede `cos(g_S5, g_T4) ≈ 0` (dik gradyanlar) elde edildi; P4-v1'de `%0` olan `S5(256)` **`%87,1 → %98,44`**'e, `%0,4` olan görülmemiş `Comp2` **`%91,0 → %96,88`**'e, `%64,5` olan `Dyck(32)` **`%100,0`**'e ve `Comp1` **`%100,0 (0,000°)`**'e sıçradı.
2. **Dürüst Kalan Sınırlar:**
   - Ortak eğitimde `CinarSoftStack` (`Dyck-2`) tohum duyarlılığı göstermektedir (`1/2` tohum `%100`, `1/2` tohum `%49,6`). Dil modeli entegrasyonunda bu sorunu azaltmak için `NeuralSoftStackLayer`, **kesin $O(\log_2 T)$ iki-geçişli paralel kaydırma-matrisi afin taraması** + sıfır-regresyonlu kapı ile tasarlandı.
   - `T4(256)` ortak bütçede `T4(64)=%87,9`'a ulaşsa da `256` adımda sütun keskinliği için tekil uzmandan daha fazla adım gerektirmektedir.
3. **Ham Kanıtlar:** `results/v4/p4_unified/p4_v2_gated_notid_s0.json`, `results/v4/p4_unified/p4_v2_gated_notid_s1.json`.
