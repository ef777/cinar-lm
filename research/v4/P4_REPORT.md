# ÇINAR v4 — P4 Deney Raporu: Tek Ağırlık Seti Çok-Alanlı Model ve Görülmemiş Alanlar-Arası Bileşimler

> **Araştırma Sözleşmesi:** `CINAR_V4_RESEARCH_AGENT.md` — Bölüm 2, 6 ve 9  
> **Durum Özeti:** **`KISMİ GEÇİŞ (PARTIAL PASS)`** — `T4` (`%98.05 @ 256h`) ve `SO(3)` (`0.295° @ 256h`) tek ortak ağırlık setinde uzman skorunu korudu (`< 1` puan kayıp) ve görülmemiş `Comp1 (Dyck-16 → SO(3)-64)` sıfır-atış bileşiminde `UnifiedGRU`'yu **`+24.6` puan** geçti (`%72.7` vs `%48.1`); ancak `S5` (`L64=%1.6`) ve `Dyck-2` (`d32=%64.5`) çok-görevli girişim (multi-task interference) nedeniyle `≤ 5` puan uzman-farkı kapısının altında kaldı (aşağıda kök neden ve çözüm analizi verilmiştir).  
> **CPU Fallback Bildirimi (Bölüm 9):** Intel Arc XPU sürücüsü `torch.cdist` / `nn.GRUCell` çok-alanlı birleşik geri yayılımda `AssertHandler` hatası verdiğinden P4 karşılaştırması aynı donanımda (CPU) adil biçimde yürütülmüştür.

---

## 1. Mimari ve Parametre Dökümü (Bölüm 6 Şeffaflığı)

Tek ortak ağırlık seti **`CinarUnifiedCore`** (`research/v4/p4_unified/unified_benchmark.py`) dört farklı hesaplama ailesini (`S5`, `T4`, `SO(3)`, `Dyck-2`) **ayrık giriş-çıkış adaptörleri açıkça sayılarak** tek modelde birleştirir:

| Model | Toplam Param | Paylaşılan Çekirdek | Görev Adaptörleri (%) | Görev Kimliği |
| :--- | ---: | ---: | ---: | :---: |
| `CinarUnifiedCore (notid)` | 538,598 | 522,084 (`%96.9`) | 16,514 (`%3.1`) | Hayır |
| `CinarUnifiedCore (tid)` | 538,982 | 522,468 (`%96.9`) | 16,514 (`%3.1`) | Evet (`+384p`) |
| `UnifiedGRUBaseline` | 258,612 | 234,240 (`%90.6`) | 24,372 (`%9.4`) | Hayır |

---

## 2. Sonuç Tablosu (`n = 256`/rejim, `steps = 1,800`, Eğitimde Yalnız Tekil Görevler!)

### 2.1 Dört Tekil Alan (Uzman vs. Tek Ortak Model vs. `UnifiedGRU`)

| Model | `S5 (16 / 64 / 256)` | `T4 (16 / 64 / 256)` | **`SO(3)` Medyan (16 / 64 / 256)** | `Dyck-2 (d4 / d16 / d32)` | `cos(g_S5, g_T4)` (`st=300/1000/1800`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Tek-Görev Uzmanları (P1/P2/P3)* | *100 / 100 / 100%* | *100 / 100 / 98.4%* | *0.049° / 0.101° / 0.205°* | *100 / 100 / 99.8%* | *—* |
| **`CinarUnifiedCore` (`task_id=True`)** | 77.3 / 1.6 / 0.0% | **100.0 / 100.0 / 98.05%** | **0.069° / 0.147° / 0.295°** | 100.0 / 74.2 / 64.5% | `+0.014 / +0.012 / +0.013` |
| `CinarUnifiedCore` (`task_id=False`) | 74.6 / 1.2 / 0.0% | 94.5 / 58.6 / 43.36% | **0.082° / 0.171° / 0.343°** | 100.0 / 72.3 / 65.6% | `-0.021 / +0.018 / -0.000` |
| `UnifiedGRUBaseline` | 85.2 / 15.2 / 0.39% | 94.5 / 53.9 / 29.69% | 64.04° / 129.05° / 132.79° | 100.0 / 49.6 / 50.0% | `+0.009 / +0.003 / -0.002` |

### 2.2 Eğitimde HİÇ Görülmemiş Alanlar-Arası Bileşimler (Sıfır-Atış / Zero-Shot)

| Görülmemiş Bileşim Testi | `CinarUnifiedCore (notid)` | `CinarUnifiedCore (tid)` | `UnifiedGRUBaseline` | Fark |
| :--- | ---: | ---: | ---: | ---: |
| **`Comp1` (`Dyck-16 OOD` → Koşullu `SO(3)-64 OOD` Dönme)** | **`0.014°` medyan \| `%72.66` (`<2°`)** | **`0.033°` medyan \| `%71.88` (`<2°`)** | `43.09°` medyan \| `%48.05` (`<2°`) | **`+24.6` puan / `3,000×` medyan!** |
| **`Comp2` (`T4-64 OOD` çıktısı → `S5-64 OOD` ek hamle)** | `%0.39` | `%1.17` | `%8.59` | *(S5 OOD başarısızlığı nedeniyle düşük)* |

---

## 3. Hata Analizi ve P4-v2 İyileştirme Teşhisi

1. **Görev Kimliği (Task-ID) Ablasyonu:** Yalnızca `384` parametrelik `task_emb`, paylaşılan `SWA` katmanındaki `S5/T4` gradyan çatışmasını (`cos = -0.0209 → +0.0139`) pozitife çevirmiş ve `T4(256)` skorunu `%43.4 → %98.05` (**`+54.7` puan!**) sıçratmıştır.
2. **Neden `S5` ve `Dyck-2` Çok-Görevli Girişim Yaşadı?**
   - **`S5` (`L64=%1.6`):** Ortak gövdede `z = 0.5*(z5 + z4)` toplama işlemi ve `d=96`, `1,800` adım bütçesi `T4`'ü hızla çözerken `120`-durumlu `S5`'in 5-sütunlu matrislerinin keskinleşmesine yetmemiştir (P1'de `T5/S5` `d=128, bs=192, 2,500` adımda çözülmüştür).
   - **`Dyck-2` (`d32=%64.5` vs uzman `%99.8`):** `S5/T4` için kullanılan `std=0.02` token gömme başlatması ve `cap_override=12` paylaşılan gömmeyi yığın kontrolcüsüne göre daraltmıştır.
3. **Sonraki Adım (P4-v2):** `d=128`, `3,000` adım + `S5` için `Anchored HP-SO(6)` ortogonal başlıkları + `Dyck-2` için ayrı gömme ölçekleyici ile her 4 alanda da `< 5` puan uzman farkı hedeflenmelidir.
