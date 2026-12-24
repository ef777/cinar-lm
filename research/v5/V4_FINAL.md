# ÇINAR V4 Kapanış Doğrulaması (`V4_FINAL.md`) — V5 Başlangıç Kapısı

> **Araştırma Sözleşmesi:** `CINAR_V5_RESEARCH_AGENT.md` — Bölüm 1 (Zorunlu Başlangıç Kapısı)  
> **V4 Final Commit:** `27fc736` (`origin/research/v4`) | **Release:** `v4.0-lm-code` (`6` yeni `.pt` + `weights_v4_sha256.txt` + 10-sayfa EN/TR PDF)  
> **Salt-Okunur Koruma:** `main` (`6a775ec`), `research/v4` (`27fc736`) ve `E:\cinar_cikti\` altındaki tüm V2.7/V3.0/V3.1/V3.2/V4 ağırlıkları 0 bayt değiştirilerek korundu.

---

## 1. Ham JSON Doğrulaması: V4-150M-SFT & V4-150M-Code (`task-3030`)

Tüm rakamlar doğrudan diskteki ham JSON dosyalarından (`results/v4/v4_lm_150m/cinar_150m_v4_eval.json`, `results/v4/v4_lm_code/cinar_150m_v4_code_eval.json`, `results/weights_v4_sha256.txt`) doğrulanmıştır:

| Model / Ağırlık (`SHA-256 · 12`) | `val_BPB ↓` | 6-Alan NL (`IID / OOD`) | Kod (`IID / OOD`, `n=20`/alan) | V3.2 Regresyon (`5N-4h / 5N-par / 5N-8h / 3N-16h / yazmaç`) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `V3.2-150M` (Korunan Baz, `cinar_150m_akil_v32_sft.pt`) | `1,6445` | `%0,48 / %0,00` | `%0,0 / %0,0` *(sıfır-atış)* | `%95,83 / %100 / %25,0 / %10,0 / %40,0` | `~6,1 GB` |
| `V4-150M-SFT` (`171369495803`, `815,68 MiB`) | **`1,5934`** | **`%38,89 / %30,00`** | *—* | `%58,33 / %100 / %25,0 / %20,0 / %20,0` | `6.463 MB` |
| `V4-150M-Code` (`6d33637c37c9`, `815,68 MiB`) | **`1,6083`** | `— / %23,33` *(korunum)* | **`%82,5 / %25,0`** (`gen/algo/fix: 100/35, 100/30, 100/25`, `exec: 30/10`) | `%66,67 / %100 / %12,5 / %26,67 / %20,0` | `6.354 MB` |

**Dürüst Teşhisler (Sıfır Abartı!):**
1. **Sıfır-Atış vs. Eğitimli Kontrol Uyarısı (Bölüm 1):** `V3.2-150M`'in kod `%0,0` skoru **sıfır-atış** bazdır; mimari üstünlük kanıtı DEĞİLDİR! V5'te her yeni çekirdek eşit veri, eşit token bütçesi ve eşit parametreyle eğitilen `Transformer`, `GRU` ve `V4` kontrolleriyle kıyaslanacaktır.
2. **V3.2 Regresyonları & Kod Eğitiminin Etkisi:**
   - `5-nesne 4h` V3.2 `%95,83` → V4-SFT `%58,33` → V4-Code (hedefli replay ile) `%66,67` (`-29,2` puan açık hâlâ mevcut; V5-F'de geri kazanım hedefi!).
   - `yazmaç MC` `%40,0 → %20,0` geriledi; `3-nesne 16h` ise **`%10,0 → %26,67` (`2,7×`)** arttı ve `5-nesne parite` `%100,0` korundu.
   - Kod eğitimi 6-alan NL OOD ortalamasını `%30,00 → %23,33` (`-6,67` puan) çekti (`nl_bool %76,7→%56,0`, `nl_graph %56,7→%40,0`, `nl_geom %3,3→%12,0`).
3. **Kod OOD Hata Ayrıştırması (`%25,0` katı `pass@1`):** Ham örneklerde (`cinar_150m_v4_code_eval.json`) `code_gen OOD` (`def islem(n)`) ve `code_algo OOD` (`def bul(xs)`) sorularında model **algoritma gövdesini ve görülmemiş sabitleri (`5 * n + 5`) doğru üretmiş**, ancak eğitimdeki `def coz(...)` adını tekrarlayarak katı `missing_fn` kontrolünden kalmıştır. `code_exec` ise hem IID (`%30,0`) hem OOD (`%10,0`) zayıf olup **V5-A'nın 1 numaralı önceliğidir**.

---

## 2. Kısayol-Düzeltilmiş `nl_graph` Yeniden Ölçümü (`small_lm_graph_fix_recheck.json`, `n=100`)

V4 küçük LM ablasyonlarında (`21–23M`) `gen_nl_graph` içindeki 1-kenar kısayolu (`reachable=n-1` vs `unreachable=n-2`) tüm 4 modele sahte `%100` IID vermişti. Korunan 4 ağırlık, kenar sayısı birebir eşitlenmiş (`n_nodes - 1`) düzeltilmiş `nl_graph` üzerinde yeniden ölçüldü:

| Korunan 22M Küçük LM Ağırlığı | Eski (Kısayollu) `nl_graph` IID / OOD | **Düzeltilmiş `nl_graph` IID / OOD (`n=100`)** |
| :--- | :---: | :---: |
| `small_lm_transformer_s0.pt` | `%100,0 / %0,0` *(kısayol!)* | **`%53,0` (şans!) / `%0,0`** |
| `small_lm_cinar_v32_s0.pt` | `%100,0 / %0,0` *(kısayol!)* | **`%53,0` (şans!) / `%0,0`** |
| `small_lm_cinar_v4_monslot_s0.pt` | `%100,0 / %0,0` *(kısayol!)* | **`%53,0` / `%23,0`** |
| `small_lm_cinar_v4_full_s0.pt` | `%100,0 / %0,0` *(kısayol!)* | **`%53,0` / `%41,0`** |

---

## 3. Ham JSON Üzerinden `S7` Protokol Uzlaştırması (Bölüm 1)

Önceki bir sohbet özetinde `S7 4096h` için sehven `%99,5` yazılmıştı — **bu yanlıştır!** Ham JSON dosyalarındaki gerçek doğrulanmış `S7` (`5.040` durum, şans `%0,0198`, `L ≤ 28` eğitim) skorları şudur:
- **XPU 2-Tohum (`s7_geom_cinar_s7_polar_spring_t0.json`, `t1.json`, `1.024` float = `32×` küçük bellek):**
  - `t0`: `16h=%100`, `64h=%92,92`, `256h=%88,75`, `512h=%91,25`, `1.024h=%76,25 (P89,17%)`, `2.048h=%47,50 (P75,0%)`.
  - 2-tohum ort.: `256h=%89,2`, `512h=%88,8`, `1.024h=%74,4 (P86,1%)`, **`2.048h=%43,54 (P73,8%)`** vs `DeltaProduct S7`: `2.048h=%35,00 (P59,6%)`.
- **CPU Görülmemiş Tekrar Testi (`s7_cpu_4096_replay.json`, `n=128`, tohum `97000+L`):**
  - `cinar_s7_polar_spring_t0`: `1.024h=%75,0`, `2.048h=%41,41`, **`4.096h=%8,59 (P66,41%)`** vs `dp_s7_t0`: `4.096h=%1,56 (P50,78% rastgele)`.
- **Ayrı Tek-Kafa Protokolü:** Yalnız sadık tek kafa (`64` float = `512×↓`) `512h=%100,0`, `1.024h=%98,33`, `2.048h=%71,25` (`P100%`) — tam model protokolüyle asla karıştırılmamalıdır.

---

## 4. Açık Kalan V4 Maddeleri (V5'i Bloke Etmeyen Paralel İşler)
- `T6` (`46.656` durum) yüksek-rank genelleme, saf (HardPrior'suz) `SoftStack Mod-7`, 5-tohum akademik finalleri, öğrenilebilir durma başlığı (V5-C'ye taşındı) ve çok-adımlı planlama (V5-C'ye taşındı).
