# ÇINAR V5.2 — P8a RAPORU: yanlış işlemci etkinliği ve "kanıt kapısı"

**Ön kayıt:** `DESIGN_P8a.md` (kapılı hiçbir değerlendirmeden önce) · **Ham:** `results/v5_2/p8_integrated/diag_false_act_{P,A}{0,1,2}{,_ev1}.json`,
`v52p_A_s{0,1,2}_test_n64_ev{0,1}_cpu.json`; tablo `SUMMARY_P8a.md` (`summarize_p8a.py`, elle kopya yok) · **Donanım:** CPU fp32 ·
**Durum: PASS** (G8a-1 ve G8a-2, 3 tohum)

## 1. Sorun
Köprü açıkken V5.2a/V5.2a+ modelleri program olmayan Türkçe sorularda da cevaba işlemci okuması enjekte ediyordu: `nl_vars` %28 → %14–26,
`nl_graph` (V5.2a) %54 → %40–46, `nl_arith` %10 → %8–22 (dalgalı). Neden: eğitimde her örnek bir programdı, kapı "cevap konumu"nu öğrendi;
işlemci tek komut yürütmemişken başlangıç durumunun okuması LM'ye karışıyordu.

## 2. Çözüm (elle tasarlanmış, eğitimsiz, belgeli kural)
`inj_t ← inj_t · 1[n_t ≥ 1]`, n_t = t'ye kadar işlemciye giden komut sayısı (çekirdeğin olay tanımı p_op[NOP] < 0,5). k = 1 önceden
sabitlendi; akışta durum 1 tamsayı. Bayrak `backend.min_events` (varsayılan 0 = eski davranış).

## 3. Sonuç (NL_OOD, 6 alan × 50 soru; kapalı / açık / **açık + kapı**, 3 tohum ort.)
| aile | nl_perm | nl_vars | nl_arith | nl_bool | nl_geom | nl_graph | ort. |
|---|---|---|---|---|---|---|---|
| V5.2a+ (birincil) | 0 / 0 / **0** | 28 / 18 / **28** | 10 / 12 / **10** | 68 / 68 / **68** | 26 / 26 / **26** | 54 / 50,7 / **54** | 31,0 / 29,1 / **31,0** |
| V5.2a (ikincil) | 0 / 0 / **0** | 28 / 16 / **27,3** | 10 / 16 / **10** | 68 / 68 / **68** | 26 / 26 / **26** | 54 / 46 / **54** | 31,0 / 28,7 / **30,9** |

Program yeteneği (V5.2a+ test alt kümesi, 14 hücre × n=64): kapısız = kapılı, üç tohumda da birebir (95,76 / 76,79 / 96,09; fark 0,00).

* **G8a-1** (her alan ≥ kapalı − 2, ort. ≥ kapalı − 1): **PASS** · **G8a-2** (kapılı − kapısız ≥ −1): **PASS** → **PASS**.
* Kalan sızıntı: `nl_vars` istemlerinin %0–8'inde ≥ 1 sahte olay (V5.2a A0'da bir soru değişti: 28 → 26).

## 4. Sınırlar
* Kapı öğrenilmiş değil, kuraldır; ancak harici araç değil, işlemcinin kendi olay sayacını kullanır.
* Kapı yalnızca "işlemci hiç komut yürütmedi" durumunu keser; köprünün `nl_arith`'te tesadüfen yaptığı bazı düzeltmeler (%10 → %22, A1)
  de kesilir. Doğal dildeki gerçek işlemci yardımı ayrı bir fazdır (P8b / P8b Ek 1).
* V5.2a+ tohum 1 köprü yeteneği (%76,8) diğerlerinden düşük; bu P8a'dan bağımsız: tohum 1 çekirdeği 0..63'te kusursuz değil (`V5.2a_REPORT.md` §5, C1).

## 5. Kısa Türkçe özet (§15)
İşlemci, program olmayan sorularda boşta olduğu hâlde cevaba karışıyordu. "En az bir komut yürütülmediyse karışma" kuralı bu kaybı
tamamen kapattı (6 alan ortalaması 29,1 → 31,0 = köprü kapalı düzeyi) ve programlardaki başarıya hiç dokunmadı.
