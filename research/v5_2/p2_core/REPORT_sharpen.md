# ÇINAR V5.2 — P2-S RAPORU: çıkarım-zamanı keskinleştirme (inv_t)

_Ön kayıt: `DESIGN_sharpen.md` (ölçümden önce). Ham: `results/v5_2/p2_core/sharpen_val.json`, `sharpen_test.json`. Kod:
`sharpen_sweep.py`. Eğitim yok; CPU; oracle paketleri; n = 256 / hücre._

## Hüküm: HS **ÇÜRÜDÜ** — S1 **FAIL**, S2 PASS (seçilen inv_t = taban 12, iki çekirdekte de)

### Doğrulama (inv_t taraması, 14 hücre ortalaması)
| Çekirdek | 12 | 16 | 24 | 32 | 48 |
|---|---:|---:|---:|---:|---:|
| V5-A (V5.2a/V5-G) | **88,31** | 87,64 | 87,50 | 87,67 | 87,70 |
| v2 `core_v2_p2h4_s0` | **100,0** | 100,0 | 100,0 | 100,0 | 100,0 |

V5-A len128 (Py/TR): 12 → 76,17/73,05; 48 → 75,00/71,88. Keskinleştirme uzun programları İYİLEŞTİRMEDİ.

### Test (bir kez, seçilen = taban)
| Çekirdek | iid | len32 | len64 | len128 | struct | num_arith | num_held |
|---|---|---|---|---|---|---|---|
| V5-A | 94,5 / 96,9 | 90,6 / 90,2 | 83,6 / 86,3 | 75,8 / 77,0 | 77,3 / 82,4 | 98,4 / 96,1 | 95,3 / 96,1 |
| v2 | **100 / 100** | **100 / 100** | **100 / 100** | **100 / 100** | **100 / 100** | **100 / 100** | **100 / 100** |

(Py / TR program kümeleri. V5-A satırı V5.2a'nın kayıtlı `bridge@oracle` tavanıyla tutarlı: len128 Py 75,78 vs XPU kaydı 75,39 —
1 örnek; CPU/XPU sayısal farkı.)

## Ne öğrendik
1. **Önceki açıklamam V5-A için yanlıştı.** Kontrol-yığını sızıntılarının (exp(−inv_t·marj)) birikmesi uzun-program kaybını
   açıklamıyor: sızıntıları üstel küçültmek doğruluğu değiştirmedi. V5-A çekirdeğinin kayıpları **ayrık karar hataları** (argmax
   makinesinin kendisi bazı bağlamlarda yanlış), birikim değil.
2. **Çekirdek v2'nin ayrık makinesi bu rejimlerde doğru**: 3.584 test programında (len128 dahil, ~128 komut) %100; doğrulamada
   da her inv_t'de %100. V5.2a'daki "çekirdek tavanı" (len128 ~%75) v2 ile tamamen kalkıyor — V5.2a+ ve V5.2b'nin dayanağı.
3. Keskinleştirme v2'ye zarar vermiyor (S2): ayrık makine gerçekten inv_t'den bağımsız; sızıntılar bu uzunluklarda zaten etkisiz.

## Sınırlar
Yalnız oracle paketleri (köprü/LM yok). V5-A çekirdeğinin hangi ayrık bağlamda yanıldığı ayrıştırılmadı (v2 onun yerini aldı).
