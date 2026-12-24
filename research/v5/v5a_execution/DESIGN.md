# ÇINAR V5-A Tasarım Belgesi — Neural Execution: Öğrenilebilir Sinirsel İşlemci

> **Araştırma Sözleşmesi:** `CINAR_V5_RESEARCH_AGENT.md` — Bölüm 2, 3 ve 8  
> **Durum:** Ön-Kayıtlı Tasarım (Pre-Registered BEFORE running any V5-A experiments!)  
> **İlke:** Çıkarımda SIFIR harici Python/sembolik araç ve model içinde SIFIR elle kodlanmış `ADD/SUB/MUL/CMP/IF/LOOP` kuralı! Tüm aritmetik, karşılaştırma ve dallanma operatörleri veriden öğrenilir.

---

## 1. Sorun Teşhisi: V4 Neden Kod Üretmede `%100`, Zihinsel Yürütmede `%30` (OOD `%10`) Kaldı?

V4'te `cinar_150m_v4_code.pt` yalıtılmış birim-testlerde `code_gen/algo/fix IID = %100` alırken tek-geçişli `code_exec` `IID %30 / OOD %10` kaldı. Bunun **üç temel matematiksel nedeni** vardır:

1. **Teorem V5-1 (Veri-Bağımlı Dallanma Duvarı — Input-Only Linear Scan Barrier):**  
   `CinarV4LM`'deki `MonoidSlotCore` ($S_t = A(x_t) S_{t-1} + B(x_t)$) geçiş operatörü $A(x_t)$ yalnızca girdi tokenına bağlıdır, mevcut yazmaç durumuna ($S_{t-1}$) bağlı değildir. Dolayısıyla `if r_i > r_j: r_k += c` gibi **durum-bağımlı** dallanmalar (önceki işlemlerle dinamik değişen `r_i, r_j` değerlerine göre farklı kol seçimi) herhangi bir girdi-bağımlı doğrusal tarama ile kesin hesaplanamaz. (V3.0'da `CARRY 256h = %3,3` çöküşü de bu teoremin doğrudan sonucudur!)
2. **Sayı Temsili & Taşıma (Carry) Eksikliği:**  
   BPE gömmeleri ve yoğun sürekli vektörler, görülmemiş sayı büyüklüklerinde kesin toplama/çıkarma/taşıma (`carry/borrow`), çarpma ve modüler indirgeme için cebirsel eşdeğişkenlik (equivariance) taşımaz.
3. **Yazmaç-Arası İkili İşlem (Register-to-Register Binary ALU) Eksikliği:**  
   `SlotMonoidRouter` (P1) değerleri kopyalayabilir/takaslayabilir ($r_a \leftarrow r_b$), ancak iki adreslenmiş yazmacın değerini okuyup ikili aritmetik/karşılaştırma operatörüyle yeni bir değer hesaplayıp hedef yazmaca yazacak (`r_dst ← OP(r_src1, r_src2)`) bir sinirsel ALU katmanına sahip değildir.

---

## 2. Sabit Genişlikli Hesaplama Alanı & Açık Sınır Bildirimi

- **Tanım Alanı:** Sabit 6-bit işaretli/modüler yazmaç genişliği **`M = 64`** ($\mathbb{Z}_{64} = \{0, 1, \dots, 63\}$).
- **Açık Sınır:** Sabit genişlikli yazmaçlarda tüm aritmetik $\pmod{64}$ tanımlıdır (taşma açıkça tanımlı); sınırsız kesin tam sayı iddiası YOKTUR. `DIV` / `MOD` sıfıra bölme durumunda açık tanım alanı kuralıyla `0` döndürür.
- **Sızıntısız 5 Ayrı OOD Ekseni (Eğitim: `R=4` yazmaç, `L=1..16` işlem, başlangıç/sabit değerleri YALNIZ `{0..15}`):**
  1. `IID`: `R=4`, `L=1..16`, sabitler `{0..15}`, eğitim program aileleri.
  2. `OOD_len`: `L ∈ {32, 64, 256, 1024}` (`2×–64×` uzunluk ekstrapolasyonu!).
  3. `OOD_regs`: `R ∈ {8, 16, 32}` (eğitimde hiç görülmemiş yazmaç sayısı & adresleri!).
  4. `OOD_num`: Başlangıç ve sabit değerleri `{16..63}` (eğitimde hiç görülmemiş yüksek bitler!).
  5. `OOD_struct`: **Eğitimden tamamen tutulmuş yapısal program aileleri** (sabit değişimi değil!):
     - Koşullu koşan-maksimum (`conditional running max`),
     - Çift/tek parite dallı kümülatif sayaç (`parity-branched accumulator`),
     - Geri sayımlı `WHILE` benzeri sınırlı döngü + takas (`countdown swap loop`),
     - İç içe `IF/ELSE` sıkıştırma (`nested piecewise clamp`).
  6. `OOD_combined`: `R=8` + `L=64` + görülmemiş değerler `{16..63}` + tutulmuş program aileleri!

---

## 3. Üç Özgün Matematiksel Mimari Alternatifi (Sıfır Elle Kodlanmış ALU/IF!)

| Model | Yazmaç Temsili | Byte / Yazmaç | Öğrenilebilir Hesaplama Mekanizması | Yanlışlanabilir Hipotez & Risk |
| :--- | :--- | ---: | :--- | :--- |
| **A. `LearnedSoftALU`** *(Sürekli Durum-Koşullu Slot Makinesi)* | $M \in \mathbb{R}^{R \times d_r}$ (`d_r=32`) | `128 B` | Dinamik slot adreslemeyle `(v1, v2)` okur → öğrenilmiş bilineer/SwiGLU `ALU_θ` + öğrenilmiş `IF/ELSE` yığın kapısı `m_exec` → yalnız `r_dst` günceller | Sürekli vektörlerde `L=256/1024` uzun zincirlerde ve `{16..63}` görülmemiş büyüklüklerde sürüklenme (drift) beklenir |
| **B. `CinarTorusALU`** *(Öğrenilmiş Çok-Ölçekli Çember Grubu $SO(2)^K$)* | $K=6$ birim çember fazı $(S^1)^6$ | **`48 B`** | Her yazmaç $SO(2)^6$ üzerinde birim normlu (`||z||=1`); öğrenilmiş faz-döndürme & çapraz-ölçek taşıma operatörü + birim çember geri-projeksiyonu + öğrenilmiş kontrol yığını | Sıfır norm sürüklenmesi (`L=1024` kararlı!), fakat yüksek-frekanslı çarpma/karşılaştırmada çapraz-ölçek eşlemesi zorlanabilir |
| **C. `CinarBitDigitALU`** *(Öğrenilmiş Ağırlık-Paylaşımlı Bit-Taşıma Sinirsel ALU)* | $D=6$ yumuşak bit `(R, 6, 2)` | **`48 B`** | **Tek bir ağırlık-paylaşımlı 1-bit taşıma hücresi** LSB→MSB (`d=0..5`) tarayarak `ADD/SUB/MUL/MOD` öğrenir; MSB→LSB tarayarak `CMP_GT/CMP_EQ` ve `IF/ELSE` kapısını öğrenir; entropi keskinleştirmesiyle bitler `{0,1}` uç noktasına kilitlenir! | **Ana Hipotez:** Bit-konumu ağırlık paylaşımı `{0..15} → {16..63}` (`OOD_num`), slot eşdeğişkenliği `R=4 → 32` (`OOD_regs`) ve keskin bitler `L=1024` (`OOD_len`) genellemesini **aynı anda** çözer! (Risk: `MUL`/`DIV` 1-geçişli bit taramasından fazla geçiş isteyebilir → 2-geçiş veya alt-adım gerekecektir!) |

**Eşit Parametre/Veri Kontrolleri:**
- `V4MonoidSlotControl`: Girdi-bağımlı paralel afin tarama (Teorem V5-1'in deneysel doğrulaması — veri-bağımlı `IF/ELSE`'de çökmelidir!).
- `GRUControl`: Standart `nn.GRU` + çıktı başlığı.
- `TransformerControl`: Nedensel Transformer (eşit parametre bütçesi).

---

## 4. Ön-Kayıtlı Pilot Kabul Kapıları (Deney Öncesi Sabitlenmiştir!)

- **Pilot (1 tohum, `~150K–300K` param, hızlı CPU/XPU doğrulama):**
  - `IID ≥ %95`, `OOD_len (L=64) ≥ %85`, `OOD_len (L=256) ≥ %70`, `OOD_regs (R=8/16) ≥ %85`, `OOD_num ≥ %75`, `OOD_struct ≥ %80`!
- **Başarılı mimari belirlendikten sonra:** 3 bağımsız tohum + oracle ara-durum hata ayrıştırması (`syntax / binding / arithmetic / branch / carry`) + çok-biçimli (ISA + Python + Türkçe NL) ortak ağırlık testi → ardından 22M ve 160M `CinarV5LM` entegrasyonu!
