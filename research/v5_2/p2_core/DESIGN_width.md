# ÇINAR V5.2 — P2-W: bit genişliği genellemesi ve kesinlik sertifikası — ÖN KAYIT

_Yazıldı: 2026-12-26 (dosya oluşturma zamanı geçerlidir). Eğitim YOK; yalnız donmuş `core_v2_p2h4_s0` (6 bitte eğitildi) ölçülür.
Önceki gözlem (P3c-a §1): 8 bitte ADD/SUB/ADDI ve işaretli IF_GT/IF_EQ 65.536/65.536._

## Soru (ajan belgesi P2: "değişken bit genişliği 6→8→16→32, paylaşılan bit geçişi; matematiksel ispat ile ampirik doğruluğu ayır")
Öğrenilen taşıma (W_fwd) ve karşılaştırma (W_cmp) otomatları her genişlikte ve her işlem dizisinde kesin mi?

## Ampirik (W1)
Genişlikler 6, 8, 12, 16, 24, 32. İşlemler ADD, SUB, ADDI (imm), işaretli IF_GT ve IF_EQ (karşılaştırıcı son durumu, eşik
durumları; MSB takası). Her genişlik × işlem: 20.000 rastgele çift (sabit tohum) + uç taşıma zincirleri (tüm-bir + 1, 0 − 1,
2^(w−1) sınırları, eşit/±1 komşular). **Kapı W1:** 16 ve 32 bitte hata = 0.

## Sertifika (W2) — yeterli koşul, ispat
Tek-sıcak girişlerde öğrenilen geçişlerden ayrık otomat çıkarılır; ulaşılabilir taşıma durumlarına {0,1} anlam eşlemesi aranır ve tam
toplayıcı/çıkarıcı anlamı DOĞRULANIR. Yumuşak girişler için: girdi tensör çarpımının doğru köşeden sapması δ ≤ ε_a + ε_b + ε_c;
logit marjı en çok δ·D2 azalır; softmax hata kütlesi ≤ (K−1)·exp(−inv_t·(m − δ·D2)). Yazma kapısı hatası ε_w (sigmoid(inv_t·w)).
**Kapı W2:** ε_R, ε_C < 0,05 olan ve
  ε_C ≥ g_c(2ε_R + ε_C),  ε_R ≥ g_b(2ε_R + ε_C) + ε_w
eşitsizliklerini sağlayan bir çift bulunursa, tümevarımla HER genişlik ve HER uzunlukta ADD/SUB/ADDI dizisinin argmax çıktısı kesindir
(kayıt bitleri ε_R-yakın kalır). Karşılaştırıcı için aynı zincir (ε_M) raporlanır; yığın/PC kapsam dışıdır (ampirik).
Sertifika yalnız bu yeterli koşuldur; bulunamazsa "kanıtlanamadı" denir (yanlış demek değildir).

## Ek 1 (ilk koşudan sonra; kapılar değişmedi): sınıf-düzeyi (bölüm) sertifikası
İlk sertifika ADD/ADDI'de bulunamadı: öğrenilen ADD otomatında iki durum (0 ve 3) aynı anlamı ("taşıma yok") taşır; ilk sınır bu
durumlar arasındaki kütleyi hata saydı. Düzeltilmiş (daha sıkı ama yine yeterli) koşul: hata = YANLIŞ SINIFTAKİ (φ değeri yanlış ya da
ulaşılamayan) durumların kütlesi; marj = doğru sınıftan sabit bir temsilci durum r ile her yanlış durum w arasında, doğru sınıftaki TÜM
eşdeğer giriş sütunları üzerinden en kötü fark. Aynı kapı (ε < 0,05) uygulanır. İlk sınırın sonucu da raporlanır.
Karşılaştırıcı anlamı: IF_GT için en küçük doğru anlam {LE, GT} (LSB→MSB taramada LT/EQ ayrımı karar için gereksiz); ilk denemede
{LT, EQ, GT} varsayıldı ve otomat bu 3-sınıflı anlama uymadı (öğrenilen otomat 2-sınıflı en küçük biçimi kullanıyor).
