# ÇINAR V5.2 — P8b: doğal-dil değişken takibi işlemciyle (161M LM içinde) — ÖN KAYIT

_Yazıldı: 2026-12-26 ~14:40, HİÇBİR P8b eğitiminden/değerlendirmesinden ÖNCE. Bilinenler: derleyici sınaması (aşağıda §3),
CPU duman koşusu (2 adım, n=8; sayılar karar için kullanılmadı), P8a tanısı (`diag_false_act_P0.json`: köprü açıkken
nl_vars %28 → %14, yanlış etkinlik)._

## 1. Soru

V5.2a+ köprüsü 161M LM'ye sentetik programları (Python/Türkçe ISA render'ı) yürütmeyi öğretti. Aynı donmuş işlemci
**gerçek bir doğal-dil görevinde**, LM'nin kendi tokenlaştırmasıyla ve LM'nin kendi çıkış başından yazılan cevapla
katkı verebilir mi? Görev: V4'ün `nl_vars` alanı (değişken ataması / kopya / takas / mod-10 artış), 161M LM'nin tek başına
NL_OOD'da **%28** aldığı alan (regress, n=50).

## 2. Mimari ve arayüz (değişmeyen V5.2a+ bileşenleri)

* LM 161,3M DONMUŞ (sha kontrolü). Parser (`ParserP`, SWA W=64, 2 blok + Horner okuyucu) → paket → **donmuş core_v2**
  (V5.2a+; Z_64, 8 yazmaç) → ondalık kodlayıcı → okuma katmanı → kapılı enjeksiyon → LM çıkış başı.
* Girdi: düz ekintok (rakam bölme YOK; değerlendirme protokolü `encode_qa_pair` ile birebir). Boşluklu rakam token'ları
  (`' 7'`) Horner okuyucunun rakam yardımcı etiketine eklendi (yalnız eğitim).
* Eğitim etiketi derleyicisi (`nlvars_data.py`, YALNIZ eğitim/tanı): değişken → yazmaç **bildirim sırasıyla** (r0..r3),
  r6 geçici; `v=k`/`x = k` → SET, `x = y` → COPY, `takas(u, v)` → SWAP, `+d` → ADDI, `-d` → SET r6,d + SUB.
  İşlemci değeri modsuz izler (Z_64, işaretli); cevap = değer mod 10 → mod-10 indirgemesi **öğrenilmiş okuma
  katmanında** (yapısal önsel değil; açıkça raporlanır). Çıkarımda derleyici/oracle/Python YOK.
* **Değişken bağlama** (ad → yazmaç) parser'ın öğrenmesi gereken yeni yetenek: başvurular bildirimden ~110 token sonra
  gelebilir (2 katman SWA W=64 alıcı alanı ~126 + LM özellikleri). Ayrı bir sembol tablosu modülü EKLENMEDİ.

## 3. Veri (eğitim / doğrulama / test ayrık)

| Küme | Adlar | İşlem sayısı | Tohum | Not |
|---|---|---|---|---|
| eğitim | 18 harf (a–o, t–z; **p, q, r, s YOK**) rastgele 4'lü | 2–5 | 8.100.000+ | V4 IID adım dağılımı |
| doğrulama | iid: a–d · ood: p–s | iid 2–5 · ood 8–12 | 8.200.000+ | yalnız izleme |
| test `iid` | a–d | 2–5 | 8.300.000+ | n=512 |
| test `ood` | **p–s** | **8–12** | | **V4 NL_OOD tanımı**, n=512 (ANA) |
| test `ood_len` | a–d | 8–12 | | yalnız uzunluk OOD |
| test `ood_name` | p–s | 2–5 | | yalnız ad OOD |
| resmî | p–s | 8–12 | regress (770999) | 50 soru, LM %28 kıyası (ikincil) |

Derleyici sınaması (eğitimden önce): metin V4 `gen_nl_vars` ile 600/600 birebir; 8 küme × 512 + 9.984 eğitim
örneğinde derlenmiş programın Z_64 yürütmesi mod 10 = cevap (0 hata); olay token çakışması 0; resmî 50 soru ∩ test = 0.
Cevap dağılımı: işlemci değeri 0..9 dışında olan (mod indirgemesi gereken) örnek oranı eğitim %0,9, test `ood` %3,5.

Adım başına: 32 nl_vars + 16 V5.2a+ programı (unutma önleyici; adım akışı 20.000+, V5.2a+ eğitiminden ayrık) +
8 Türkçe düzyazı + 8 NL QA (**nl_vars HARİÇ** 5 alan) kapı negatifi. 1000 adım, lr 2e-4 (parser) / 1e-3 (okuma),
`ev_w=10`, parse-only (çekirdek no_grad, okuma kaybı parser'a akmaz).

## 4. Varyantlar (aynı adımda, aynı LM özellikleri, aynı başlangıç: `v52p_A_bridge_s{seed}`)

* `bridge` — ParserP (yalnız parse kaybı) → core_v2.
* `randproc` — AYNI ParserP → rastgele donmuş çekirdek (`v52p_A_randproc_s{seed}` okuma katmanı) — işlemci gerekliliği.
* `noproc_e2e` — AYRI ParserP kopyası + çekirdeksiz okuma; **cevap kaybı parser'a akar** (uçtan uca, eşit eğitilebilir
  bütçe 2,41M) — "aynı adaptör bütçesi işlemcisiz yeter mi?" kontrolü.
* `lm_only` — köprü kapalı 161M LM. `v52p_zeroshot` — V5.2a+ köprüsü (P8b eğitimi yok).
* `bridge@oracle` — derleyici paketleriyle aynı çekirdek + P8b okuma (tavan; yalnız tanı).

## 5. Kapılar (3 tohum 0,1,2 ortalaması, TEST; hiçbir seçim test üzerinde yapılmaz)

* **G8b-1 (ana):** `bridge` `ood` gen ≥ **%80** VE ≥ `lm_only` + 30 VE ≥ `noproc_e2e` + 20.
* **G8b-2 (işlemci gerekliliği):** `randproc` `ood` ≤ `bridge` `ood` − 40.
* **G8b-3 (IID):** `bridge` `iid` ≥ %95.
* **G8b-4 (unutma):** V5.2a+ program testi (iid, len32, num_arith, num_held × py/tr; n=256), 8 hücre ortalaması:
  `p8b_bridge` − `v52p_bridge` ≥ −2,0 (tohum ortalaması).
* **G8b-5 (yanlış etkinlik, P8a ile aynı ölçüt):** resmî NL_OOD diğer 5 alan (n=50/alan, regress soruları), köprü açık
  vs kapalı (aynı model, aynı koşu): her alanda açık ≥ kapalı − 2 VE 5 alan ortalaması ≥ kapalı − 1.

Karar: G8b-1..5 hepsi → **PASS**; G8b-1 geçip diğerlerinden biri kalırsa → **PARTIAL**; G8b-1 kalırsa → **FAIL**.
İkincil (kapısız) raporlananlar: `ood_len`, `ood_name`, resmî 50 nl_vars (açık/kapalı), seg / reg (işlemci durumu
mod 10) / oracle tavanı, mod-indirgemeli alt küme, eğitim süresi.

## 6. Kurallar

Başarısız tohum/koşu silinmez. Tohum 0 doğrulama eğrisi kötü çıkarsa (örn. bağlama hatası) tasarım değişikliği
**ayrı iterasyon** olarak bu dosyaya Ek ile yazılır; bu ön kayıtlı koşu FAIL olarak kalır. V6 / 500M başlatılmaz.
