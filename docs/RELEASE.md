# ÇINAR v2.7

ÇINAR, en fazla 8 hamleyle eğitildi. 256 hamlede üç ayrı eğitim tekrarının her birinde 120/120, yeni CPU sınavında 512/512 doğru yanıt verdi. 256 hamlelik tekrarlı dizilerde ortalama başarı %89,02 oldu.

**English** · Three independently trained ÇINAR models each recovered the exact order on 120 original and 512 fresh 256-move S3 questions. Repeated patterns remained harder at 89.02% mean accuracy. Separate checkpoints cover five-object permutations and Turkish language modeling.

[Türkçe rapor](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/CINAR_Teknik_Rapor_TR.pdf) · [English report](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/CINAR_Technical_Report_EN.pdf) · [22 model dosyası / Checkpoint guide](https://github.com/ef777/cinar-lm/blob/main/docs/WEIGHTS.md)

S3 için `v27_proto_000_05_t0.pt` ile başlayın. / For the three-object experiment, use the current main branch with `v27_proto_000_05_t0.pt`. The tag preserves the original snapshot. See [the replay commands](https://github.com/ef777/cinar-lm/blob/main/docs/RUNNING.md) and [SHA-256 manifest](https://github.com/ef777/cinar-lm/releases/download/v2.7-final/weights_sha256.txt).
