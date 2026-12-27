r"""XPU bellek tavanı (2026-12-27). Bu makinede (Windows + Level Zero) XPU'da ayrılan bellek süreç commit'ine bire bir
yazılıyor (6 GB tensör → +6 GB private); PyTorch önbellekli ayırıcısı boşalan bloğu geri vermediği için V5.2b süreci
~17,7 GB commit tuttu ve Claude Code düşük bellekte arka plan kuyruklarını iki kez sonlandırdı.
CINAR_XPU_FRAC ayarlıysa set_per_process_memory_fraction ile tavan konur: ayırıcı tavanı aşacakken önbelleği
boşaltıp yeniden dener (hesap sonucu değişmez). Çıkışta tepe ayrılan/ayrılmış bellek stderr'e yazılır.
Kullanım: PYTHONPATH'e bu klasör + CINAR_XPU_FRAC=0.65 (mem_guard.sh yapar).
Güncelleme 14:40: tavan (0.65) değerlendirmede len128'de segfault/UR_RESULT_ERROR_UNKNOWN verdi (tepe ayrılan yalnız 2,58 GB,
ayrılmış 9,86 GB: parçalanma). Varsayılan artık TAVANSIZ + PYTORCH_ALLOC_CONF=expandable_segments:True; CINAR_XPU_REPORT=1
yalnız tepe bellek raporu yazar."""
import os
import sys

_f = os.environ.get("CINAR_XPU_FRAC")
if _f or os.environ.get("CINAR_XPU_REPORT"):
    try:
        import atexit

        import torch
        if torch.xpu.is_available():
            if _f:
                torch.xpu.set_per_process_memory_fraction(float(_f))
            _n = int(os.environ.get("CINAR_XPU_EMPTY_EVERY", "0") or 0)
            if _n > 0:
                # 15:05: her N optimizer adımından sonra önbelleği boşalt (parçalanma commit'i şişirmesin).
                # expandable_segments eğitimde güvenilmez çıktı (B_s1 ilk adımda UR_RESULT_ERROR_UNKNOWN).
                from torch.optim.optimizer import register_optimizer_step_post_hook
                _cnt = [0]

                def _hook(opt, args, kwargs):
                    _cnt[0] += 1
                    if _cnt[0] % _n == 0:
                        torch.xpu.empty_cache()
                register_optimizer_step_post_hook(_hook)

            def _report():
                try:
                    g = 2 ** 30
                    sys.stderr.write(f"[xpu_limit] frac={_f} tepe ayrilan {torch.xpu.max_memory_allocated() / g:.2f} GB, "
                                     f"tepe ayrilmis {torch.xpu.max_memory_reserved() / g:.2f} GB\n")
                except Exception:
                    pass
            atexit.register(_report)
    except Exception as e:  # tavan konamazsa iş yine koşar
        sys.stderr.write(f"[xpu_limit] uyari: {e}\n")
