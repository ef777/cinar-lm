# Bellek bekçisi (12-27 09:20): Claude Code, sistem belleği kritik düştüğünde arka plan kuyruklarını sonlandırıyor
# (12-27 ~09:00'da V5.2b/P3b/P4 böyle durdu). Her GPU işi, boş commit >= MIN_FREE_GB olana kadar bekler.
# Kaynak: `source research/v5_2/mem_guard.sh`; q() içinde START'tan önce `mem_wait` çağrılır.
MIN_FREE_GB=${MIN_FREE_GB:-20}
free_commit_gb() { powershell -NoProfile -c "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)" 2>/dev/null | tr -d '\r'; }
mem_wait() {
  local f; f=$(free_commit_gb); local said=0
  while [ -n "$f" ] && [ "$f" -lt "$MIN_FREE_GB" ]; do
    [ $said = 0 ] && echo "[$(date '+%F %T')] MEMWAIT boş commit ${f} GB < ${MIN_FREE_GB} GB" >> $LOG/queue.txt && said=1
    sleep 60; f=$(free_commit_gb)
  done
  [ $said = 1 ] && echo "[$(date '+%F %T')] MEMOK boş commit ${f} GB" >> $LOG/queue.txt
  return 0
}
# XPU bellek tavanı (12-27 14:40): XPU ayrımları commit'e bire bir yazılıyor; tavan önbelleği sınırlar (xpu_limit/sitecustomize.py).
# 14:45: tavan 0.65 len128 değerlendirmesinde çökertti (tepe ayrılan 2,58 GB, ayrılmış 9,86 GB = parçalanma) → tavan KAPALI;
# bunun yerine genişleyebilen bölümler (artan uzunluk testinde ayrılmış 5,69 → 1,48 GB, commit 6,77 → 0,73 GB).
export CINAR_XPU_FRAC=${CINAR_XPU_FRAC:-}
export CINAR_XPU_REPORT=1
# 15:05: expandable_segments eğitimde güvenilmez (B_s1 ilk adımda 4/4 UR_RESULT_ERROR_UNKNOWN; aynı tohum ayarsız koşmuştu) → KAPALI.
# Yerine: her optimizer adımından sonra torch.xpu.empty_cache() (sitecustomize kancası); eval döngüleri batch başına boşaltır.
unset PYTORCH_ALLOC_CONF
export CINAR_XPU_EMPTY_EVERY=${CINAR_XPU_EMPTY_EVERY:-1}
export PYTHONPATH="$(pwd)/research/v5_2/xpu_limit${PYTHONPATH:+;$PYTHONPATH}"
