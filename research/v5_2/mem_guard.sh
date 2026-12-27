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
