#!/usr/bin/env bash
# P6 CPU kuyruğu (boşta öncelik, 0xFFC): P3c-a bitince ve boş commit ≥ 4 GB iken 2 varyant × 3 tohum paralel (1 iş parçacığı).
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
L=results/v5_2/p6_adaptive/logs/queue.txt
free_gb() { powershell -NoProfile -c "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)" | tr -d '\r'; }
until grep -q DONE results/v5_2/p3c/logs/queue.txt 2>/dev/null; do sleep 60; done
while [ "$(free_gb)" -lt 4 ]; do sleep 60; done
echo "[$(date '+%F %T')] START (free=$(free_gb)GB)" >> $L
for v in reach class; do
  for s in 0 1 2; do
    OMP_NUM_THREADS=1 $PY research/v5_2/p6_adaptive/train_p6.py --variant $v --seed $s > results/v5_2/p6_adaptive/logs/stdout_${v}_s$s.txt 2>&1 &
  done
done
sleep 8
powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'train_p6.py' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null
wait
echo "[$(date '+%F %T')] DONE" >> $L
