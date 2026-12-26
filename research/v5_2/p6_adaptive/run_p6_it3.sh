#!/usr/bin/env bash
# P6 iterasyon 3 (Ek 2): 3 tohum paralel (CPU, boşta öncelik), sonra doğrulamadan eşik.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
L=results/v5_2/p6_adaptive/logs/queue.txt
echo "[$(date '+%F %T')] START it3" >> $L
for s in 0 1 2; do
  OMP_NUM_THREADS=1 $PY research/v5_2/p6_adaptive/train_p6.py --variant reach --seed $s --ver_bal 1 --p_inj 0.5 --tag _it3 > results/v5_2/p6_adaptive/logs/stdout_reach_it3_s$s.txt 2>&1 &
done
sleep 8
powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'train_p6.py' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null
wait
$PY research/v5_2/p6_adaptive/eval_tau.py _it3 > results/v5_2/p6_adaptive/logs/tau_it3.log 2>&1
echo "[$(date '+%F %T')] DONE it3" >> $L
