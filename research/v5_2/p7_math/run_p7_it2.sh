#!/usr/bin/env bash
# P7a iterasyon 2 (DESIGN Ek 1): işaretli okuyucu, E=8, okuryazarlık 32/adım. İterasyon 1 kuyruğu bitince (CPU, en çok 3 eşzamanlı).
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p7_math/logs
until grep -q "DONE" $LOG/queue.txt 2>/dev/null; do sleep 30; done
echo "[$(date '+%F %T')] START it2" >> $LOG/queue_it2.txt
pin() { powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match '$1' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null; }
IT2="--reader signed --E 8 --lit 32 --tag _it2"
jobs_list=()
for s in 0 1 2; do
  for v in alg noproc_aux; do
    jobs_list+=("research/v5_2/p7_math/train_p7.py --variant $v --seed $s $IT2|p7a_${v}_it2_s$s")
    jobs_list+=("research/v5_2/p7_math/train_p7.py --variant $v --data cov --seed $s $IT2|p7a_${v}_cov_it2_s$s")
  done
done
for j in "${jobs_list[@]}"; do
  cmd=${j%%|*}; name=${j##*|}
  while [ $(powershell -NoProfile -c "(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'train_p7.py|math_pilot.py' -and \$_.Name -match 'python' }).Count") -ge 6 ]; do sleep 20; done
  echo "[$(date '+%F %T')] START $name" >> $LOG/queue_it2.txt
  ( OMP_NUM_THREADS=2 $PY $cmd > $LOG/$name.log 2>&1; echo "[$(date '+%F %T')] END $name rc=$?" >> $LOG/queue_it2.txt ) &
  sleep 6; pin 'train_p7.py'
done
wait
echo "[$(date '+%F %T')] DONE it2" >> $LOG/queue_it2.txt
