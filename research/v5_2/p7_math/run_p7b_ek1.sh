#!/usr/bin/env bash
# P7b Ek 1 (kapsam) kuyruğu (CPU): P7c bitince; en çok 3 eşzamanlı.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p7_math/logs
until grep -q "DONE p7c" $LOG/queue_p7c.txt 2>/dev/null; do sleep 30; done
echo "[$(date '+%F %T')] START p7b_ek1" >> $LOG/queue_p7b_ek1.txt
pin() { powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match '$1' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null; }
B="--task poly --reader signed --E 8 --lit 32 --data cov"
for s in 0 1 2; do
  for v in alg noproc_aux; do
    name=p7b_${v}_cov_s$s
    [ -f results/v5_2/p7_math/$name.json ] && continue
    while [ $(powershell -NoProfile -c "(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'p7c_physics.py|train_p7.py|math_pilot.py' -and \$_.Name -match 'python' }).Count") -ge 6 ]; do sleep 20; done
    echo "[$(date '+%F %T')] START $name" >> $LOG/queue_p7b_ek1.txt
    ( OMP_NUM_THREADS=2 $PY research/v5_2/p7_math/train_p7.py --variant $v --seed $s $B > $LOG/$name.log 2>&1; echo "[$(date '+%F %T')] END $name rc=$?" >> $LOG/queue_p7b_ek1.txt ) &
    sleep 6; pin 'train_p7.py'
  done
done
wait
echo "[$(date '+%F %T')] DONE p7b_ek1" >> $LOG/queue_p7b_ek1.txt
