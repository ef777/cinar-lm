#!/usr/bin/env bash
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p7_math/logs
pin() { powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match '$1' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null; }
for s in 0 1 2; do for sys in pendulum kepler; do
  name=p7c_${sys}_hnn_dim_s$s
  [ -f results/v5_2/p7_math/$name.json ] && continue
  while [ $(powershell -NoProfile -c "(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'p7c_physics.py|train_p7.py|math_pilot.py' -and \$_.Name -match 'python' }).Count") -ge 6 ]; do sleep 20; done
  echo "[$(date '+%F %T')] START $name" >> $LOG/queue_p7c_ek1.txt
  ( OMP_NUM_THREADS=2 $PY research/v5_2/p7_math/p7c_physics.py --system $sys --arm hnn_dim --seed $s > $LOG/$name.log 2>&1; echo "[$(date '+%F %T')] END $name rc=$?" >> $LOG/queue_p7c_ek1.txt ) &
  sleep 6; pin 'p7c_physics.py'
done; done
wait
echo "[$(date '+%F %T')] DONE p7c_ek1" >> $LOG/queue_p7c_ek1.txt
