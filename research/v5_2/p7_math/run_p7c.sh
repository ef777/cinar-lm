#!/usr/bin/env bash
# P7c kuyruğu (CPU): P7b bitince; en çok 3 eşzamanlı (venv başlatıcısı ×2 = 6 süreç).
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p7_math/logs
until grep -q "DONE p7b" $LOG/queue_p7b.txt 2>/dev/null; do sleep 30; done
echo "[$(date '+%F %T')] START p7c" >> $LOG/queue_p7c.txt
pin() { powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match '$1' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null; }
jobs_list=()
for s in 0 1 2; do
  for sys in pendulum kepler rigid; do
    for arm in geo geo_dim plain hnn mlp; do
      [ "$sys" = rigid ] && [ "$arm" = geo_dim ] && continue
      jobs_list+=("$sys $arm $s")
    done
  done
done
for j in "${jobs_list[@]}"; do
  set -- $j; name=p7c_$1_$2_s$3
  [ -f results/v5_2/p7_math/$name.json ] && continue
  while [ $(powershell -NoProfile -c "(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'p7c_physics.py|train_p7.py|math_pilot.py' -and \$_.Name -match 'python' }).Count") -ge 6 ]; do sleep 20; done
  echo "[$(date '+%F %T')] START $name" >> $LOG/queue_p7c.txt
  ( OMP_NUM_THREADS=2 $PY research/v5_2/p7_math/p7c_physics.py --system $1 --arm $2 --seed $3 > $LOG/$name.log 2>&1; echo "[$(date '+%F %T')] END $name rc=$?" >> $LOG/queue_p7c.txt ) &
  sleep 6; pin 'p7c_physics.py'
done
wait
echo "[$(date '+%F %T')] DONE p7c" >> $LOG/queue_p7c.txt
