#!/usr/bin/env bash
# P7a kuyruğu (CPU, boşta öncelik, en çok 4 eşzamanlı koşu). Ön kayıt research/v5_2/p7_math/DESIGN.md.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p7_math/logs
mkdir -p $LOG
until grep -q "DONE it3" results/v5_2/p6_adaptive/logs/queue.txt 2>/dev/null; do sleep 30; done   # CPU çekişmesi: P6 iterasyon 3 bitsin
echo "[$(date '+%F %T')] START" >> $LOG/queue.txt
pin() { powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match '$1' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null; }
jobs_list=()
for s in 0 1 2; do
  for v in alg noproc noproc_aux; do jobs_list+=("research/v5_2/p7_math/train_p7.py --variant $v --seed $s|p7a_${v}_s$s"); done
  for v in alg noproc noproc_aux; do jobs_list+=("research/v5_2/p7_math/train_p7.py --variant $v --data cov --seed $s|p7a_${v}_cov_s$s"); done
  for m in cinar_semantic_proto cinar_ce_only transformer_math; do
    jobs_list+=("research/v5/v5d_math/math_pilot.py --task linear_eq --model $m --seed $s --device cpu --out_dir results/v5_2/p7_math/v5d_rerun|v5d_${m}_s$s"); done
done
for j in "${jobs_list[@]}"; do
  cmd=${j%%|*}; name=${j##*|}
  while [ $(powershell -NoProfile -c "(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'train_p7.py|math_pilot.py' -and \$_.Name -match 'python' }).Count") -ge 6 ]; do sleep 20; done
  echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt
  ( OMP_NUM_THREADS=2 $PY $cmd > $LOG/$name.log 2>&1; echo "[$(date '+%F %T')] END $name rc=$?" >> $LOG/queue.txt ) &
  sleep 6; pin 'train_p7.py|math_pilot.py'
done
wait
echo "[$(date '+%F %T')] DONE" >> $LOG/queue.txt
