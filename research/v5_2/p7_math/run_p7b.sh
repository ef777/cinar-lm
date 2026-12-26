#!/usr/bin/env bash
# P7b kuyruğu (CPU): P7a iterasyon 2 bitince; en çok 3 eşzamanlı.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p7_math/logs
until grep -q "DONE it2" $LOG/queue_it2.txt 2>/dev/null; do sleep 30; done
echo "[$(date '+%F %T')] START p7b" >> $LOG/queue_p7b.txt
pin() { powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match '$1' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null; }
B="--task poly --reader signed --E 8 --lit 32"
jobs_list=()
for s in 0 1 2; do
  for v in alg noproc noproc_aux; do jobs_list+=("research/v5_2/p7_math/train_p7.py --variant $v --seed $s $B|p7b_${v}_s$s"); done
  for m in cinar_semantic_proto cinar_ce_only transformer_math; do
    jobs_list+=("research/v5/v5d_math/math_pilot.py --task poly_equiv --model $m --seed $s --device cpu --out_dir results/v5_2/p7_math/v5d_rerun|v5d_poly_${m}_s$s"); done
done
for j in "${jobs_list[@]}"; do
  cmd=${j%%|*}; name=${j##*|}
  while [ $(powershell -NoProfile -c "(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'train_p7.py|math_pilot.py' -and \$_.Name -match 'python' }).Count") -ge 6 ]; do sleep 20; done
  echo "[$(date '+%F %T')] START $name" >> $LOG/queue_p7b.txt
  ( OMP_NUM_THREADS=2 $PY $cmd > $LOG/$name.log 2>&1; echo "[$(date '+%F %T')] END $name rc=$?" >> $LOG/queue_p7b.txt ) &
  sleep 6; pin 'train_p7.py|math_pilot.py'
done
wait
echo "[$(date '+%F %T')] DONE p7b" >> $LOG/queue_p7b.txt
