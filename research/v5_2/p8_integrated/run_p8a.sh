#!/usr/bin/env bash
# P8a (CPU, sıralı; boşta öncelik): NL tanısı (kapılı) + köprü testi alt kümesi k=0/k=1.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
OUT=results/v5_2/p8_integrated
LOG=$OUT/logs; mkdir -p $LOG
pin() { powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match '$1' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null; }
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; ( OMP_NUM_THREADS=4 "$@" > $LOG/$name.log 2>&1 ) & local pid=$!; sleep 8; pin 'diag_false_activation.py|eval_v52p.py'; wait $pid; echo "[$(date '+%F %T')] END $name rc=$?" >> $LOG/queue.txt; }
for m in P:0 P:1 P:2 A:0 A:1 A:2; do
  t=${m/:/}
  [ -f $OUT/diag_false_act_${t}_ev1.json ] || q nl_${t}_ev1 $PY research/v5_2/p8_integrated/diag_false_activation.py --model $m --min_events 1
done
for m in P:1 P:2 A:1 A:2; do
  t=${m/:/}
  [ -f $OUT/diag_false_act_${t}.json ] || q nl_${t}_ev0 $PY research/v5_2/p8_integrated/diag_false_activation.py --model $m --min_events 0
done
for s in 0 1 2; do for k in 1 0; do
  f=$OUT/v52p_A_s${s}_test_n64_ev${k}_cpu.json
  [ -f $f ] || q bridge_s${s}_ev${k} $PY research/v5_2/eval_v52p.py --seed $s --split test --n 64 --device cpu --greedy 0 --variants bridge --oracle 0 --min_events $k --out_dir $OUT
done; done
echo "[$(date '+%F %T')] DONE p8a" >> $LOG/queue.txt
