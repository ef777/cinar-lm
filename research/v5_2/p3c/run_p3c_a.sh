#!/usr/bin/env bash
# P3c-a: ISA-8 W_pc 3 tohum (CPU, paralel) -> özet. REM v3 (DESIGN Ek 1).
cd "$(dirname "$0")/../../.."
PY="/e/code/turkce_llm/.venv/Scripts/python.exe"
LOG=results/v5_2/p3c/logs
mkdir -p $LOG
for s in 0 1 2; do
  ( echo "[$(date '+%F %T')] START pc8 s$s" >> $LOG/queue.txt
    OMP_NUM_THREADS=2 $PY research/v5_2/p3c/train_pc8.py --seed $s --rem "E:\\cinar_cikti\\v5_2\\p3c\\rem_v3_s$s.pt" > $LOG/pc8_s$s.log 2>&1
    echo "[$(date '+%F %T')] END pc8 s$s rc=$?" >> $LOG/queue.txt ) &
done
wait
echo DONE >> $LOG/queue.txt
