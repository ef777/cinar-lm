#!/usr/bin/env bash
# P1 v2 (DESIGN Ek 2): counter2 + counter2_ctx, 3 tohum, CPU boşta öncelik
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
L=results/v5_2/p1_syntax/logs
S=research/v5_2/p1_syntax/train_p1.py
log() { echo "[$(date '+%F %T')] $*" >> $L/queue.txt; }
for s in 0 1 2; do
  log "START v2 seed $s"
  for v in counter2 counter2_ctx; do
    OMP_NUM_THREADS=2 $PY $S --variant $v --seed $s --steps 1500 --B 24 --aux_w 1.0 > $L/${v}_s$s.log 2>&1 &
  done
  wait
  log "END v2 seed $s"
done
log "DONE v2"
