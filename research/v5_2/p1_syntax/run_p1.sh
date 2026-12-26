#!/usr/bin/env bash
# P1 pilot (ön kayıt: research/v5_2/p1_syntax/DESIGN.md). CPU, tohum başına 5 varyant paralel (2 iş parçacığı).
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
L=results/v5_2/p1_syntax/logs
S=research/v5_2/p1_syntax/train_p1.py
log() { echo "[$(date '+%F %T')] $*" >> $L/queue.txt; }
log "START rule"; $PY $S --variant rule > $L/rule.log 2>&1; log "END rule rc=$?"
for s in 0 1 2; do
  log "START seed $s"
  for v in flat flat_cov softstack counter counter_ctx; do
    OMP_NUM_THREADS=2 $PY $S --variant $v --seed $s --steps 1500 --B 24 > $L/${v}_s$s.log 2>&1 &
  done
  wait
  log "END seed $s"
done
$PY research/v5_2/p1_syntax/summarize_p1.py > $L/summarize.log 2>&1
log "DONE"
