#!/usr/bin/env bash
# P3a ana koşular (DESIGN Ek 2): CPU, 2 şerit, boşta öncelik (çağıran pinler). Yeni kilitli test tohumu 8_700_000.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
S=research/v5_2/p3_program/train_p3.py
L=results/v5_2/p3_program/logs
mkdir -p $L
log() { echo "[$(date '+%F %T')] $*" >> $L/queue.txt; }
lane() {
  for job in "$@"; do
    set -- $job
    log "START $1 s$2"
    OMP_NUM_THREADS=2 $PY $S --variant ${1%_table} --seed $2 $( [ "$1" = pc_table ] && echo "--param table --tag _table" ) --steps 400 > $L/p3_$1_s$2.log 2>&1
    log "END $1 s$2 rc=$?"
  done
}
lane "pc 0" "final_only 0" "pc_table 0" "gru 0" "nopc 0" "pc 2" "final_only 2" &
lane "pc 1" "final_only 1" "pc_table 1" "gru 1" "pc_table 2" "gru 2" &
wait
log "DONE"
