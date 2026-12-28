#!/usr/bin/env bash
# P4 GPU kuyruğu: P3b kuyruğu bitince (tek GPU işi kuralı). Öncelik sırası DESIGN.md §4.
cd /c/Users/efe/cinar-lm
PY="E:/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
LOG=results/v5_2/p4_supervision/logs
mkdir -p $LOG
source research/v5_2/mem_guard.sh
# DESIGN Ek 2 (12-28 23:40): adım-sonu empty_cache kancası bu 14M modelde XPU DEVICE_LOST veriyor → P4'te kanca KAPALI.
unset PYTHONPATH CINAR_XPU_EMPTY_EVERY CINAR_XPU_REPORT CINAR_XPU_FRAC
until [ -f results/v5_2/p3_program/p3b/logs/queue_p3b_done.txt ]; do sleep 120; done   # düzeltme 12-26 17:30: P3b bitiş dosyası p3b/logs altında
q() { local name=$1; shift; mem_wait; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
T=research/v5_2/p4_supervision/train_p4.py
run() { local m=$1 f=$2 fs=$3 s=$4; local nm="p4_${m}_f${fs}_s$s"
  [ -f results/v5_2/p4_supervision/$nm.json ] && return 0
  q $nm $PY $T --method $m --label_frac $f --seed $s || q ${nm}_retry $PY $T --method $m --label_frac $f --seed $s; }
for s in 0 1 2; do
  run lab 1.0 100 $s; run lab 0.1 010 $s; run evst 0.1 010 $s
done
for s in 0 1 2; do run self 0.1 010 $s; run final 0.1 010 $s; done
run evst 0.5 050 0; run lab 0.5 050 0; run evst 0.02 002 0; run lab 0.02 002 0; run evst 0.0 000 0; run final 0.0 000 0
# Ek 1 (2026-12-27): yalnız-nihai-cevap (f=0) ve düşük etiket (f=0,02) koşulları 3 tohuma tamamlanır.
for s in 1 2; do run evst 0.0 000 $s; run final 0.0 000 $s; run evst 0.02 002 $s; run lab 0.02 002 $s; done
echo DONE > $LOG/queue_p4_done.txt
