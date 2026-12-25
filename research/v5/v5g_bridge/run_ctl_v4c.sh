#!/usr/bin/env bash
# V5-G eşit bütçe kontrolü: body_aux 4000 adım, ev_w=10, conv=1 (v4c köprüsüyle aynı veri/adım)
cd "$(dirname "$0")/../../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5/v5g_bridge/logs
while [ ! -f $LOG/queue_v4d_done.txt ]; do sleep 20; done
C="--model body_aux --st_gate 0 --conv 1 --steps 4000 --log_every 500 --ev_w 10"
$PY research/v5/v5g_bridge/bridge.py $C --tag _v4c --seed 0 > $LOG/body_aux_v4c_s0.log 2>&1
$PY research/v5/v5g_bridge/bridge.py $C --lit_frac 0.25 --tag _v4c_lit --seed 0 > $LOG/body_aux_v4c_lit_s0.log 2>&1
echo DONE > $LOG/queue_ctl_done.txt
