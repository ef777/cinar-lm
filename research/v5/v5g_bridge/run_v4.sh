#!/usr/bin/env bash
# V5-G v4: yalnız-parse eğitim (ce_w=0, trace_w=0; çekirdek eğitimde koşmaz), 4000 adım
cd "$(dirname "$0")/../../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5/v5g_bridge/logs
while [ ! -f $LOG/queue_v3_done.txt ]; do sleep 20; done
C="--model bridge --ce_w 0 --trace_w 0 --st_gate 0 --steps 4000 --log_every 500 --seed 0"
$PY research/v5/v5g_bridge/bridge.py $C --ev_w 10 --tag _v4_p10 > $LOG/bridge_v4_p10_s0.log 2>&1
$PY research/v5/v5g_bridge/bridge.py $C --ev_w 1 --tag _v4_p1 > $LOG/bridge_v4_p1_s0.log 2>&1
$PY research/v5/v5g_bridge/bridge.py $C --ev_w 10 --lit_frac 0.25 --tag _v4_p10_lit > $LOG/bridge_v4_p10_lit_s0.log 2>&1
echo DONE > $LOG/queue_v4_done.txt
