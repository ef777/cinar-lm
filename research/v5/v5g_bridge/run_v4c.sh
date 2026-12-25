#!/usr/bin/env bash
# V5-G v4c: yalnız-parse + çekirdek çağrı kuralı etiketleri (conv=1); yumuşak + sert değerlendirme
cd "$(dirname "$0")/../../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5/v5g_bridge/logs
while [ ! -f $LOG/queue_v4_done.txt ]; do sleep 20; done
C="--model bridge --ce_w 0 --trace_w 0 --st_gate 0 --conv 1 --steps 4000 --log_every 500 --ev_w 10"
$PY research/v5/v5g_bridge/bridge.py $C --tag _v4c_p10 --seed 0 > $LOG/bridge_v4c_p10_s0.log 2>&1
$PY research/v5/v5g_bridge/bridge.py $C --lit_frac 0.25 --tag _v4c_p10_lit --seed 0 > $LOG/bridge_v4c_p10_lit_s0.log 2>&1
echo DONE > $LOG/queue_v4c_done.txt
