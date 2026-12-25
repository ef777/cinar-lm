#!/usr/bin/env bash
# V5-G v4c 3-tohum doğrulama (tohum 1, 2; tohum 0 run_v4c.sh'de)
cd "$(dirname "$0")/../../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5/v5g_bridge/logs
while [ ! -f $LOG/queue_v4c_done.txt ]; do sleep 20; done
C="--model bridge --ce_w 0 --trace_w 0 --st_gate 0 --conv 1 --steps 4000 --log_every 500 --ev_w 10"
for s in 1 2; do
  $PY research/v5/v5g_bridge/bridge.py $C --tag _v4c_p10 --seed $s > $LOG/bridge_v4c_p10_s$s.log 2>&1
  $PY research/v5/v5g_bridge/bridge.py $C --lit_frac 0.25 --tag _v4c_p10_lit --seed $s > $LOG/bridge_v4c_p10_lit_s$s.log 2>&1
done
echo DONE > $LOG/queue_v4c_seeds_done.txt
