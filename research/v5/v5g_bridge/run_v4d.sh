#!/usr/bin/env bash
# V5-G v4d keşif (DESIGN.md Ek A): v4c + lit + eğitimde %50 ELSE'siz IF sözdizimi
cd "$(dirname "$0")/../../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5/v5g_bridge/logs
while [ ! -f $LOG/queue_v4c_seeds_done.txt ]; do sleep 20; done
C="--model bridge --ce_w 0 --trace_w 0 --st_gate 0 --conv 1 --steps 4000 --log_every 500 --ev_w 10 --lit_frac 0.25 --no_else_p 0.5"
$PY research/v5/v5g_bridge/bridge.py $C --tag _v4d_noelse --seed 0 > $LOG/bridge_v4d_noelse_s0.log 2>&1
$PY research/v5/v5g_bridge/diag_family.py 'E:\cinar_cikti\v5\v5g_bridge\v5g_bridge_v4d_noelse_s0.pt' --n 512 > $LOG/v4d_family.log 2>&1
echo DONE > $LOG/queue_v4d_done.txt
