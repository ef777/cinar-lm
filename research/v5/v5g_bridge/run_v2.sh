#!/usr/bin/env bash
# V5-G v2 kuyruğu: olay-ağırlıklı op kaybı (ev_w=10) + sert straight-through adım kapısı
cd "$(dirname "$0")/../../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5/v5g_bridge/logs
$PY research/v5/v5g_bridge/bridge.py --model bridge --tag _v2 --seed 0 > $LOG/bridge_v2_s0.log 2>&1
$PY research/v5/v5g_bridge/bridge.py --model body_aux --tag _v2 --seed 0 > $LOG/body_aux_v2_s0.log 2>&1
$PY research/v5/v5g_bridge/bridge.py --model bridge --lit_frac 0.25 --tag _lit_v2 --seed 0 > $LOG/bridge_lit_v2_s0.log 2>&1
echo DONE > $LOG/queue_v2_done.txt
