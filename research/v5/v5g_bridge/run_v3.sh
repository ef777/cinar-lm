#!/usr/bin/env bash
# V5-G v3: ev_w=10 baştan + sert kapı son %40'ta (v3) ; ablasyon: yalnız ev_w=10, sert kapı yok (v3a)
cd "$(dirname "$0")/../../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5/v5g_bridge/logs
$PY research/v5/v5g_bridge/bridge.py --model bridge --tag _v3 --st_from 0.6 --seed 0 > $LOG/bridge_v3_s0.log 2>&1
$PY research/v5/v5g_bridge/bridge.py --model bridge --tag _v3a_nost --st_gate 0 --seed 0 > $LOG/bridge_v3a_nost_s0.log 2>&1
echo DONE > $LOG/queue_v3_done.txt
