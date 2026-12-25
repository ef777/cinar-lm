#!/usr/bin/env bash
# V5-G sıralı koşu kuyruğu (A770 XPU). Kullanım: bash research/v5/v5g_bridge/run_all.sh
cd "$(dirname "$0")/../../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5/v5g_bridge/logs
$PY research/v5/v5g_bridge/bridge.py --model oracle_packet > $LOG/oracle_packet.log 2>&1
$PY research/v5/v5g_bridge/bridge.py --model bridge --seed 0 > $LOG/bridge_s0.log 2>&1
$PY research/v5/v5g_bridge/bridge.py --model body_aux --seed 0 > $LOG/body_aux_s0.log 2>&1
$PY research/v5/v5g_bridge/bridge.py --model bridge --lit_frac 0.25 --tag _lit --seed 0 > $LOG/bridge_lit_s0.log 2>&1
$PY research/v5/v5g_bridge/bridge.py --model bridge --parse_w 0 --trace_w 0 --skip 0 --tag _noalign --seed 0 > $LOG/bridge_noalign_s0.log 2>&1
echo DONE > $LOG/queue_done.txt
