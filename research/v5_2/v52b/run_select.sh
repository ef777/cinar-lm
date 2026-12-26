#!/usr/bin/env bash
cd "$(dirname "$0")/../../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
L=results/v5_2/v52b/logs
OMP_NUM_THREADS=2 $PY research/v5_2/p2_core/eval_core_long.py --cores core_v2_p2h4_s0,core_v2_p2h4_s1,core_v2_p2h4_s2,core_v2_v52b_cand_s1,core_v2_v52b_cand_s2 --out results/v5_2/v52b/core_long_val_v52b.json > $L/core_long_val_v52b.log 2>&1
OMP_NUM_THREADS=2 $PY research/v5_2/p2_core/eval_core_p1.py --cores core_v2_p2h4_s0,core_v2_p2h4_s1,core_v2_p2h4_s2 --caps 12 --out results/v5_2/v52b/core_on_p1_val_v52b.json > $L/core_on_p1_val_v52b.log 2>&1
$PY research/v5_2/v52b/select_core.py > $L/select_core.log 2>&1
