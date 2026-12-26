#!/usr/bin/env bash
# P3c-b kuyruğu (A770, tek iş): P3b kuyruğu ve P3c-a bittikten sonra.
cd "$(dirname "$0")/../../.."
PY="/e/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
LOG=results/v5_2/p3c/p3c_b/logs
mkdir -p $LOG
until [ -f results/v5_2/p3_program/p3b/logs/queue_p3b_done.txt ]; do sleep 60; done
until grep -q DONE results/v5_2/p3c/logs/queue.txt 2>/dev/null; do sleep 60; done
$PY research/v5_2/p3c/select_wpc8.py > $LOG/select.log 2>&1
WPC=$($PY -c "import json;print(json.load(open('results/v5_2/p3c/wpc8_select_val.json',encoding='utf-8'))['selected']['w_pc'])")
REM=$($PY -c "import json;print(json.load(open('results/v5_2/p3c/wpc8_select_val.json',encoding='utf-8'))['selected']['rem'])")
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
echo "[$(date '+%F %T')] W_PC $WPC REM $REM" >> $LOG/queue.txt
for s in 0 1 2; do
  q P3c_b_s$s $PY research/v5_2/p3c/train_p3c.py --seed $s --w_pc "$WPC" --rem "$REM" || q P3c_b_s${s}_retry $PY research/v5_2/p3c/train_p3c.py --seed $s --w_pc "$WPC" --rem "$REM"
done
echo DONE > $LOG/queue_p3c_b_done.txt
