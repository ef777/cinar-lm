#!/usr/bin/env bash
# V5.2b kuyruğu (A770, tek iş). Önce mevcut işler: ön kayıtlı V5.2a kuyruğu (queue_v52a_done.txt) bitene kadar bekler.
# Çekirdek: DESIGN Ek 1 doğrulama seçimi (core_select_val.json). Başta: GPU'da segfault (rc=139) ile çöken V5.2a+ değerlendirmelerinin
# yeniden koşusu. Değerlendirmeler çökerse bir kez yeniden denenir (faulthandler açık).
cd "$(dirname "$0")/../../.."
PY="/e/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
LOG=results/v5_2/v52b/logs
mkdir -p $LOG
until [ -f results/v5_2/v52a/logs/queue_v52a_done.txt ]; do sleep 60; done
until [ -f results/v5_2/p3c/p3c_b/logs/queue_p3c_b_done.txt ]; do sleep 60; done   # sıra (09:30 kararı): P3c-b önce
until [ -f results/v5_2/v52b/core_select_val.json ]; do sleep 60; done
CORE=E:/cinar_cikti/v5_2/$($PY -c "import json;print(json.load(open('results/v5_2/v52b/core_select_val.json',encoding='utf-8'))['selected'])").pt
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
qr() { q "$@" || { local n=$1; shift; q ${n}_retry "$@"; }; }
echo "[$(date '+%F %T')] CORE $CORE" >> $LOG/queue.txt
for s in 0 1 2; do
  [ -f results/v5_2/v52a_plus/v52p_A_s${s}_test.json ] || qr fix_evalAp_s$s $PY research/v5_2/eval_v52p.py --seed $s
done
for s in 0 1 2; do
  q B_s$s $PY research/v5_2/v52b/train_v52b.py --seed $s --core $CORE
  qr evalB_s$s $PY research/v5_2/v52b/eval_v52b.py --seed $s
done
q regress_V_s0 $PY research/v5_2/regress_v52a.py --model V:0
q summarize $PY research/v5_2/v52b/summarize_v52b.py
echo DONE > $LOG/queue_v52b_done.txt
