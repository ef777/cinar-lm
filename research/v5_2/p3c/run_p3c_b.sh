#!/usr/bin/env bash
# P3c-b kuyruğu (A770, tek iş): V5.2a kuyruğu ve P3c-a bittikten sonra (V5.2b ve P3b bundan sonra; P3c-b onlara bağlı değil).
# Dayanıklılık: değerlendirme aşama aşama kaydedilir; süreç çökerse (ör. XPU segfault rc=139) ağırlık varsa yalnız-değerlendirme
# ile kaldığı yerden en çok 3 kez devam edilir; ağırlık yoksa eğitim bir kez yeniden denenir.
cd "$(dirname "$0")/../../.."
PY="/e/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
LOG=results/v5_2/p3c/p3c_b/logs
RES=results/v5_2/p3c/p3c_b
OUT=/e/cinar_cikti/v5_2/p3c
mkdir -p $LOG
until [ -f results/v5_2/v52a/logs/queue_v52a_done.txt ]; do sleep 60; done   # sıra (09:30 kararı): V5.2a -> P3c-b -> V5.2b -> P3b
until grep -q DONE results/v5_2/p3c/logs/queue.txt 2>/dev/null; do sleep 60; done
$PY research/v5_2/p3c/select_wpc8.py > $LOG/select.log 2>&1
WPC=$($PY -c "import json;print(json.load(open('results/v5_2/p3c/wpc8_select_val.json',encoding='utf-8'))['selected']['w_pc'])")
REM=$($PY -c "import json;print(json.load(open('results/v5_2/p3c/wpc8_select_val.json',encoding='utf-8'))['selected']['rem'])")
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
echo "[$(date '+%F %T')] W_PC $WPC REM $REM" >> $LOG/queue.txt
for s in 0 1 2; do
  A="research/v5_2/p3c/train_p3c.py --seed $s --w_pc $WPC --rem $REM"
  q P3c_b_s$s $PY $A && continue
  if [ ! -f $OUT/p3c_b_s$s.pt ]; then q P3c_b_s${s}_retry $PY $A && continue; fi
  for k in 1 2 3; do
    [ -f $RES/p3c_b_s$s.json ] && break
    [ -f $OUT/p3c_b_s$s.pt ] && q P3c_b_s${s}_evalresume$k $PY $A --eval_only 1
  done
done
echo DONE > $LOG/queue_p3c_b_done.txt
