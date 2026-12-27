#!/usr/bin/env bash
# P3b kuyruğu (A770, tek iş): V5.2b kuyruğu ve P3a bittikten sonra. W_pc yalnız P3a doğrulamasıyla seçilir.
# Dayanıklılık: test aşama aşama kaydedilir; süreç çökerse ağırlıklar varsa yalnız-değerlendirme ile en çok 3 kez devam;
# ağırlık yoksa eğitim bir kez yeniden denenir.
cd "$(dirname "$0")/../../.."
PY="/e/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
LOG=results/v5_2/p3_program/p3b/logs
RES=results/v5_2/p3_program/p3b
mkdir -p $LOG
source research/v5_2/mem_guard.sh
until [ -f results/v5_2/v52b/logs/queue_v52b_done.txt ]; do sleep 60; done
until grep -q DONE results/v5_2/p3_program/logs/queue.txt 2>/dev/null; do sleep 60; done
$PY research/v5_2/p3_program/select_wpc.py > $LOG/select_wpc.log 2>&1
WPC=$($PY -c "import json;print(json.load(open('results/v5_2/p3_program/wpc_select_val.json',encoding='utf-8'))['selected'])")
q() { local name=$1; shift; mem_wait; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
echo "[$(date '+%F %T')] W_PC $WPC" >> $LOG/queue.txt
for s in 0 1 2; do
  A="research/v5_2/p3_program/train_p3b.py --seed $s --w_pc $WPC"
  q P3b_s$s $PY $A && continue
  if [ ! -f /e/cinar_cikti/v5_2/p3b_noproc_s$s.pt ]; then q P3b_s${s}_retry $PY $A && continue; fi
  for k in 1 2 3; do
    [ -f $RES/p3b_train_s$s.json ] && break
    [ -f /e/cinar_cikti/v5_2/p3b_noproc_s$s.pt ] && q P3b_s${s}_evalresume$k $PY $A --eval_only 1
  done
done
q regress_L_s0 $PY research/v5_2/regress_v52a.py --model L:0
echo DONE > $LOG/queue_p3b_done.txt
