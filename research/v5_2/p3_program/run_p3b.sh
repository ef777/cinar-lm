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
until [ -f results/v5_2/v52b/logs/queue_v52b_it2_done.txt ]; do sleep 60; done   # DESIGN_P3b Ek 2: önce V5.2b iterasyon 2
until grep -q DONE results/v5_2/p3_program/logs/queue.txt 2>/dev/null; do sleep 60; done
# 12-28 16:45: Claude Code bellek baskısında kuyruğu sonlandırdı (P3b_s1 st~400) → yeniden başlatma idempotent:
# W_pc seçimi varsa yeniden koşmaz; JSON'u olan tohum atlanır.
[ -f results/v5_2/p3_program/wpc_select_val.json ] || $PY research/v5_2/p3_program/select_wpc.py > $LOG/select_wpc.log 2>&1
WPC=$($PY -c "import json;print(json.load(open('results/v5_2/p3_program/wpc_select_val.json',encoding='utf-8'))['selected'])")
q() { local name=$1; shift; mem_wait; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
echo "[$(date '+%F %T')] W_PC $WPC" >> $LOG/queue.txt
# Ek 2 kuralı: it2 hipotezi (I1 ve I2 PASS) desteklenirse doğrulanmış mekanizma aktarılır; aksi halde ön kayıtlı P3b.
IT2=$($PY -c "import json;g=json.load(open('results/v5_2/v52b/SUMMARY_it2_test2.json',encoding='utf-8'))['gates'];ok=[v['status'] for k,v in g.items() if k.startswith(('I1','I2'))];print(int(len(ok)==2 and all(x=='PASS' for x in ok)))" 2>/dev/null || echo 0)
if [ "$IT2" = "1" ]; then EXTRA="--init_from v52b_bridge_it2_s{seed} --cnt_gate_w 1.0 --tag _it2"; TAG=_it2; else EXTRA=""; TAG=""; fi
echo "[$(date '+%F %T')] EK2 it2_destek=$IT2 kol=${TAG:-on_kayit} ek_argumanlar: $EXTRA" >> $LOG/queue.txt
for s in 0 1 2; do
  [ -f $RES/p3b_train${TAG}_s$s.json ] && continue
  A="research/v5_2/p3_program/train_p3b.py --seed $s --w_pc $WPC $EXTRA"
  q P3b${TAG}_s$s $PY $A && continue
  if [ ! -f /e/cinar_cikti/v5_2/p3b_noproc${TAG}_s$s.pt ]; then q P3b${TAG}_s${s}_retry $PY $A && continue; fi
  for k in 1 2 3; do
    [ -f $RES/p3b_train${TAG}_s$s.json ] && break
    [ -f /e/cinar_cikti/v5_2/p3b_noproc${TAG}_s$s.pt ] && q P3b${TAG}_s${s}_evalresume$k $PY $A --eval_only 1
  done
done
q regress_L${TAG}_s0 $PY research/v5_2/regress_v52a.py --model L:0 ${TAG:+--tag $TAG}
echo DONE > $LOG/queue_p3b_done.txt
