#!/usr/bin/env bash
# V5.2b iterasyon 2 kuyruğu (ön kayıt: research/v5_2/v52b/DESIGN_it2.md). A770, tek iş.
# Ek 1 (2026-12-27 ~21:05, kullanıcı talimatı): V5.2b kuyruğundan HEMEN sonra, P3b'den ÖNCE başlar (queue_v52b_done.txt).
# Tek değişiklik: --cnt_gate_w 1.0 (sayım kapısı ara gözetimi). Birincil test: yeni bağımsız test2; ikincil: eski test.
cd "$(dirname "$0")/../../.."
PY="/e/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
LOG=results/v5_2/v52b/logs
R=results/v5_2/v52b
mkdir -p $LOG
source research/v5_2/mem_guard.sh
until [ -f $LOG/queue_v52b_done.txt ]; do sleep 60; done
CORE=E:/cinar_cikti/v5_2/$($PY -c "import json;print(json.load(open('results/v5_2/v52b/core_select_val.json',encoding='utf-8'))['selected'])").pt
Q=$LOG/queue_it2.txt
q() { local name=$1; shift; mem_wait; echo "[$(date '+%F %T')] START $name" >> $Q; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $Q; return $rc; }
echo "[$(date '+%F %T')] CORE $CORE" >> $Q
for s in 0 1 2; do
  T="research/v5_2/v52b/train_v52b.py --seed $s --core $CORE --resume 1 --cnt_gate_w 1.0 --tag _it2"
  for k in 0 1 2 3; do
    [ -f $R/v52b_train_it2_s$s.json ] && break
    q it2_B_s${s}$([ $k -gt 0 ] && echo _resume$k) $PY $T
  done
  [ -f $R/v52b_train_it2_s$s.json ] || continue
  for sp in test2 test; do
    for k in 0 1 2 3; do
      [ -f $R/v52b_it2_s${s}_$sp.json ] && break
      q it2_eval_${sp}_s${s}$([ $k -gt 0 ] && echo _resume$k) $PY research/v5_2/v52b/eval_v52b.py --seed $s --tag _it2 --split $sp
    done
  done
done
for k in 0 1 2; do
  [ -f $R/diag_count_it2_val_python.json ] && break
  q it2_diag$([ $k -gt 0 ] && echo _retry$k) $PY research/v5_2/v52b/diag_count.py --tag _it2 --seeds 0,1,2 --regimes deep,cascade --n 24 --fmt python --device xpu
done
q it2_regress_V_s0 $PY research/v5_2/regress_v52a.py --model V:0 --tag _it2
# Ek 2 (raporlanır, kapı değil): P8a kanıt kapısı açık (min_events=1) — V5.2b ve it2 tohum 0
q it2_regress_V_s0_ev1 $PY research/v5_2/regress_v52a.py --model V:0 --tag _it2 --min_events 1
q regress_V_s0_ev1 $PY research/v5_2/regress_v52a.py --model V:0 --min_events 1
q it2_summarize_test2 $PY research/v5_2/v52b/summarize_v52b.py --tag _it2 --split test2
q it2_summarize_test $PY research/v5_2/v52b/summarize_v52b.py --tag _it2 --split test
echo "[$(date '+%F %T')] DONE" >> $Q
echo done > $LOG/queue_v52b_it2_done.txt
