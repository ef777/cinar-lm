#!/usr/bin/env bash
# V5.2a+ kuyruğu (A770, tek iş). V5.2a Faz A (evalA_s2) bitince başlar; bitince PAUSE kaldırılır ve ön kayıtlı
# V5.2a kuyruğu (gerileme/akış/Faz B) kaldığı yerden devam eder.
cd "$(dirname "$0")/../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/v52a_plus/logs
QA=results/v5_2/v52a/logs/queue.txt
W=E:/cinar_cikti/v5_2
mkdir -p $LOG
until grep -q "END evalA_s2" $QA 2>/dev/null; do sleep 30; done
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
for s in 0 1 2; do
  until [ -f $W/core_v2_sel_s$s.pt ]; do sleep 30; done
  q Ap_s$s $PY research/v5_2/train_v52p.py --seed $s --core_v2 $W/core_v2_sel_s$s.pt
  q evalAp_s$s $PY research/v5_2/eval_v52p.py --seed $s
done
q regress_P_s0 $PY research/v5_2/regress_v52a.py --model P:0
rm -f results/v5_2/PAUSE_QUEUE
echo "[$(date '+%F %T')] PAUSE kaldirildi -> V5.2a kuyrugu devam" >> $LOG/queue.txt
echo DONE > $LOG/queue_v52p_done.txt
