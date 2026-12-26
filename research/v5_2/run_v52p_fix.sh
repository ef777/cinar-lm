#!/usr/bin/env bash
# V5.2a+ test değerlendirmesi onarımı: tek süreçli XPU değerlendirmesi segfault (rc=139) verirse rejim başına ayrı süreç.
# Sıra: V5.2a+ kuyruğu biter -> (eski gpu_turn ile bekleyen) regress_A_s0 biter -> parçalar -> PAUSE_QUEUE_FIX kaldırılır.
cd "$(dirname "$0")/../.."
PY="/e/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
LOG=results/v5_2/v52a_plus/logs
R=results/v5_2/v52a_plus
QA=results/v5_2/v52a/logs/queue.txt
until [ -f $LOG/queue_v52p_done.txt ]; do sleep 30; done
until grep -q "END regress_A_s0" $QA 2>/dev/null; do sleep 10; done
REGS=$($PY -c "import sys; sys.path.insert(0,'.'); from research.v5_2 import v52_data as D; print(' '.join(D.REGIMES52))")
for s in 0 1 2; do
  [ -f $R/v52p_A_s${s}_test.json ] && continue
  for r in $REGS; do
    [ -f $R/v52p_A_s${s}_test_part$r.json ] && continue
    for k in 1 2; do
      echo "[$(date '+%F %T')] START fix evalAp_s$s part $r try$k" >> $LOG/queue.txt
      $PY research/v5_2/eval_v52p.py --seed $s --regimes $r --part $r --greedy 0 > $LOG/evalAp_s${s}_part${r}_try$k.log 2>&1
      rc=$?
      echo "[$(date '+%F %T')] END fix evalAp_s$s part $r try$k rc=$rc" >> $LOG/queue.txt
      [ $rc -eq 0 ] && break
    done
  done
  echo "[$(date '+%F %T')] START fix greedy s$s" >> $LOG/queue.txt
  $PY research/v5_2/eval_v52p.py --seed $s --regimes iid --n 1 --part greedy > $LOG/evalAp_s${s}_partgreedy.log 2>&1
  echo "[$(date '+%F %T')] END fix greedy s$s rc=$?" >> $LOG/queue.txt
  $PY research/v5_2/merge_v52p_parts.py $s >> $LOG/queue.txt 2>&1
done
rm -f results/v5_2/PAUSE_QUEUE_FIX
echo "[$(date '+%F %T')] PAUSE_QUEUE_FIX kaldirildi" >> $LOG/queue.txt
echo DONE > $LOG/queue_v52p_fix_done.txt
