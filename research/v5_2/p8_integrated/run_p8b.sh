#!/usr/bin/env bash
# P8b GPU kuyruğu: V5.2a kuyruğunu PAUSE ile bekletir (regress_A_s2 bittikten sonra), P8b'yi koşar, PAUSE'u kaldırır.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p8_integrated/logs
mkdir -p $LOG
Q=$LOG/queue_p8b.txt
export V52_PRIORITY=1 PYTHONIOENCODING=utf-8
touch results/v5_2/PAUSE_QUEUE
echo "[$(date '+%F %T')] PAUSE kondu; regress_A_s2 bekleniyor" >> $Q
while ! grep -q "END regress_A_s2" results/v5_2/v52a/logs/queue.txt; do sleep 60; done
sleep 20
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q; "$@" > $LOG/$name.log 2>&1; echo "[$(date '+%F %T')] END $name rc=$?" >> $Q; }
for s in 0 1 2; do
  q p8b_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s
done
for s in 0 1 2; do
  q p8b_eval_nlvars_s$s $PY research/v5_2/p8_integrated/eval_p8b.py --seed $s --part nlvars --n 512
  for r in iid len32 num_arith num_held; do
    q p8b_eval_prog_${r}_s$s $PY research/v5_2/p8_integrated/eval_p8b.py --seed $s --part prog --regime $r --n 256
  done
  q p8b_diag_s$s $PY research/v5_2/p8_integrated/diag_false_activation.py --model PN:p8b_bridge_s$s --device xpu
done
rm -f results/v5_2/PAUSE_QUEUE
echo "[$(date '+%F %T')] PAUSE kaldırıldı; DONE p8b" >> $Q
