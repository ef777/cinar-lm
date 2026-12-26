#!/usr/bin/env bash
# P8b Ek 1 GPU kuyruğu: P9 bitince (DONE p9), V5.2a kuyruğu PAUSE_QUEUE ile beklerken koşar.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p8_integrated/logs
Q=$LOG/queue_p8b_ek1.txt
touch results/v5_2/PAUSE_QUEUE
echo "[$(date '+%F %T')] PAUSE kondu; DONE p9 bekleniyor" >> $Q
while ! grep -q "DONE p9" results/v5_2/p9_stream/logs/queue.txt 2>/dev/null; do sleep 60; done
sleep 10
export V52_PRIORITY=1 PYTHONIOENCODING=utf-8
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q; "$@" > $LOG/$name.log 2>&1; echo "[$(date '+%F %T')] END $name rc=$?" >> $Q; }
q p8b_st_train_s0 $PY research/v5_2/p8_integrated/train_p8b.py --seed 0 --symtab 1 --tag _st
q p8b_st_eval_nlvars_s0 $PY research/v5_2/p8_integrated/eval_p8b.py --seed 0 --part nlvars --n 512 --tag _st
OOD=$($PY -c "import json; print(json.load(open('results/v5_2/p8_integrated/p8b_test_nlvars_st_s0.json',encoding='utf-8'))['results']['bridge']['ood'])")
echo "[$(date '+%F %T')] tohum 0 test bridge ood = $OOD" >> $Q
if $PY -c "import sys; sys.exit(0 if float('$OOD') >= 40 else 1)"; then
  for s in 1 2; do
    q p8b_st_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s --symtab 1 --tag _st
    q p8b_st_eval_nlvars_s$s $PY research/v5_2/p8_integrated/eval_p8b.py --seed $s --part nlvars --n 512 --tag _st
  done
  for s in 0 1 2; do
    for r in iid len32 num_arith num_held; do
      q p8b_st_eval_prog_${r}_s$s $PY research/v5_2/p8_integrated/eval_p8b.py --seed $s --part prog --regime $r --n 256 --tag _st
    done
    q p8b_st_diag_s$s $PY research/v5_2/p8_integrated/diag_false_activation.py --model PN:p8b_bridge_st_s$s --device xpu
  done
else
  echo "[$(date '+%F %T')] ERKEN DURDURMA (ön kayıtlı kural): tohum 0 ood < 40" >> $Q
fi
rm -f results/v5_2/PAUSE_QUEUE
echo "[$(date '+%F %T')] PAUSE kaldırıldı; DONE p8b_ek1" >> $Q
