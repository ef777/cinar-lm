#!/usr/bin/env bash
# V5.2a ana kuyruk (A770, tek iş). Pilot kararından sonra başlatılır. NA: adaptör blok sayısı (DESIGN §6), STEPS: Faz A adımı.
cd "$(dirname "$0")/../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/v52a/logs
W=E:/cinar_cikti/v5_2
NA=${NA:-2}
STEPS=${STEPS:-2500}
mkdir -p $LOG
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }

q regress_base $PY research/v5_2/regress_v52a.py --model base
for s in 0 1 2; do
  q A_s$s $PY research/v5_2/train_v52a.py --phase A --seed $s --steps $STEPS --n_a $NA
  q evalA_s$s $PY research/v5_2/eval_v52a.py --phaseA_seed $s
done
for s in 0 1 2; do q regress_A_s$s $PY research/v5_2/regress_v52a.py --model A:$s; done
q stream_s0 $PY research/v5_2/stream_v52a.py --seed 0

# Faz B (DESIGN §3, §6): tohum 0'da 200. adım izleme kuralı; tetiklenirse lr_lm=3e-6 ile hepsi
B="--phase B --replay 1 --steps 800 --batch_size 16 --n_tr_neg 8 --n_nl_neg 4 --log_every 200 --n_a $NA"
LR=1e-5
q B_replay_s0 $PY research/v5_2/train_v52a.py $B --seed 0 --init_from $W/v52a_A_bridge_s0.pt --lr_lm $LR --abort_delta 0.03
if [ $? -eq 3 ]; then
  LR=3e-6
  echo "[$(date '+%F %T')] FAZ B GERI DONUS: lr_lm=$LR" >> $LOG/queue.txt
  q B_replay_lr3e-6_s0 $PY research/v5_2/train_v52a.py $B --seed 0 --init_from $W/v52a_A_bridge_s0.pt --lr_lm $LR
fi
for s in 1 2; do q B_replay_s$s $PY research/v5_2/train_v52a.py $B --seed $s --init_from $W/v52a_A_bridge_s$s.pt --lr_lm $LR; done
q B_noreplay_s0 $PY research/v5_2/train_v52a.py --phase B --replay 0 --steps 800 --batch_size 16 --n_tr_neg 8 --n_nl_neg 4 \
  --log_every 200 --n_a $NA --seed 0 --init_from $W/v52a_A_bridge_s0.pt --lr_lm $LR
for s in 0 1 2; do
  q evalB_replay_s$s $PY research/v5_2/eval_v52a.py --phaseB v52a_B_replay_s$s
  q regress_B_replay_s$s $PY research/v5_2/regress_v52a.py --model B:v52a_B_replay_s$s
done
q evalB_noreplay_s0 $PY research/v5_2/eval_v52a.py --phaseB v52a_B_noreplay_s0
q regress_B_noreplay_s0 $PY research/v5_2/regress_v52a.py --model B:v52a_B_noreplay_s0
for s in 0 1 2; do q regress_B_replay_s${s}_off $PY research/v5_2/regress_v52a.py --model B:v52a_B_replay_s$s --bridge_off 1; done
q summarize $PY research/v5_2/summarize_v52a.py
echo DONE > $LOG/queue_v52a_done.txt
