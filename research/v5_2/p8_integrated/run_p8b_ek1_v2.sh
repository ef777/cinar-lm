#!/usr/bin/env bash
# P8b Ek 1 GPU kuyruğu (v2: rc kontrollü; ilk deneme XPU fancy-indexing hatasıyla başlangıçta çöktü). V5.2a stream_s0 bitince,
# V5.2a Faz B PAUSE_QUEUE ile beklerken koşar.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p8_integrated/logs
Q=$LOG/queue_p8b_ek1.txt
touch results/v5_2/PAUSE_QUEUE
echo "[$(date '+%F %T')] (v2) PAUSE kondu; V5.2a stream_s0 bitişi bekleniyor" >> $Q
while ! grep -q "END stream_s0" results/v5_2/v52a/logs/queue.txt; do sleep 60; done
sleep 15
export V52_PRIORITY=1 PYTHONIOENCODING=utf-8
fail() { echo "[$(date '+%F %T')] HATA: $1 — kuyruk durdu" >> $Q; rm -f results/v5_2/PAUSE_QUEUE; echo "[$(date '+%F %T')] PAUSE kaldırıldı; DONE p8b_ek1 (HATA)" >> $Q; exit 1; }
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $Q; [ $rc -eq 0 ] || fail "$name rc=$rc"; }
q p8b_st_xpusmoke $PY research/v5_2/p8_integrated/train_p8b.py --seed 0 --symtab 1 --steps 3 --bv 8 --bp 4 --log_every 3 --n_val_log 16 --tag _st_xpusmoke
rm -f /e/cinar_cikti/v5_2/p8b_*_st_xpusmoke_s0.pt results/v5_2/p8_integrated/p8b_train_st_xpusmoke_s0.json
q p8b_st_train_s0 $PY research/v5_2/p8_integrated/train_p8b.py --seed 0 --symtab 1 --tag _st
q p8b_st_eval_nlvars_s0 $PY research/v5_2/p8_integrated/eval_p8b.py --seed 0 --part nlvars --n 512 --tag _st
F=results/v5_2/p8_integrated/p8b_test_nlvars_st_s0.json
[ -f $F ] || fail "test dosyası yok"
OOD=$($PY -c "import json; print(json.load(open('$F',encoding='utf-8'))['results']['bridge']['ood'])")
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
  echo "[$(date '+%F %T')] ERKEN DURDURMA (ön kayıtlı kural): tohum 0 ood $OOD < 40" >> $Q
fi
rm -f results/v5_2/PAUSE_QUEUE
echo "[$(date '+%F %T')] PAUSE kaldırıldı; DONE p8b_ek1" >> $Q
