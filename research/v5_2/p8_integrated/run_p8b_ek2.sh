#!/usr/bin/env bash
# P8b Ek 2 GPU kuyruğu: Ek 1 kuyruğu bitince (DONE p8b_ek1). PAUSE_QUEUE_FIX şimdi konur (Ek 1 PAUSE_QUEUE'yu kaldırınca da
# V5.2a Faz B ve sonrakiler beklemeye devam etsin); Ek 2 işleri V52_PRIORITY=1 ile koşar.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p8_integrated/logs
Q=$LOG/queue_p8b_ek2.txt
touch results/v5_2/PAUSE_QUEUE_FIX
# v2 (17:30): Ek 1 kuyruk dosyasında ilk denemeden kalan eski "DONE p8b_ek1" satırı var → başlangıçtaki sayıdan FAZLASI beklenir
N0=$(grep -c "DONE p8b_ek1" $LOG/queue_p8b_ek1.txt)
echo "[$(date '+%F %T')] (v2) PAUSE_FIX kondu; yeni DONE p8b_ek1 bekleniyor (mevcut sayı $N0)" >> $Q
while [ "$(grep -c "DONE p8b_ek1" $LOG/queue_p8b_ek1.txt)" -le "$N0" ]; do sleep 60; done
sleep 10
export V52_PRIORITY=1 PYTHONIOENCODING=utf-8
fail() { echo "[$(date '+%F %T')] HATA: $1 — kuyruk durdu" >> $Q; rm -f results/v5_2/PAUSE_QUEUE_FIX; echo "[$(date '+%F %T')] PAUSE_FIX kaldırıldı; DONE p8b_ek2 (HATA)" >> $Q; exit 1; }
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $Q; [ $rc -eq 0 ] || fail "$name rc=$rc"; }
q p8b_st2_xpusmoke $PY research/v5_2/p8_integrated/train_p8b.py --seed 0 --symtab 2 --steps 3 --bv 8 --bp 4 --log_every 3 --n_val_log 16 --tag _st2_xpusmoke
rm -f /e/cinar_cikti/v5_2/p8b_*_st2_xpusmoke_s0.pt results/v5_2/p8_integrated/p8b_train_st2_xpusmoke_s0.json
q p8b_st2_train_s0 $PY research/v5_2/p8_integrated/train_p8b.py --seed 0 --symtab 2 --tag _st2
q p8b_st2_eval_nlvars_s0 $PY research/v5_2/p8_integrated/eval_p8b.py --seed 0 --part nlvars --n 512 --tag _st2
F=results/v5_2/p8_integrated/p8b_test_nlvars_st2_s0.json
[ -f $F ] || fail "test dosyası yok"
OOD=$($PY -c "import json; print(json.load(open('$F',encoding='utf-8'))['results']['bridge']['ood'])")
echo "[$(date '+%F %T')] tohum 0 test bridge ood = $OOD" >> $Q
if $PY -c "import sys; sys.exit(0 if float('$OOD') >= 40 else 1)"; then
  for s in 1 2; do
    q p8b_st2_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s --symtab 2 --tag _st2
    q p8b_st2_eval_nlvars_s$s $PY research/v5_2/p8_integrated/eval_p8b.py --seed $s --part nlvars --n 512 --tag _st2
  done
  for s in 0 1 2; do
    for r in iid len32 num_arith num_held; do
      q p8b_st2_eval_prog_${r}_s$s $PY research/v5_2/p8_integrated/eval_p8b.py --seed $s --part prog --regime $r --n 256 --tag _st2
    done
    q p8b_st2_diag_s$s $PY research/v5_2/p8_integrated/diag_false_activation.py --model PN:p8b_bridge_st2_s$s --device xpu
  done
else
  echo "[$(date '+%F %T')] ERKEN DURDURMA (ön kayıtlı kural): tohum 0 ood $OOD < 40" >> $Q
fi
rm -f results/v5_2/PAUSE_QUEUE_FIX
echo "[$(date '+%F %T')] PAUSE_FIX kaldırıldı; DONE p8b_ek2" >> $Q
