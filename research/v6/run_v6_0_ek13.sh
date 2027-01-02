#!/usr/bin/env bash
# V6-0 Ek 13: sözcük sonrası çapası (ön kayıt research/v6/DESIGN_V6_0.md Ek 13). Ek 12 reçetesi + --free_pool 6. GPU'da tek iş. İdempotent.
set -u
cd /c/Users/efe/cinar-lm
RR=results/v6/v6_0
LOG=$RR/logs
until [ -f $LOG/ek12_done.txt ]; do sleep 60; done
PY="E:/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
W=E:/cinar_cikti/v6/v6_0
CK=$W/cinar_v6_S161_final.pt
export CINAR_LM_CKPT="$(cygpath -w "$CK")"
export CINAR_LM_SHA256="$(sha256sum "$CK" | cut -d' ' -f1)"
WB=$W/kopru
export CINAR_OUT_W="$(cygpath -w "$WB")"
export CINAR_RES_ROOT="$(cygpath -w "$(cd $RR && pwd)")"
export V52_PRIORITY=1 PYTHONIOENCODING=utf-8
P8=$RR/p8_integrated
DG=$RR/diag_seen
mkdir -p $DG/p8_integrated
echo "[$(date '+%F %T')] Ek 13 başladı; gövde sha $CINAR_LM_SHA256" >> $LOG/queue.txt
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?
      echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
run() { local done_file=$1 name=$2; shift 2; [ -f "$done_file" ] && return 0; q $name "$@" || q ${name}_retry "$@"; }
for s in 6 7 8; do
  run $P8/p8b_train_ek13_s$s.json EK13_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s --symtab 2 --tag _ek13 \
      --steps 1000 --warm_dir 'E:\cinar_cikti\v6\v6_0\kopru' --warm_tag _ws0 --warm_seed 4 --free_frac 0.5 --name_rule 1 --free_pool 6
  run $P8/ek12_test_ek13_s$s.json EK13_eval_s$s $PY research/v6/eval_ek12.py --tag _ek13 --seed $s
done
run $P8/ek13_hand.json EK13_hand $PY research/v6/eval_hand12.py --out ek13_hand.json \
    --models p8b_bridge_ek13_s6,p8b_bridge_ek13_s7,p8b_bridge_ek13_s8
# mekanizma tahmini: görülen ailelerin DOĞRULAMA bölmesi (diag_seq; çıktı diag_seen/, işlemcide)
run $DG/p8_integrated/ek10_seqdiag_val_p8b_bridge_ek12_s8.json EK13_diag_ek12_s8 env CINAR_RES_ROOT="$(cygpath -w "$(cd $DG && pwd)")" \
    $PY research/v6/diag_seq.py --tag _ek12 --seed 8 --regimes free_seen_ood --n 256 --device cpu
for s in 6 7 8; do
  run $DG/p8_integrated/ek10_seqdiag_val_p8b_bridge_ek13_s$s.json EK13_diag_s$s env CINAR_RES_ROOT="$(cygpath -w "$(cd $DG && pwd)")" \
      $PY research/v6/diag_seq.py --tag _ek13 --seed $s --regimes free_seen_ood --n 256 --device cpu
done
# prototip seçimi için doğrulama bölmesi: Ek 12 ve Ek 13'ün üç köprüsü (yalnız lx_val_ood + free_seen_ood kullanılır)
for t in _ek12 _ek13; do for s in 6 7 8; do
  run $P8/ek12_val${t}_s$s.json EK13_val${t}_s$s $PY research/v6/eval_ek12.py --tag $t --seed $s --split val
done; done
$PY research/v6/summarize_ek13.py > $LOG/summary_ek13.log 2>&1
echo "[$(date '+%F %T')] Ek 13 bitti" >> $LOG/queue.txt
echo DONE > $LOG/ek13_done.txt
