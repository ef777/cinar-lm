#!/usr/bin/env bash
# V6-0 Ek 12: geniş fiil sözlüğü (ön kayıt research/v6/DESIGN_V6_0.md Ek 12). Ek 10/11 reçetesi + --free_pool 5. GPU'da tek iş. İdempotent.
set -u
cd /c/Users/efe/cinar-lm
RR=results/v6/v6_0
LOG=$RR/logs
until [ -f $LOG/ek11_done.txt ]; do sleep 60; done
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
echo "[$(date '+%F %T')] Ek 12 başladı; gövde sha $CINAR_LM_SHA256" >> $LOG/queue.txt
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?
      echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
run() { local done_file=$1 name=$2; shift 2; [ -f "$done_file" ] && return 0; q $name "$@" || q ${name}_retry "$@"; }
run $P8/ek12_test_base_ek8_s8.json EK12_base_ek8_s8 $PY research/v6/eval_ek12.py --base_only --base_tag _ek8 --base_seed 8
for s in 6 7 8; do
  run $P8/p8b_train_ek12_s$s.json EK12_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s --symtab 2 --tag _ek12 \
      --steps 1000 --warm_dir 'E:\cinar_cikti\v6\v6_0\kopru' --warm_tag _ws0 --warm_seed 4 --free_frac 0.5 --name_rule 1 --free_pool 5
  run $P8/ek12_test_ek12_s$s.json EK12_eval_s$s $PY research/v6/eval_ek12.py --tag _ek12 --seed $s
done
run $P8/ek12_hand.json EK12_hand $PY research/v6/eval_hand12.py --out ek12_hand.json \
    --models p8b_bridge_ek12_s6,p8b_bridge_ek12_s7,p8b_bridge_ek12_s8,p8b_bridge_ek8_s8,p8b_bridge_ek10_s6,p8b_bridge_ws0_s4
$PY research/v6/summarize_ek12.py > $LOG/summary_ek12.log 2>&1
echo "[$(date '+%F %T')] Ek 12 bitti" >> $LOG/queue.txt
echo DONE > $LOG/ek12_done.txt
