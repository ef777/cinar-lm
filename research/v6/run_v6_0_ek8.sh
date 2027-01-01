#!/usr/bin/env bash
# V6-0 Ek 8: bileşimsel ifade havuzu (ön kayıt research/v6/DESIGN_V6_0.md Ek 8). Ek 7 reçetesi + --free_pool 1. GPU'da tek iş:
# Ek 7 kuyruğu (ana + _ek7r0 teşhisi) bitene kadar bekler. İdempotent.
set -u
cd /c/Users/efe/cinar-lm
RR=results/v6/v6_0
LOG=$RR/logs
until [ -f $LOG/ek7r0_done.txt ]; do sleep 60; done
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
echo "[$(date '+%F %T')] Ek 8 başladı; gövde sha $CINAR_LM_SHA256" >> $LOG/queue.txt
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?
      echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
run() { local done_file=$1 name=$2; shift 2; [ -f "$done_file" ] && return 0; q $name "$@" || q ${name}_retry "$@"; }
for s in 6 7 8; do
  run $P8/p8b_train_ek8_s$s.json EK8_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s --symtab 2 --tag _ek8 \
      --steps 1000 --warm_dir 'E:\cinar_cikti\v6\v6_0\kopru' --warm_tag _ws0 --warm_seed 4 --free_frac 0.5 --name_rule 1 --free_pool 1
  run $P8/ek7_test_ek8_s$s.json EK8_eval_s$s $PY research/v6/eval_ek7.py --tag _ek8 --seed $s
  $PY research/v6/diag_ek7.py --tag _ek8 --seed $s --device xpu --regimes free_seen_ood,free_val_ood --n 128 > $LOG/EK8_diag_s$s.log 2>&1
done
$PY research/v6/summarize_ek7.py --tag _ek8 > $LOG/summary_ek8.log 2>&1
echo "[$(date '+%F %T')] Ek 8 bitti" >> $LOG/queue.txt
echo DONE > $LOG/ek8_done.txt
