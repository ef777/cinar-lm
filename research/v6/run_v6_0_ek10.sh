#!/usr/bin/env bash
# V6-0 Ek 10: argüman çerçevesi dilbilgisi + 2–6 değişken + yeni bağımsız aileler (ön kayıt research/v6/DESIGN_V6_0.md Ek 10).
# Ek 8/9 reçetesi + --free_pool 3. GPU'da tek iş. İdempotent.
set -u
cd /c/Users/efe/cinar-lm
RR=results/v6/v6_0
LOG=$RR/logs
until [ -f $LOG/ek9_done.txt ]; do sleep 60; done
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
echo "[$(date '+%F %T')] Ek 10 başladı; gövde sha $CINAR_LM_SHA256" >> $LOG/queue.txt
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?
      echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
run() { local done_file=$1 name=$2; shift 2; [ -f "$done_file" ] && return 0; q $name "$@" || q ${name}_retry "$@"; }
run $P8/ek10_test_base_ek8_s8.json EK10_base_ek8 $PY research/v6/eval_ek10.py --base_only --base_tag _ek8 --base_seed 8
for s in 6 7 8; do
  run $P8/p8b_train_ek10_s$s.json EK10_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s --symtab 2 --tag _ek10 \
      --steps 1000 --warm_dir 'E:\cinar_cikti\v6\v6_0\kopru' --warm_tag _ws0 --warm_seed 4 --free_frac 0.5 --name_rule 1 --free_pool 3
  run $P8/ek10_test_ek10_s$s.json EK10_eval_s$s $PY research/v6/eval_ek10.py --tag _ek10 --seed $s
  $PY research/v6/diag_roles.py --tag _ek10 --seed $s --wordend 1 --device xpu > $LOG/EK10_roles_s$s.log 2>&1
done
$PY research/v6/summarize_ek10.py > $LOG/summary_ek10.log 2>&1
echo "[$(date '+%F %T')] Ek 10 bitti" >> $LOG/queue.txt
echo DONE > $LOG/ek10_done.txt
