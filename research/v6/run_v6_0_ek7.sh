#!/usr/bin/env bash
# V6-0 Ek 7: serbest Türkçe biçimler (ön kayıt research/v6/DESIGN_V6_0.md Ek 7). Sıcak başlangıç _ws0 s4, veri tohumları 6-8,
# 1.000 adım, --free_frac 0.5 --name_rule 1. Önce taban (Ek 7 öncesi köprü) ölçümü. İdempotent (JSON'u olan iş atlanır).
set -u
cd /c/Users/efe/cinar-lm
PY="E:/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
W=E:/cinar_cikti/v6/v6_0
CK=$W/cinar_v6_S161_final.pt
RR=results/v6/v6_0
LOG=$RR/logs
export CINAR_LM_CKPT="$(cygpath -w "$CK")"
export CINAR_LM_SHA256="$(sha256sum "$CK" | cut -d' ' -f1)"
WB=$W/kopru
export CINAR_OUT_W="$(cygpath -w "$WB")"
export CINAR_RES_ROOT="$(cygpath -w "$(cd $RR && pwd)")"
export V52_PRIORITY=1 PYTHONIOENCODING=utf-8
P8=$RR/p8_integrated
echo "[$(date '+%F %T')] Ek 7 başladı; gövde sha $CINAR_LM_SHA256" >> $LOG/queue.txt
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?
      echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
run() { local done_file=$1 name=$2; shift 2; [ -f "$done_file" ] && return 0; q $name "$@" || q ${name}_retry "$@"; }
run $P8/ek7_test_base_ws0_s4.json EK7_base $PY research/v6/eval_ek7.py --base_only --base_tag _ws0 --base_seed 4
for s in 6 7 8; do
  run $P8/p8b_train_ek7_s$s.json EK7_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s --symtab 2 --tag _ek7 \
      --steps 1000 --warm_dir 'E:\cinar_cikti\v6\v6_0\kopru' --warm_tag _ws0 --warm_seed 4 --free_frac 0.5 --name_rule 1
  run $P8/ek7_test_ek7_s$s.json EK7_eval_s$s $PY research/v6/eval_ek7.py --tag _ek7 --seed $s
done
$PY research/v6/summarize_ek7.py > $LOG/summary_ek7.log 2>&1
echo "[$(date '+%F %T')] Ek 7 ana koşular bitti" >> $LOG/queue.txt
echo DONE > $LOG/ek7_done.txt
# teşhis (kapı değil): ad önseli rule 0 ile aynı reçete, tohum 6
run $P8/p8b_train_ek7r0_s6.json EK7r0_train_s6 $PY research/v5_2/p8_integrated/train_p8b.py --seed 6 --symtab 2 --tag _ek7r0 \
    --steps 1000 --warm_dir 'E:\cinar_cikti\v6\v6_0\kopru' --warm_tag _ws0 --warm_seed 4 --free_frac 0.5 --name_rule 0
run $P8/ek7_test_ek7r0_s6.json EK7r0_eval_s6 $PY research/v6/eval_ek7.py --tag _ek7r0 --seed 6
$PY research/v6/summarize_ek7.py > $LOG/summary_ek7.log 2>&1
echo "[$(date '+%F %T')] Ek 7 teşhis bitti" >> $LOG/queue.txt
echo DONE > $LOG/ek7r0_done.txt
