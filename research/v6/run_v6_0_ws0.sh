#!/usr/bin/env bash
# V6-0 Ek 5: yeni gövde, sıcak başlangıç hep _st2 s0 (--warm_seed 0), veri tohumları 3-5, 1.000 adım. İdempotent.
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
echo "[$(date '+%F %T')] Ek 5 (ws0) başladı; gövde sha $CINAR_LM_SHA256" >> $LOG/queue.txt
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?
      echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
run() { local done_file=$1 name=$2; shift 2; [ -f "$done_file" ] && return 0; q $name "$@" || q ${name}_retry "$@"; }
for s in 3 4 5; do
  run $RR/p8_integrated/p8b_train_ws0_s$s.json WS0_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s \
      --symtab 2 --tag _ws0 --steps 1000 --warm_dir 'E:\cinar_cikti\v5_2' --warm_tag _st2 --warm_seed 0
  run $RR/p8_integrated/p8b_test_nlvars_ws0_s$s.json WS0_eval_s$s $PY research/v5_2/p8_integrated/eval_p8b.py --seed $s \
      --part nlvars --n 512 --tag _ws0 --zeroshot 0
done
$PY research/v6/summarize_v6_0.py > $LOG/summary_ws0.log 2>&1
echo "[$(date '+%F %T')] Ek 5 (ws0) bitti" >> $LOG/queue.txt
echo DONE > $LOG/ws0_done.txt
