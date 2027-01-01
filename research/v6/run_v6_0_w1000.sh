#!/usr/bin/env bash
# V6-0 Ek 4: yeni gövdede 1.000 adımlık sıcak P8b uyarlaması (3 tohum). Ek kuyruğun (örnekler) bitmesini bekler. İdempotent.
set -u
cd /c/Users/efe/cinar-lm
PY="E:/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
W=E:/cinar_cikti/v6/v6_0
CK=$W/cinar_v6_S161_final.pt
RR=results/v6/v6_0
LOG=$RR/logs
until [ -f $LOG/ek_done.txt ]; do sleep 60; done
export CINAR_LM_CKPT="$(cygpath -w "$CK")"
export CINAR_LM_SHA256="$(sha256sum "$CK" | cut -d' ' -f1)"
WB=$W/kopru
export CINAR_OUT_W="$(cygpath -w "$WB")"
export CINAR_RES_ROOT="$(cygpath -w "$(cd $RR && pwd)")"
export V52_PRIORITY=1 PYTHONIOENCODING=utf-8
echo "[$(date '+%F %T')] Ek 4 (w1000) başladı; gövde sha $CINAR_LM_SHA256" >> $LOG/queue.txt
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?
      echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
run() { local done_file=$1 name=$2; shift 2; [ -f "$done_file" ] && return 0; q $name "$@" || q ${name}_retry "$@"; }
for s in 0 1 2; do
  run $RR/p8_integrated/p8b_train_w1000_s$s.json W1000_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s \
      --symtab 2 --tag _w1000 --steps 1000 --warm_dir 'E:\cinar_cikti\v5_2' --warm_tag _st2
  run $RR/p8_integrated/p8b_test_nlvars_w1000_s$s.json W1000_eval_s$s $PY research/v5_2/p8_integrated/eval_p8b.py --seed $s \
      --part nlvars --n 512 --tag _w1000
done
$PY research/v6/summarize_v6_0.py > $LOG/summary_w1000.log 2>&1
echo "[$(date '+%F %T')] Ek 4 (w1000) bitti" >> $LOG/queue.txt
echo DONE > $LOG/w1000_done.txt
