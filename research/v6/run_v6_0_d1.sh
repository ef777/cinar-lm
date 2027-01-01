#!/usr/bin/env bash
# V6-0 Ek 3 / D1: eski 161M gövdede aynı sıcak başlangıçlı P8b (300 adım, 3 tohum) — G5 ile eşit ek eğitimli kontrol.
# Eski gövde salt okunur; çıktılar ayrı klasörde (E:\cinar_cikti\v5_2 ve results/v5_2 değişmez). İdempotent.
set -u
cd /c/Users/efe/cinar-lm
PY="E:/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
RR=results/v6/v6_0/d1_eski_govde
LOG=$RR/logs
WB=E:/cinar_cikti/v6/v6_0/kopru_eski
mkdir -p $LOG $WB $RR/p8_integrated
export CINAR_LM_CKPT='E:\cinar_cikti\v5\cinar_160m_v5.pt'
export CINAR_LM_SHA256=006c9d0384b45fcb4e1a44bf00ff61359883496f6499f22983348df55e690938
export CINAR_OUT_W="$(cygpath -w "$WB")"
export CINAR_RES_ROOT="$(cygpath -w "$(cd $RR && pwd)")"
export V52_PRIORITY=1 PYTHONIOENCODING=utf-8
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?
      echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
run() { local done_file=$1 name=$2; shift 2; [ -f "$done_file" ] && return 0; q $name "$@" || q ${name}_retry "$@"; }
for s in 0 1 2; do
  [ -f $WB/v52p_A_bridge_s$s.pt ] || cp E:/cinar_cikti/v5_2/v52p_A_bridge_s$s.pt $WB/
  run $RR/p8_integrated/p8b_train_w300_s$s.json D1_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s \
      --symtab 2 --tag _w300 --steps 300 --warm_dir 'E:\cinar_cikti\v5_2' --warm_tag _st2
  run $RR/p8_integrated/p8b_test_nlvars_w300_s$s.json D1_eval_s$s $PY research/v5_2/p8_integrated/eval_p8b.py --seed $s \
      --part nlvars --n 512 --tag _w300
done
echo DONE > $LOG/queue_done.txt
