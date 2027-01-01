#!/usr/bin/env bash
# V6-0 eğitim sonrası kuyruğu (ön kayıt: research/v6/DESIGN_V6_0.md). Eğitim bitene (v6_result.json) kadar bekler, sonra:
#   G3  regress_v52a --model base          (yeni gövde, köprü kapalı; 161M tabanı results/v5_2/v52a/regress_base.json)
#   D0  eski P8b köprüleri yeni gövdede, uyarlamasız (teşhis, kapı değil)
#   G5  sıcak başlangıçlı P8b uyarlaması (eski _st2 köprülerinden, 300 adım) + nl_vars testi, 3 tohum
#   G4  kesin akış motoru L=1.024..65.536 (köprü kapalı/açık; uyarlanmış köprü tohum 0)
#   özet  research/v6/summarize_v6_0.py -> results/v6/v6_0/V6_0_SUMMARY.{json,md}
# İdempotent: sonucu olan iş atlanır; hata veren iş bir kez yeniden denenir. Bellek bekçisi yok (kullanıcı isteği).
set -u
cd /c/Users/efe/cinar-lm
PY="E:/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
W=E:/cinar_cikti/v6/v6_0
CK=$W/cinar_v6_S161_final.pt
RR=results/v6/v6_0
LOG=$RR/logs
mkdir -p $LOG
echo "[$(date '+%F %T')] sonrası kuyruğu: eğitim bekleniyor" >> $LOG/queue.txt
while [ ! -f $W/v6_result.json ]; do
  if grep -q "baslatici bitti" $W/launcher.txt 2>/dev/null; then
    echo "[$(date '+%F %T')] eğitim sonuçsuz bitti; kuyruk çıkıyor" >> $LOG/queue.txt; exit 1
  fi
  sleep 120
done
export CINAR_LM_CKPT="$(cygpath -w "$CK")"
export CINAR_LM_SHA256="$(sha256sum "$CK" | cut -d' ' -f1)"
WB=$W/kopru
mkdir -p $WB $RR/v52a $RR/p8_integrated $RR/p9_stream
export CINAR_OUT_W="$(cygpath -w "$WB")"
export CINAR_RES_ROOT="$(cygpath -w "$(cd $RR && pwd)")"
export V52_PRIORITY=1
export PYTHONIOENCODING=utf-8
echo "[$(date '+%F %T')] gövde $CINAR_LM_CKPT sha $CINAR_LM_SHA256" >> $LOG/queue.txt
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?
      echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
run() { local done_file=$1 name=$2; shift 2; [ -f "$done_file" ] && return 0; q $name "$@" || q ${name}_retry "$@"; }

run $RR/v52a/regress_base.json regress_base $PY research/v5_2/regress_v52a.py --model base
for s in 0 1 2; do
  for k in bridge randproc noproc_e2e; do
    [ -f $WB/p8b_${k}_w0_s$s.pt ] || cp E:/cinar_cikti/v5_2/p8b_${k}_st2_s$s.pt $WB/p8b_${k}_w0_s$s.pt
  done
  [ -f $WB/v52p_A_bridge_s$s.pt ] || cp E:/cinar_cikti/v5_2/v52p_A_bridge_s$s.pt $WB/   # eval_p8b 'v52p_zeroshot' (13:03 onarımı)
  run $RR/p8_integrated/p8b_test_nlvars_w0_s$s.json D0_s$s $PY research/v5_2/p8_integrated/eval_p8b.py --seed $s \
      --part nlvars --n 512 --tag _w0
done
for s in 0 1 2; do
  run $RR/p8_integrated/p8b_train_w300_s$s.json W300_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s \
      --symtab 2 --tag _w300 --steps 300 --warm_dir 'E:\cinar_cikti\v5_2' --warm_tag _st2
  run $RR/p8_integrated/p8b_test_nlvars_w300_s$s.json W300_eval_s$s $PY research/v5_2/p8_integrated/eval_p8b.py --seed $s \
      --part nlvars --n 512 --tag _w300
done
run $RR/p9_stream/p9_xpu.json P9 $PY research/v5_2/p9_stream/p9_xpu.py --model PN:p8b_bridge_w300_s0
q summary $PY research/v6/summarize_v6_0.py
echo DONE > $LOG/queue_done.txt
