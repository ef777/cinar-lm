#!/usr/bin/env bash
# V6-B (K5, research/v6/DESIGN.md §6): V5.2 köprü zinciri DONMUŞ V6 gövdesinde, 3 tohum, 161M ile aynı komutlar:
#   V5.2a Faz A (run_v52a.sh: --steps 2500 --n_a 2) -> V5.2a+ (run_v52p.sh: sertifikalı core_v2_sel_s{s}) ->
#   P8b Ek 2 (run_p8b_ek2.sh: --symtab 2 --tag _st2) -> nl_vars testi (--n 512) -> K5 = eval_v6.py --k5_dir.
# Kullanım (V6 ağırlığı yerelde, eval_v6.py K1–K4/K6 bittikten sonra; tek GPU işi kuralı):
#   bash research/v6/run_v6b.sh E:/cinar_cikti/v6/sonuc/cinar_v6_S161_final.pt E:/cinar_cikti/v6/sonuc/v6_result.json
# Kaldığı yerden devam eder (çıktısı olan iş atlanır); çöken iş bir kez yeniden denenir. 161M çıktılarına dokunmaz:
# ağırlıklar E:/cinar_cikti/v6/v6b, sonuçlar results/v6/v6b (v52_model.py ortam değişkenleri + koruma).
set -u
CK=${1:?V6 ağırlık yolu}
RESULT=${2:?v6_result.json yolu}
cd /c/Users/efe/cinar-lm
PY="E:/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
export CINAR_LM_CKPT="$(cygpath -w "$CK")"
export CINAR_LM_SHA256="$(sha256sum "$CK" | cut -d' ' -f1)"
# V6B_W / V6B_RR yalnız deneme (duman) koşusu içindir: gerçek koşu varsayılan klasörleri kullanır.
WW=${V6B_W:-E:/cinar_cikti/v6/v6b}
RR=${V6B_RR:-results/v6/v6b}
export CINAR_OUT_W="$(cygpath -w "$WW")"
mkdir -p "$RR"
export CINAR_RES_ROOT="$(cygpath -w "$(cd "$RR" && pwd)")"
LOG=$RR/logs
mkdir -p $LOG "$WW" $RR/v52a $RR/v52a_plus $RR/p8_integrated
# V6B_SMOKE=1: zincirin her aşaması birkaç adım (yalnız kod yolu sınaması; sonuçları anlamsız)
if [ "${V6B_SMOKE:-0}" = 1 ]; then
  SA="--steps 3 --batch_size 8 --n_val_log 8 --log_every 3"; SAP="$SA"; SP="--steps 3 --bv 8 --bp 4 --log_every 3 --n_val_log 16"
  NE=16
else
  SA="--steps 2500"; SAP=""; SP=""; NE=512
fi
source research/v5_2/mem_guard.sh
echo "[$(date '+%F %T')] V6-B başlıyor: gövde $CINAR_LM_CKPT sha $CINAR_LM_SHA256" >> $LOG/queue.txt
q() { local name=$1; shift; mem_wait; echo "[$(date '+%F %T')] START $name" >> $LOG/queue.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue.txt; return $rc; }
run() { local done_file=$1 name=$2; shift 2
  [ -f "$done_file" ] && return 0
  q $name "$@" || q ${name}_retry "$@"; }
for s in 0 1 2; do
  run $RR/v52a/v52a_A_train_s$s.json A_s$s $PY research/v5_2/train_v52a.py --phase A --seed $s --n_a 2 $SA
  run $RR/v52a_plus/v52p_A_train_s$s.json Ap_s$s $PY research/v5_2/train_v52p.py --seed $s \
      --core_v2 'E:\cinar_cikti\v5_2\core_v2_sel_s'$s'.pt' $SAP
  run $RR/p8_integrated/p8b_train_st2_s$s.json p8b_st2_train_s$s $PY research/v5_2/p8_integrated/train_p8b.py --seed $s --symtab 2 \
      --tag _st2 $SP
  run $RR/p8_integrated/p8b_test_nlvars_st2_s$s.json p8b_st2_eval_nlvars_s$s $PY research/v5_2/p8_integrated/eval_p8b.py \
      --seed $s --part nlvars --n $NE --tag _st2
done
run $RR/V6_EVAL_K5.json K5 $PY research/v6/eval_v6.py --result "$RESULT" --k5_dir $RR/p8_integrated --out $RR --tag _K5
echo DONE > $LOG/queue_v6b_done.txt
