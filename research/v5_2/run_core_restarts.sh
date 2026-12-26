#!/usr/bin/env bash
# DESIGN_v52a_plus Ek 1: tohum başına en çok 3 başlatma; ölçüt 0..15 kapsamlı 0 hata; sonra select_core.py
cd "$(dirname "$0")/../.."
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
R=results/v5_2/v52a_plus
ok() { $PY -c "import json,sys; j=json.load(open(sys.argv[1],encoding='utf-8')); h={x['step']:x for x in j['history']}; e=j.get('best_exh16', h[j['best_step']]['exh16']); sys.exit(0 if sum(e.values())==0 else 1)" $1; }
one() {
  local s=$1
  until [ -f $R/core_v2_cf_s$s.json ]; do sleep 20; done
  if ! ok $R/core_v2_cf_s$s.json; then
    for r in 1 2; do
      OMP_NUM_THREADS=3 $PY research/v5_2/train_core_v52.py --steps 3000 --seed $s --restart $r --tag _cf_r$r --reinit cf \
        --train_only W_cmp,cf_stack --inv_t_lo 1.5 --lr 5e-3 --log_every 500 > $R/logs/core_v2_cf_r${r}_s$s.log 2>&1
      ok $R/core_v2_cf_r${r}_s$s.json && break
    done
  fi
  $PY research/v5_2/select_core.py $s > $R/logs/select_core_s$s.log 2>&1
}
one 0 & one 1 & one 2 &
wait
echo DONE > $R/logs/core_restarts_done.txt
