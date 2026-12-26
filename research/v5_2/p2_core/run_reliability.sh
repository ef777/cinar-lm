#!/usr/bin/env bash
# P2-R (DESIGN_reliability.md): meta-tohum başına en çok 6 başlatma; ölçüt 0..15 kapsamlı 0 hata; sonra test.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
R=results/v5_2/v52a_plus
L=results/v5_2/p2_core/logs
mkdir -p $L
ok() { $PY -c "import json,sys; j=json.load(open(sys.argv[1],encoding='utf-8')); sys.exit(0 if j.get('criterion_met') else 1)" $1; }
one() {
  local s=$1
  for r in 0 1 2 3 4 5; do
    echo "[$(date '+%F %T')] START pr_r${r}_s$s" >> $L/reliability_queue.txt
    OMP_NUM_THREADS=2 $PY research/v5_2/train_core_v52.py --steps 3000 --seed $s --restart $r --tag _pr_r$r --reinit cf \
      --train_only W_cmp,cf_stack --inv_t_lo 1.5 --lr 5e-3 --log_every 500 > $L/core_v2_pr_r${r}_s$s.log 2>&1
    echo "[$(date '+%F %T')] END pr_r${r}_s$s rc=$?" >> $L/reliability_queue.txt
    ok $R/core_v2_pr_r${r}_s$s.json && break
  done
}
one 10 & sleep 5; one 11 & sleep 5; one 12 &
wait
$PY research/v5_2/p2_core/summarize_reliability.py --select_only > $L/select_reliability.log 2>&1
C=$(cat results/v5_2/p2_core/reliability_selected.txt)
OMP_NUM_THREADS=2 $PY research/v5_2/p2_core/eval_p2.py --cores $C --tag reliability > $L/eval_reliability.log 2>&1
$PY research/v5_2/p2_core/summarize_reliability.py > $L/summary_reliability.log 2>&1
echo "[$(date '+%F %T')] DONE" >> $L/reliability_queue.txt
