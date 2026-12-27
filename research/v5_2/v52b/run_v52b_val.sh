#!/usr/bin/env bash
# V5.2b doğrulama eğrisi (yalnız izleme; mimari/ağırlık seçimi YOK). Eskiden eğitim içinde st=300/600/900/1200'de
# koşuyordu (n=48; iid, num_held, deep, cascade); XPU segfault yüzünden ayrı süreçte, ara checkpointlerden.
# Ana kuyruk (V5.2b → P3b → P4) bittikten sonra çalışır, GPU'yu ana işlerden almasın diye.
cd "$(dirname "$0")/../../.."
PY="/e/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler"
LOG=results/v5_2/v52b/logs
R=results/v5_2/v52b
source research/v5_2/mem_guard.sh
until [ -f results/v5_2/p4_supervision/logs/queue_p4_done.txt ]; do sleep 120; done
q() { local name=$1; shift; mem_wait; echo "[$(date '+%F %T')] START $name" >> $LOG/queue_val.txt; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "[$(date '+%F %T')] END $name rc=$rc" >> $LOG/queue_val.txt; return $rc; }
for s in 0 1 2; do
  for t in _st300 _st600 _st900 ""; do
    [ -f /e/cinar_cikti/v5_2/v52b_bridge${t}_s$s.pt ] || continue
    for k in 0 1 2; do
      [ -f $R/v52b${t}_s${s}_val.json ] && break
      q valB${t}_s${s}_try$k $PY research/v5_2/v52b/eval_v52b.py --seed $s --tag "$t" --split val --n 48 --regimes iid,num_held,deep,cascade
    done
  done
done
echo DONE > $LOG/queue_v52b_val_done.txt
