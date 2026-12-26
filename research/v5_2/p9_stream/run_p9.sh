#!/usr/bin/env bash
# P9 XPU: P8b kuyruğu bitince (DONE p8b), V5.2a kuyruğu PAUSE_QUEUE_FIX ile bekletilerek koşar; sonra kaldırır.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p9_stream/logs
mkdir -p $LOG
Q=$LOG/queue.txt
touch results/v5_2/PAUSE_QUEUE_FIX
echo "[$(date '+%F %T')] PAUSE_FIX kondu; DONE p8b bekleniyor" >> $Q
while ! grep -q "DONE p8b" results/v5_2/p8_integrated/logs/queue_p8b.txt 2>/dev/null; do sleep 60; done
sleep 10
export V52_PRIORITY=1 PYTHONIOENCODING=utf-8
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q; "$@" > $LOG/$name.log 2>&1; echo "[$(date '+%F %T')] END $name rc=$?" >> $Q; }
q p9_xpu $PY research/v5_2/p9_stream/p9_xpu.py --model P:0
q p9_long_xpu $PY research/v5_2/p9_stream/p9_long.py --lengths 65536 --n_seq 1 --device xpu --tag xpu65k
rm -f results/v5_2/PAUSE_QUEUE_FIX
echo "[$(date '+%F %T')] PAUSE_FIX kaldırıldı; DONE p9" >> $Q
