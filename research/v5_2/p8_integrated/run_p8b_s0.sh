#!/usr/bin/env bash
# P8b erken durdurma sonrası: yalnız tohum 0 TEST (nl_vars, n=512) + yanlış etkinlik; sonra kuyruğu P9'a bırakır.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/p8_integrated/logs
Q=$LOG/queue_p8b.txt
export V52_PRIORITY=1 PYTHONIOENCODING=utf-8
q() { local name=$1; shift; echo "[$(date '+%F %T')] START $name" >> $Q; "$@" > $LOG/$name.log 2>&1; echo "[$(date '+%F %T')] END $name rc=$?" >> $Q; }
q p8b_eval_nlvars_s0 $PY research/v5_2/p8_integrated/eval_p8b.py --seed 0 --part nlvars --n 512
rm -f results/v5_2/PAUSE_QUEUE
echo "[$(date '+%F %T')] PAUSE kaldırıldı; DONE p8b (tohum 1-2 koşulmadı: erken durdurma)" >> $Q
