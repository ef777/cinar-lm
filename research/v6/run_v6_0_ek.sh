#!/usr/bin/env bash
# V6-0 ekleri (sıra, tek GPU işi): D0 yeniden (13:03 onarımı) + özet → D1 (Ek 3) → nitel örnekler → özet. İdempotent.
set -u
cd /c/Users/efe/cinar-lm
LOG=results/v6/v6_0/logs
echo "[$(date '+%F %T')] ek kuyruk başladı" >> $LOG/queue.txt
rm -f $LOG/queue_done.txt
bash research/v6/run_v6_0_after.sh
bash research/v6/run_v6_0_d1.sh
if [ ! -f results/v6/v6_0/samples.json ]; then
  echo "[$(date '+%F %T')] START samples" >> $LOG/queue.txt
  PYTHONIOENCODING=utf-8 E:/code/turkce_llm/.venv/Scripts/python.exe -X faulthandler research/v6/sample_v6_0.py > $LOG/samples.log 2>&1
  echo "[$(date '+%F %T')] END samples rc=$?" >> $LOG/queue.txt
fi
PYTHONIOENCODING=utf-8 E:/code/turkce_llm/.venv/Scripts/python.exe research/v6/summarize_v6_0.py > $LOG/summary_final.log 2>&1
echo "[$(date '+%F %T')] ek kuyruk bitti" >> $LOG/queue.txt
echo DONE > $LOG/ek_done.txt
