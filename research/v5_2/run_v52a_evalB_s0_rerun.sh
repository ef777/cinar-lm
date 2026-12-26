#!/usr/bin/env bash
# evalB_replay_s0 01:29'da rc=139 (XPU segfault, tek süreç, çıktı yok). eval_v52a.py artık Faz B'yi rejim başına ayrı süreçte
# değerlendiriyor (ölçüm/n/tohum aynı; --split_procs 1 varsayılan). Kuyruk regress_B_replay_s0 bittikten sonra PAUSE_QUEUE_FIX ile
# bekletilir, bu değerlendirme araya alınır, sonra PAUSE kaldırılır. Kuyruğun sonraki evalB çağrıları da otomatik parçalı koşar.
cd /c/Users/efe/cinar-lm
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/v52a/logs
echo "[$(date '+%F %T')] DÜZELTME: evalB_replay_s0 rc=139 (XPU segfault). eval_v52a.py Faz B rejim başına süreç; regress_B_replay_s0 sonrası araya yeniden değerlendirme (PAUSE_QUEUE_FIX)." >> $LOG/queue.txt
until grep -q "END regress_B_replay_s0 " $LOG/queue.txt; do sleep 60; done
sleep 20
echo "[$(date '+%F %T')] START evalB_replay_s0_rerun" >> $LOG/queue.txt
V52_PRIORITY=1 $PY -X faulthandler research/v5_2/eval_v52a.py --phaseB v52a_B_replay_s0 > $LOG/evalB_replay_s0_rerun.log 2>&1
rc=$?
echo "[$(date '+%F %T')] END evalB_replay_s0_rerun rc=$rc" >> $LOG/queue.txt
rm -f results/v5_2/PAUSE_QUEUE_FIX
echo "[$(date '+%F %T')] PAUSE_QUEUE_FIX kaldırıldı (evalB_replay_s0_rerun bitti, rc=$rc)" >> $LOG/queue.txt
