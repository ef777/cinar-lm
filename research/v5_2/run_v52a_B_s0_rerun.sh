#!/usr/bin/env bash
# Faz B tohum 0 yeniden koşusu. İlk deneme B_replay_s0 23:02'de rc=139 (segfault) ile düştü; 200. adım izleme kuralı tetiklenmemişti
# (BPB 1,6087 → 1,6065 < +0,03) → lr_lm=1e-5 aynen. Muhtemel neden: aynı anda CPU'da koşan P8b Ek 2 teşhisleri (Faz B süreci ~19 GB
# commit) commit belleğini tüketti — kanıtlanmadı. Ön kayıtlı komutun AYNISI; log B_replay_s0_rerun.log; ilk log silinmedi.
# PAUSE_QUEUE_FIX bu betik tarafından konur; ana kuyruk B_replay_s1 bittikten sonra bekler, bu koşu araya girer, sonra PAUSE kaldırılır.
cd /c/Users/efe/cinar-lm
PY=/e/code/turkce_llm/.venv/Scripts/python.exe
LOG=results/v5_2/v52a/logs; W=E:/cinar_cikti/v5_2
echo "[$(date '+%F %T')] DÜZELTME: B_replay_s0 rc=139 (segfault, 23:02; muhtemelen eşzamanlı CPU teşhislerinin commit bellek baskısı). PAUSE_QUEUE_FIX ile B_replay_s1 sonrası araya yeniden koşu alınıyor (aynı komut)." >> $LOG/queue.txt
until grep -q "END B_replay_s1" $LOG/queue.txt; do sleep 60; done
sleep 30
echo "[$(date '+%F %T')] START B_replay_s0_rerun" >> $LOG/queue.txt
V52_PRIORITY=1 $PY research/v5_2/train_v52a.py --phase B --replay 1 --steps 800 --batch_size 16 --n_tr_neg 8 --n_nl_neg 4 --log_every 200 --n_a 2 \
  --seed 0 --init_from $W/v52a_A_bridge_s0.pt --lr_lm 1e-5 --abort_delta 0.03 > $LOG/B_replay_s0_rerun.log 2>&1
rc=$?
echo "[$(date '+%F %T')] END B_replay_s0_rerun rc=$rc" >> $LOG/queue.txt
if [ $rc -ne 0 ]; then
  echo "[$(date '+%F %T')] B_replay_s0_rerun başarısız (rc=$rc) — PAUSE_QUEUE_FIX KALDIRILMADI, elle bakılacak" >> $LOG/queue.txt
  exit $rc
fi
rm -f results/v5_2/PAUSE_QUEUE_FIX
echo "[$(date '+%F %T')] PAUSE_QUEUE_FIX kaldırıldı (B_replay_s0_rerun bitti)" >> $LOG/queue.txt
