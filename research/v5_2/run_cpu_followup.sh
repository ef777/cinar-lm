#!/usr/bin/env bash
# CPU takip kuyruğu (boşta öncelik, 0xFFC): P3c-a bitince ve commit belleği yeterliyken.
# 1) P1 counter2_ctx tohum 1 YENİDEN KOŞU (ilk koşu 08:xx'te sistem commit belleği tükenince OOM ile çöktü; log korunur).
# 2) P3c-b CPU pilotu (yalnız doğrulama; test YOK; el yapımı W_pc) — GPU koşusundan önce öğrenme/hata denetimi.
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
L=results/v5_2/cpu_followup.txt
free_gb() { powershell -NoProfile -c "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)"; }
wait_mem() { while [ "$(free_gb | tr -d '\r')" -lt "$1" ]; do sleep 60; done; }
pin() { sleep 5; powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match '$1' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null; }
until grep -q DONE results/v5_2/p3c/logs/queue.txt 2>/dev/null; do sleep 60; done
mv results/v5_2/p1_syntax/logs/counter2_ctx_s1.log results/v5_2/p1_syntax/logs/counter2_ctx_s1_OOM_crash.log 2>/dev/null
wait_mem 5
echo "[$(date '+%F %T')] START p1 counter2_ctx s1 rerun (free=$(free_gb | tr -d '\r')GB)" >> $L
OMP_NUM_THREADS=2 $PY research/v5_2/p1_syntax/train_p1.py --variant counter2_ctx --seed 1 --steps 1500 --B 24 --aux_w 1.0 > results/v5_2/p1_syntax/logs/counter2_ctx_s1.log 2>&1 &
P1=$!
pin "counter2_ctx --seed 1"
wait_mem 5
echo "[$(date '+%F %T')] START p3c_b cpupilot (free=$(free_gb | tr -d '\r')GB)" >> $L
OMP_NUM_THREADS=3 $PY -X faulthandler research/v5_2/p3c/train_p3c.py --device cpu --steps 200 --batch_size 6 --n_tr_neg 1 --n_nl_neg 1 \
  --log_every 100 --n_val 16 --n_val_full 32 --eval_test 0 --lm_pres_batches 0 --w_pc E:/cinar_cikti/v5_2/p3c/hand_wpc8_pilot.pt \
  --rem E:/cinar_cikti/v5_2/p3c/rem_v3_s0.pt --tag _cpupilot > results/v5_2/p3c/p3c_b/logs/cpupilot_s0.log 2>&1 &
P2=$!
pin "cpupilot"
wait $P1; echo "[$(date '+%F %T')] END p1 counter2_ctx s1 rc=$?" >> $L
wait $P2; echo "[$(date '+%F %T')] END p3c_b cpupilot rc=$?" >> $L
echo DONE >> $L
