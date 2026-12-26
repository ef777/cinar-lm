#!/usr/bin/env bash
# P5 CPU kuyruğu (boşta öncelik, 0xFFC): P6 bitince; boş commit >= 4 GB; aynı anda en çok 6 koşu (venv başlatıcısı koşu başına 2 süreç).
cd /c/Users/efe/cinar-lm
PY=E:/code/turkce_llm/.venv/Scripts/python.exe
L=results/v5_2/p5_compose/logs/queue.txt
free_gb() { powershell -NoProfile -c "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)" | tr -d '\r'; }
pin() { powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'train_p5.py' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null; }
until grep -q DONE results/v5_2/p6_adaptive/logs/queue.txt 2>/dev/null; do sleep 60; done
# CPU 5-saat kuralı: P1'in kalan uzun koşuları (counter2_ctx s1 yeniden koşusu, v1 tohum 2) çekişmeden yavaşlamasın
while [ "$(powershell -NoProfile -c "(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'train_p1.py' -and \$_.Name -match 'python' }).Count" | tr -d '\r')" -gt 0 ]; do sleep 60; done
while [ "$(free_gb)" -lt 4 ]; do sleep 60; done
echo "[$(date '+%F %T')] START (free=$(free_gb)GB)" >> $L
for s in 0 1 2; do
  for m in ctrl_dense ctrl_sparse transformer ffn_moe v5b_dense v5b_sparse ctrl_self_dense ctrl_none_dense; do
    while [ "$(powershell -NoProfile -c "(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'train_p5.py' -and \$_.Name -match 'python' }).Count" | tr -d '\r')" -ge 12 ]; do sleep 30; done
    [ -f results/v5_2/p5_compose/p5_${m}_s$s.json ] && continue
    OMP_NUM_THREADS=1 $PY research/v5_2/p5_compose/train_p5.py --model $m --seed $s > results/v5_2/p5_compose/logs/p5_${m}_s$s.log 2>&1 &
    sleep 5; pin
  done
done
wait
echo "[$(date '+%F %T')] DONE" >> $L
