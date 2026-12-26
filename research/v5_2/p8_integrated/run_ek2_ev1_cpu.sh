#!/usr/bin/env bash
# İkincil (kapı dışı, sonradan): Ek 2 modelleri, P8a kanıt kapısı k=1 ile yanlış etkinlik (CPU fp32, boşta öncelik).
# Ek 1 için yapılan ölçümün (run_ek1_ev1_cpu.sh) birebir aynısı; ön kayıtlı G8b-5 (k=0) kararını DEĞİŞTİRMEZ.
cd /c/Users/efe/cinar-lm
pin() { powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'diag_false_activation.py' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null; }
for s in 0 1 2; do
  OMP_NUM_THREADS=8 E:/code/turkce_llm/.venv/Scripts/python.exe research/v5_2/p8_integrated/diag_false_activation.py --model PN:p8b_bridge_st2_s$s --device cpu --min_events 1 > results/v5_2/p8_integrated/logs/diag_st2_ev1_s$s.log 2>&1 &
  pid=$!; sleep 20; pin; wait $pid
done
echo DONE > results/v5_2/p8_integrated/logs/diag_st2_ev1_done.txt
