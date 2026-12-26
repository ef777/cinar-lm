#!/usr/bin/env bash
# Ön kayıtlı İKİNCİL betimsel teşhis (DESIGN_P8b_Ek2 §4): DOĞRULAMA kümesinde kaçan olay oranı + SWAP/COPY src1 doğruluğu
# (Ek 1 ile aynı döküm). CPU fp32, boşta öncelik; kanıt-kapısı tanısı (run_ek2_ev1_cpu.sh) bittikten SONRA, sırayla.
cd /c/Users/efe/cinar-lm
until [ -f results/v5_2/p8_integrated/logs/diag_st2_ev1_done.txt ]; do sleep 60; done
pin() { powershell -NoProfile -c "Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'diag_p8b_fields.py' -and \$_.Name -match 'python' } | % { try { \$p=Get-Process -Id \$_.ProcessId -ErrorAction Stop; \$p.PriorityClass='Idle'; \$p.ProcessorAffinity=0xFFC } catch {} }" > /dev/null; }
for s in 0 1; do
  OMP_NUM_THREADS=8 E:/code/turkce_llm/.venv/Scripts/python.exe research/v5_2/p8_integrated/diag_p8b_fields.py --ckpt p8b_bridge_st2_s$s > results/v5_2/p8_integrated/logs/diag_fields_st2_s$s.log 2>&1 &
  pid=$!; sleep 20; pin; wait $pid
done
echo DONE > results/v5_2/p8_integrated/logs/diag_fields_st2_done.txt
