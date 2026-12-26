#!/usr/bin/env bash
# İkincil (kapı dışı): Ek 1 modelleri, P8a kanıt kapısı k=1 ile yanlış etkinlik (CPU fp32, boşta öncelik).
cd /c/Users/efe/cinar-lm
for s in 0 1 2; do
  OMP_NUM_THREADS=8 E:/code/turkce_llm/.venv/Scripts/python.exe research/v5_2/p8_integrated/diag_false_activation.py --model PN:p8b_bridge_st_s$s --device cpu --min_events 1 > results/v5_2/p8_integrated/logs/diag_st_ev1_s$s.log 2>&1
done
echo DONE > results/v5_2/p8_integrated/logs/diag_st_ev1_done.txt
