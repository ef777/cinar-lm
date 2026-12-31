@echo off
rem V6-0: 161M'den yerel devam egitimi (A770 XPU, toplam 10 sa butce). Kopmada kaldigi yerden devam eder.
rem Durdurmak icin: E:\cinar_cikti\v6\v6_0\DURDUR dosyasi olustur (bir sonraki yeniden denemede durur) veya pencereyi kapat.
title CINAR V6-0 egitimi - KAPATMAYIN
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set RAYON_NUM_THREADS=2
set OMP_NUM_THREADS=4
set OUT=E:\cinar_cikti\v6\v6_0
cd /d C:\Users\efe\cinar-lm
set /a N=0
:dongu
if exist %OUT%\v6_result.json goto bitti
if exist %OUT%\DURDUR goto bitti
echo [%date% %time%] baslat deneme %N% >> %OUT%\launcher.txt
E:\code\turkce_llm\.venv\Scripts\python.exe research\v6\train_v6.py --data E:\cinar_veri\v6_0 --out %OUT% --local_ckpt %OUT%\yerel --val_ref E:\cinar_veri\temiz_tr_val.u16 --bayt E:\cinar_veri\v6_0\bayt.npy --tok E:\code\turkce_llm\tok\t4\a8b.ekt --ekintok_dir E:\code\turkce_llm\tok --cfg S161 --T 1024 --batch_tokens 65536 --micro_bs 4 --device xpu --init E:\cinar_cikti\v5\cinar_160m_v5.pt --init_sha 006c9d0384b45fcb4e1a44bf00ff61359883496f6499f22983348df55e690938 --fast_swa 1 --aux_v5 1 --replay_w 0.3 --replay_lm E:\cinar_veri\temiz_tr_egitim.u16 --lr_muon 0.006 --lr_adam 3.6e-4 --lr_lie 6e-4 --warmup 150 --decay_frac 0.2 --hours 10 --budget_total_h 10 --reserve_min 35 --ckpt_min 15 --eval_min 120 --eval_sub 300000 --final_fp32 1 --log_every 20 >> %OUT%\stdout.txt 2>&1
echo [%date% %time%] cikis kodu %errorlevel% (deneme %N%) >> %OUT%\launcher.txt
if exist %OUT%\v6_result.json goto bitti
set /a N+=1
if %N% GEQ 6 goto bitti
timeout /t 120 /nobreak >nul
goto dongu
:bitti
echo [%date% %time%] baslatici bitti >> %OUT%\launcher.txt
