r"""Kuyruk sıra kapısı: PAUSE dosyası varken ön kayıtlı kuyruğun sonraki adımları (gerileme/akış/Faz B) GPU'yu beklemeye alır.
V52_PRIORITY=1 olan süreçler (iyileştirme deneyleri) beklemez. Böylece çalışan kuyruk öldürülmeden yeniden sıralanır."""
import os
import time

# PAUSE_QUEUE_FIX: V5.2a+ değerlendirme onarımı (XPU segfault → rejim başına süreç) sürerken de beklenir.

PAUSE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "v5_2", "PAUSE_QUEUE")


def wait_turn(tag: str = "") -> None:
    if os.environ.get("V52_PRIORITY") == "1":
        return
    waited = 0
    while os.path.exists(PAUSE) or os.path.exists(PAUSE + "_FIX"):
        if waited % 600 == 0:
            print(f"[gpu_turn] {tag}: PAUSE var, bekleniyor ({waited}s)", flush=True)
        time.sleep(30)
        waited += 30
