r"""V5.2a veri sızıntısı denetimi: test programlarının doğrulama kümeleri ve 3 tohumun TAM eğitim akışıyla hash çakışması."""
import json, os, sys
sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5_2 import v52_data as D
from research.v5_2.train_v52a import RES_DIR

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
out = {s: D.overlap_report(n_train_steps=steps, B=48, seed=s, n_eval=256, n_val=128) for s in (0, 1, 2)}
os.makedirs(RES_DIR, exist_ok=True)
json.dump({"steps": steps, "B": 48, "per_seed": out}, open(os.path.join(RES_DIR, "v52a_overlap.json"), "w", encoding="utf-8"), indent=2)
for s, r in out.items():
    print(s, {k: v for k, v in r.items() if k != "per_regime_test_in_train"},
          {k: v for k, v in r["per_regime_test_in_train"].items() if v})
