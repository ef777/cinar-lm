"""V5.2b doğrulama eğrisi (yalnız izleme; ön kayıtlı karar DEĞİL): ara checkpoint'ler (st300/600/900) + son (st1200),
doğrulama kümesi n=48/rejim. Ham JSON: results/v5_2/v52b/v52b{tag}_s{seed}_val.json (`run_v52b_val.sh`).
Çıktı: results/v5_2/v52b/SUMMARY_val_curve.{md,json}
"""
import json
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[3] / "results" / "v5_2" / "v52b"
TAGS = [("_st300", 300), ("_st600", 600), ("_st900", 900), ("", 1200)]
CELLS = ["python_iid", "turkish_iid", "python_num_held", "turkish_num_held", "python_deep", "turkish_deep",
         "python_cascade", "turkish_cascade"]


def main():
    rows, out = [], {}
    for tag, step in TAGS:
        for s in range(3):
            p = R / f"v52b{tag}_s{s}_val.json"
            if not p.exists():
                continue
            b = json.loads(p.read_text(encoding="utf-8"))["results"]["bridge"]
            out.setdefault(step, {})[s] = {c: b.get(c) for c in CELLS}
    lines = ["# V5.2b doğrulama eğrisi (otomatik, ham JSON; yalnız izleme, karar yok)", "",
             "Doğrulama kümesi, n=48/rejim, `bridge` cevap doğruluğu (%). Satır başına tohum 0 / 1 / 2.", "",
             "| adım | " + " | ".join(CELLS) + " |", "|---|" + "---|" * len(CELLS)]
    for step in sorted(out):
        cells = []
        for c in CELLS:
            xs = [out[step][s][c] for s in sorted(out[step]) if out[step][s][c] is not None]
            cells.append(" / ".join(f"{x:.1f}" for x in xs))
        lines.append(f"| {step} | " + " | ".join(cells) + " |")
    lines += ["", "Ön kayıtlı protokol son checkpoint'tir (st1200); bu tablo seçim için kullanılmadı."]
    (R / "SUMMARY_val_curve.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (R / "SUMMARY_val_curve.json").write_text(json.dumps({str(k): v for k, v in out.items()}, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
