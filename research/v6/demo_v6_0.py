r"""ÇINAR V6-0 deneme prototipi: V6-0 gövdesi (161M, yerel devam eğitimi) + önerilen köprü `p8b_bridge_ws0_s4` (Ek 5).

Her soru için: yalnız dil modelinin cevabı, dil modeli + öğrenilmiş işlemcinin cevabı ve işlemcinin ham metinde bulduğu komutlar.
Çıkarımda Python yürütücü / ayrıştırıcı / oracle YOKTUR; doğru cevap yalnız puanlama için üreteçten gelir.

  python research/v6/demo_v6_0.py                          # etkileşimli
  python research/v6/demo_v6_0.py --soru "Değişkenler: ..."  # tek soru
  python research/v6/demo_v6_0.py --ornek 64 --md results/v6/v6_0/demo_ws0_s4.md
      # yeni bir tohumla (eğitim/doğrulama/test tohumlarından ayrı) üretilen sorular + koşudan önce sabitlenmiş 3 el yazısı soru

Örnek sorular `nlvars_data` üretecinden SEED_DEMO ile gelir; doğrulama ve test kümeleriyle aynı değildir (aynı dağılımdan).
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
W = r"E:\cinar_cikti\v6\v6_0"
os.environ.setdefault("CINAR_LM_CKPT", os.path.join(W, "cinar_v6_S161_final.pt"))
os.environ.setdefault("CINAR_LM_SHA256", "4eb8c184e2ea03e7cc2b8bb7c5f01f08d103a93faa79eb77aa0c6c992bd4fd4a")
os.environ.setdefault("CINAR_OUT_W", os.path.join(W, "kopru"))
os.environ.setdefault("CINAR_RES_ROOT", os.path.join(REPO, "results", "v6", "v6_0"))
sys.path[:0] = [REPO, r"E:\code\turkce_llm\tok"]

import torch  # noqa: E402

from research.v4.v4_lm.train_small_lm import CEVAP_TOK, SORU_TOK  # noqa: E402
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2.demo.demo_cinar import greedy, trace  # noqa: E402
from research.v5_2.p8_integrated import nlvars_data as NV  # noqa: E402
from research.v5_2.p8_integrated.diag_false_activation import load_model  # noqa: E402

SEED_DEMO = 8_400_000          # eğitim 8,1M · doğrulama 8,2M · test 8,3M
# Koşudan ÖNCE sabitlendi (2027-01-01 ~21:50, ilk koşudan önce); seçme yok. (soru, doğru cevap, not)
EL_YAZISI = [
    ("Değişkenler: p=3, q=7, r=1, s=9. İşlemler: takas(p, s); r = q; q = (q + 2) mod 10; s = r; takas(q, r); p = 4; "
     "s = (s - 1) mod 10; takas(p, q); r = p. Son durumda s kaçtır?", "6", "V5.2 demo örneği (kalıp içi, görülmemiş adlar, 9 işlem)"),
    ("Değişkenler: a=4, b=9, c=1, d=6. İşlemler: a = (a + 2) mod 10; takas(a, b); c = a; d = (d - 1) mod 10. "
     "Son durumda c kaçtır?", "9", "kalıp içi, eğitim adları, 4 işlem"),
    ("x 5 olsun, y 2 olsun. x ile y'nin yerini değiştir, sonra x'e 3 ekle. x kaç olur?", "5",
     "KALIP DIŞI serbest Türkçe (ayrıştırıcı bu biçimi eğitimde görmedi; sınırı göstermek için)"),
]


def ask(M, tk, q, dev):
    ids = [SORU_TOK] + [int(i) for i in tk.tok.kodla(q)] + [CEVAP_TOK]
    off = tk.tok.coz(greedy(M, ids, dev, False)).strip()
    on = tk.tok.coz(greedy(M, ids, dev, True)).strip()
    M.bridge_on = True
    rows, qreg, val, g = trace(M, ids, dev, tk.tok)
    return off, on, rows, qreg, val, g


def fmt_rows(rows):
    out = []
    for t, piece, op, d, s1, s2, im in rows:
        extra = f" sabit={im}" if op in ("SET", "ADDI") else ""
        out.append(f"@{t} {piece!r} {op} dst=r{d} src1=r{s1} src2=r{s2}{extra}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="PN:p8b_bridge_ws0_s4")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--min_events", type=int, default=1, help="P8a kanıt kapısı (0: kapalı)")
    ap.add_argument("--soru", default="")
    ap.add_argument("--ornek", type=int, default=0, help="üreteçten N soru (resmî OOD biçimi: adlar p–s, 8–12 işlem)")
    ap.add_argument("--md", default="", help="--ornek sonuçlarının yazılacağı Markdown dosyası")
    a = ap.parse_args()
    dev = torch.device(a.device)
    tk = DigitTokenizer()
    M = load_model(a.model, dev).eval()
    M.backend.min_events = a.min_events
    print(f"Gövde: {os.environ['CINAR_LM_CKPT']} | köprü: {a.model} | kanıt kapısı k={a.min_events}", flush=True)

    if a.ornek:
        t0 = time.time()
        L = [f"# ÇINAR V6-0 deneme prototipi — örnek sorular", "",
             f"_Gövde `cinar_v6_S161_final.pt` (SHA-256 `{os.environ['CINAR_LM_SHA256'][:12]}…`), köprü `{a.model[3:]}`, "
             f"kanıt kapısı k={a.min_events}, açgözlü üretim, aygıt {a.device}. Üretilen sorular `nlvars_data` üretecinden "
             f"SEED_DEMO={SEED_DEMO} ile (eğitim/doğrulama/test tohumlarından ayrı), resmî OOD biçimi: görülmemiş adlar p–s, "
             f"8–12 işlem. El yazısı 3 soru koşudan önce sabitlendi; seçme yok. Üreten: `research/v6/demo_v6_0.py`._", ""]
        rng = random.Random(SEED_DEMO)
        items = []
        while len(items) < a.ornek:
            vnames, init, ops, q, ans = NV.sample(rng, "ood")
            text = NV.build_text(vnames, init, ops, q)[0]
            items.append((text, str(ans), f"üretilmiş, {len(ops)} işlem"))
        res = []
        for i, (q, ans, note) in enumerate(EL_YAZISI + items):
            off, on, rows, qreg, val, g = ask(M, tk, q, dev)
            res.append((q, ans, note, off, on, rows, qreg, val, g))
            print(f"[{i + 1}/{len(EL_YAZISI) + len(items)}] doğru={ans} | LM={off!r} | LM+işlemci={on!r} | {note}", flush=True)
        gen = res[len(EL_YAZISI):]
        n_off = sum(r[3] == r[1] for r in gen)
        n_on = sum(r[4] == r[1] for r in gen)
        L += ["## Özet (üretilmiş sorular)", "",
              f"| | Doğru / {len(gen)} | % |", "|---|---|---|",
              f"| Yalnız dil modeli | {n_off} | {100 * n_off / len(gen):.1f} |",
              f"| Dil modeli + öğrenilmiş işlemci | {n_on} | {100 * n_on / len(gen):.1f} |", "",
              f"Süre {time.time() - t0:.0f} s. Bu küçük örneklem bir test değildir (resmî test: `p8b_test_nlvars_ws0_s4.json`, n=512: "
              f"köprü 99,02, yalnız dil modeli 21,09). Puanlama da farklı: burada serbest açgözlü üretim ve dizgi eşitliği; testte "
              f"cevap satırlarının tamamı öğretmen zorlamalı puanlanır. Yalnız dil modelinin buradaki oranı bu yüzden ve küçük "
              f"örneklem yüzünden testtekinden farklı olabilir.", "",
              "## El yazısı sorular (koşudan önce sabitlendi)", ""]
        for q, ans, note, off, on, rows, qreg, val, g in res[:len(EL_YAZISI)]:
            L += [f"**Soru** ({note}): {q}", "",
                  f"- Doğru cevap: **{ans}**",
                  f"- Yalnız dil modeli: `{off}` {'✓' if off == ans else '✗'}",
                  f"- Dil modeli + işlemci: `{on}` {'✓' if on == ans else '✗'}",
                  f"- İşlemcinin bulduğu komutlar ({len(rows)}): " + ("; ".join(fmt_rows(rows)) if rows else "yok"),
                  f"- Cevap konumunda sorgulanan yazmaç r{qreg}" + (f" = {val[1]}" if val else "") + f", kapı {g:.3f}", ""]
        L += ["## Üretilmiş soruların ilk 5'i (sırayla)", ""]
        for q, ans, note, off, on, rows, qreg, val, g in gen[:5]:
            L += [f"**Soru** ({note}): {q}", "",
                  f"- Doğru **{ans}** · yalnız dil modeli `{off}` {'✓' if off == ans else '✗'} · dil modeli + işlemci `{on}` "
                  f"{'✓' if on == ans else '✗'} · {len(rows)} komut", ""]
        if a.md:
            with open(a.md, "w", encoding="utf-8") as f:
                f.write("\n".join(L) + "\n")
            print(">>>", a.md)
        return

    qs = [a.soru] if a.soru else None
    while True:
        if qs is not None:
            if not qs:
                break
            q = qs.pop(0)
        else:
            try:
                q = input("\nSoru (boş = çık): ").strip()
            except EOFError:
                break
            if not q:
                break
        off, on, rows, qreg, val, g = ask(M, tk, q, dev)
        print(f"  Yalnız dil modeli : {off!r}")
        print(f"  + işlemci         : {on!r}")
        print(f"  işlemci komutları ({len(rows)}):")
        for r in fmt_rows(rows):
            print("    " + r)
        if val is not None:
            print(f"  cevap konumunda sorgulanan yazmaç r{qreg} = {val[1]}, kapı {g:.3f}")


if __name__ == "__main__":
    main()
