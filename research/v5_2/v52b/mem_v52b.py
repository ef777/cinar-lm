r"""V5.2b R7 (ön kayıt §5): sabit çekirdek (köprü dahil) < 500 KB. CPU, LM yüklenmez.
LM bileşenleri P9 kesin akış motorunun ölçümünden (results/v5_2/p9_stream/p9_xpu.json, L=65536, bridge açık);
köprünün V5.2b'ye özgü durumları burada gerçek tensörlerden ölçülür:
  * çekirdek + kanıt durumu: BackEndB.core_values'un taşıdığı `state` (gerçek seçilmiş çekirdek, test programı, etiket paketleri)
  * IndentScan: iki Z_16 sayaç dağılımı (c, p) + önceki token'ın e_proj çıktısı (ep_prev) — akışta taşınması gereken durum
  * Horner okuyucu ve parser halka KV: ParserB = ParserP + IndentScan olduğundan P9 ParserP ölçümüyle aynı (V5.2a+).
"Sabit çekirdek" tanımı V5 Bölüm 8 / V5.2a A7 ile aynı: pencere KV halka tamponları HARİÇ (onlar da sabit ama ayrıca raporlanır)."""
import json
import os
import sys

import torch

sys.path[:0] = [os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")), r"E:\code\turkce_llm\tok"]
from research.v5.v5g_bridge.bridge import DigitTokenizer  # noqa: E402
from research.v5_2 import v52_data as D  # noqa: E402
from research.v5_2.p1_syntax.p1_models import D_CTR  # noqa: E402
from research.v5_2.v52_model import oracle_packets52  # noqa: E402
from research.v5_2.v52b import v52b_data as BD  # noqa: E402
from research.v5_2.v52b.v52b_model import BackEndB, ParserB  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
CORE = r"E:\cinar_cikti\v5_2\core_v2_p2h4_s0.pt"


def nb(o):
    if isinstance(o, torch.Tensor):
        return o.numel() * o.element_size()
    if isinstance(o, dict):
        return sum(nb(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return sum(nb(v) for v in o)
    return 0


def main():
    tk = DigitTokenizer()
    core_sd = torch.load(CORE, map_location="cpu", weights_only=False)["state_dict"]
    be = BackEndB("bridge", d=256, d_lm=832, core_sd=core_sd, core_flags={"product_exec": True, "local_frames": True}).eval()
    p = ParserB(d_lm=832, n_feats=14, d=256, n=2)
    out = {}
    for reg in ("iid", "deep", "deep_long", "len128"):
        s = BD.eval_set52b("test", reg, "python", 1, tk)
        b = BD.pack52b([BD.render52b(s[0], "python", tk)])
        T = b["ids"].shape[1]
        with torch.no_grad():
            _inj, aux = be(torch.zeros(1, T, 256), {}, b["valid"].float(), oracle_P=oracle_packets52(b), cnt=b["cnt"])
        st = aux["state"]
        out[reg] = {"T": int(T), "core_state_bytes": nb(st),
                    "core_state_parts": {k: nb(v) for k, v in st.items()} if isinstance(st, dict) else None}
    core_b = max(v["core_state_bytes"] for v in out.values())
    indent_b = 2 * D_CTR * 4 + p.e_proj.out_features * 4          # c, p (fp32) + ep_prev (fp32)
    p9 = json.load(open(os.path.join(ROOT, "results", "v5_2", "p9_stream", "p9_xpu.json"), encoding="utf-8"))
    sb = p9["exact_bridge_on"]["65536"]["state_bytes"]
    lm_fixed = sb["lm_s3_mem"] + sb["lm_monoid_slot"] + sb["lm_stack"] + sb["lm_v5_exec"]
    fixed = lm_fixed + sb["horner"] + indent_b + core_b
    windows = sb["lm_swa_kv"] + sb["parser_kv"]
    res = {"gate": "R7 sabit çekirdek (köprü dahil) < 500 KB", "per_regime_core": out,
           "components_bytes": {"lm_fixed_core (P9 ölçümü: s3_mem+monoid+stack+v5_exec)": lm_fixed, "horner (P9)": sb["horner"],
                                "indent_scan (c,p,ep_prev)": indent_b, "v52b_core_and_evidence (ölçülen, en büyük rejim)": core_b},
           "fixed_core_bytes": fixed, "fixed_core_kb": round(fixed / 1024, 1),
           "window_kv_bytes (lm_swa_kv + parser_kv; sabit, çekirdek dışı)": windows,
           "total_state_bytes": fixed + windows, "pass": fixed < 500 * 1024,
           "source_p9": "results/v5_2/p9_stream/p9_xpu.json exact_bridge_on L=65536"}
    os.makedirs(os.path.join(ROOT, "results", "v5_2", "v52b"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "v5_2", "v52b", "v52b_memory.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
