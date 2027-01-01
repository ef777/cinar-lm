"""V6 hazırlık testleri (yalnız CPU, ağ yok): veri hattı (sahte parquet), kirlilik filtresi, WSD lr, eğitim + kaldığı
yerden devam eşdeğerliği."""
import json
import os
import random
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO]
TOK = r"E:\code\turkce_llm\tok\t4\a8b.ekt"
EKDIR = r"E:\code\turkce_llm\tok"
VAL = r"E:\cinar_veri\temiz_tr_val.u16"
BAYT_NPZ = r"E:\code\dusun\veri\dusun_veri.npz"
HAVE = all(os.path.exists(p) for p in (TOK, VAL, BAYT_NPZ))

from research.v6 import data_v6, train_v6  # noqa: E402


class TestNgram(unittest.TestCase):
    def test_contam_rule(self):
        rng = np.random.default_rng(0)
        ref_doc = rng.integers(1, 60000, 400)
        ref = data_v6.ref_hashes_from_tokens(np.concatenate([[0], ref_doc]).astype(np.uint16))
        clean = rng.integers(1, 60000, 400)
        self.assertFalse(data_v6.contaminated(clean, ref))
        copied = np.concatenate([clean[:200], ref_doc[100:160], clean[200:]])      # 60 tokenlik kopya -> 48 isabet
        self.assertTrue(data_v6.contaminated(copied, ref))
        tiny = np.concatenate([clean[:300], ref_doc[:14], clean[300:]])            # 2 isabet: tutulur
        self.assertFalse(data_v6.contaminated(tiny, ref))

    def test_wsd(self):
        f = train_v6.lr_factor
        self.assertAlmostEqual(f(0, 100, 1e9, 10), 0.01)
        self.assertAlmostEqual(f(500, 100, 1e9, 10), 1.0)
        self.assertAlmostEqual(f(500, 100, 5, 10), 0.55)
        self.assertAlmostEqual(f(500, 100, 0, 10), 0.1)


@unittest.skipUnless(HAVE, "yerel tokenizer/veri yok")
class TestFastDelta(unittest.TestCase):
    def test_equivalence(self):
        import katmanlar
        from research.v6 import fast_delta as FD
        self.assertLess(FD.self_check(torch.device("cpu")), 1e-4)
        g = torch.Generator().manual_seed(3)
        for T in (64, 200, 1):                                        # parça katı, artıklı, tek token
            q, k = (torch.nn.functional.normalize(torch.randn(1, 2, T, 8, generator=g), dim=-1) for _ in range(2))
            v = torch.randn(1, 2, T, 5, generator=g)
            be = torch.sigmoid(torch.randn(1, 2, T, 1, generator=g)) * 2
            ref, fast = FD._REF(q, k, v, be), FD.delta_parcali_hizli(q, k, v, be)
            self.assertEqual(ref.shape, fast.shape)
            self.assertLess(float((ref - fast).abs().max()), 1e-5)
        FD.enable()
        try:
            self.assertIs(katmanlar.delta_parcali, FD.delta_parcali_hizli)
        finally:
            FD.disable()
        self.assertIs(katmanlar.delta_parcali, FD._REF)


class TestEvalGates(unittest.TestCase):
    def test_gates(self):
        from research.v6.eval_v6 import gates
        v32 = {"5_nesne_k4_mc": 95.83, "3_nesne_k16_mc": 30.0, "yazmac_mc": 40.0, "5_nesne_k8_mc": 50.0}
        res = {"final_eval": {"temiz_kanonik": {"bpb": 1.570}, "v6_val256": {"bpb": 1.40}}, "final_v32": v32}
        g = gates(res, base_v6val256=1.50, k3={"exact": 1.49, "old": 1.49},
                  k4={"1024": {"peak_vram_mb": 345.0}, "65536": {"peak_vram_mb": 346.0}})
        self.assertEqual([g[k]["karar"] for k in ("K1", "K2", "K3", "K4", "K6")], ["PASS"] * 5)   # eşikler dahil
        g = gates({"final_eval": {"temiz_kanonik": {"bpb": 1.5701}, "v6_val256": {"bpb": 1.4001}},
                   "final_v32": dict(v32, yazmac_mc=35.0)}, base_v6val256=1.50, k3={"exact": 1.50, "old": 1.49},
                  k4={"1024": {"peak_vram_mb": 345.0}, "65536": {"peak_vram_mb": 346.5}})
        self.assertEqual([g[k]["karar"] for k in ("K1", "K2", "K3", "K4", "K6")], ["FAIL"] * 5)
        g = gates({"final_eval": {}, "final_v32": {"error": "x"}})
        self.assertTrue(all(g[k]["karar"] is None for k in ("K1", "K2", "K3", "K4", "K6")))

    def test_gates_b2(self):
        from research.v6.eval_v6 import gates_b2
        v32 = {"5_nesne_k4_mc": 70.83, "5_nesne_k4_parite": 91.67, "yazmac_mc": 15.0}
        res = {"final_eval": {"v6_val1024": {"bpb": 1.100}, "temiz_kanonik": {"bpb": 1.1775}}, "final_v32": v32}
        k4 = {"1024": {"peak_vram_mb": 354.5}, "65536": {"peak_vram_mb": 359.5}}
        g = gates_b2(res, k4, {"mean": 95.0, "per_seed": {3: 95.0}})
        self.assertEqual([g[k]["karar"] for k in ("B2-1", "B2-2", "B2-3", "B2-4", "B2-5")], ["PASS"] * 5)   # eşikler dahil
        res = {"final_eval": {"v6_val1024": {"bpb": 1.1001}, "temiz_kanonik": {"bpb": 1.1776}},
               "final_v32": dict(v32, yazmac_mc=14.9)}
        g = gates_b2(res, {"1024": {"peak_vram_mb": 354.5}, "65536": {"peak_vram_mb": 359.6}}, {"mean": 94.99, "per_seed": {}})
        self.assertEqual([g[k]["karar"] for k in ("B2-1", "B2-2", "B2-3", "B2-4", "B2-5")], ["FAIL"] * 5)
        g = gates_b2({"final_eval": {}, "final_v32": {"error": "x"}})
        self.assertTrue(all(d["karar"] is None for d in g.values()))


class TestDataPipeline(unittest.TestCase):
    def test_local_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        sys.path.insert(0, EKDIR)
        from ekintok import Tokenizer
        tok = Tokenizer(TOK)
        val = np.fromfile(VAL, dtype=np.uint16)
        cuts = np.flatnonzero(val == 0)
        val_docs = [tok.coz(val[s + 1:e].astype(np.uint32)) for s, e in zip(cuts[:40], cuts[1:41])]
        val_docs = [d for d in val_docs if len(d) > 400][:8]
        words = " ".join(val_docs).split()
        rnd = random.Random(0)
        fresh = [" ".join(rnd.sample(words, 120)) for _ in range(30)]               # karışık kelimeler: temiz
        tmp = tempfile.mkdtemp()
        try:
            def wr(src, name, texts):
                os.makedirs(os.path.join(tmp, "in", src), exist_ok=True)
                pq.write_table(pa.table({"text": texts}), os.path.join(tmp, "in", src, name), row_group_size=7)
            wr("fw2hq", "a.parquet", fresh[:15] + val_docs[:3] + [fresh[0]] + ["kısa"])  # 15 temiz, 3 kirli, 1 tekrar, 1 kısa
            wr("fw2hq", "z.parquet", fresh[20:30])                                       # son dosya = V6 doğrulama
            wr("wiki", "w.parquet", fresh[15:20] + val_docs[3:5])                        # 5 temiz, 2 kirli
            out = os.path.join(tmp, "out")
            man = data_v6.main(["--out", out, "--tmp", os.path.join(tmp, "t"), "--tok", TOK, "--ekintok_dir", EKDIR,
                                "--val_ref", VAL, "--target_tokens", "1e9", "--val_tokens", "1000000",
                                "--shard_tokens", "1500", "--mix", "fw2hq=0.5,wiki=0.5", "--local_dir",
                                os.path.join(tmp, "in")])
            s = man["sources"]
            self.assertEqual((s["fw2hq"]["docs"], s["fw2hq"]["contam"], s["fw2hq"]["dup"], s["fw2hq"]["short"]),
                             (15, 3, 1, 1))
            self.assertEqual((s["wiki"]["docs"], s["wiki"]["contam"]), (5, 2))
            self.assertEqual(man["val"]["docs"], 10)
            arr = np.concatenate([np.fromfile(os.path.join(out, sh["file"]), dtype=np.uint16) for sh in man["shards"]])
            self.assertEqual(len(arr), man["total_tokens"])
            self.assertEqual(int((arr == 0).sum()), 20)                                  # her belge 0 ile başlar
            self.assertEqual(arr[0], 0)
            first = tok.coz(arr[1:np.flatnonzero(arr == 0)[1]].astype(np.uint32))
            self.assertIn(first, fresh[15:20])                                           # ilk kaynak wiki
            with open(os.path.join(out, "manifest.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["total_tokens"], man["total_tokens"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@unittest.skipUnless(HAVE, "yerel tokenizer/veri yok")
class TestDurumSource(unittest.TestCase):
    """Ek 1: sentetik V3.2 muhakeme kaynağı — biçim, kota, sınav sorularının birebir dışlanması."""
    def test_durum(self):
        sys.path.insert(0, EKDIR)
        from ekintok import Tokenizer
        from cinar_sohbet import CEVAP_TOK, SON_TOK, SORU_TOK
        tok = Tokenizer(TOK)
        qs = data_v6.v32_test_questions()
        self.assertEqual(len(qs), 221)
        class W:
            def __init__(self):
                self.arrs = []
            def add(self, a):
                self.arrs.append(np.asarray(a))
        w, st = W(), dict(tokens=0, docs=0)
        data_v6.build_durum(tok, 300_000, w, st)
        self.assertGreaterEqual(st["tokens"], 300_000)
        self.assertGreater(st["excluded_test"], 0)
        seen_q = set()
        for a in w.arrs:
            self.assertEqual((int(a[0]), int(a[1]), int(a[-1])), (0, SORU_TOK, SON_TOK))
            c = int(np.flatnonzero(a == CEVAP_TOK)[0])
            seen_q.add(tok.coz(a[2:c].astype(np.uint32).tolist()))
        self.assertFalse(seen_q & qs, "sınav sorusu eğitim verisine girdi")
        self.assertTrue(any("beş bardak" in q for q in seen_q) and any("üç bardak" in q for q in seen_q))
        st2 = dict(tokens=0, docs=0)
        w2 = W()
        data_v6.build_durum(tok, 50_000, w2, st2)                      # aynı tohum -> aynı veri
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(w.arrs, w2.arrs)))

    def test_v32_suite_runs(self):
        sys.path.insert(0, EKDIR)
        torch.manual_seed(0)
        M = train_v6.CinarV5LM(**{**train_v6.BASE, **train_v6.CFGS["tiny"], "T_max": 512})
        r = train_v6.v32_suite(M, train_v6.load_tok(TOK, EKDIR), torch.device("cpu"))
        self.assertEqual(sorted(r), sorted(["3_nesne_k4_mc", "3_nesne_k8_mc", "3_nesne_k16_mc", "5_nesne_k4_mc",
                                            "5_nesne_k4_parite", "5_nesne_k8_mc", "5_nesne_k8_parite", "yazmac_mc",
                                            "yazmac_serbest"]))
        self.assertTrue(all(0.0 <= v <= 100.0 for v in r.values()))


@unittest.skipUnless(HAVE, "yerel veri yok")
class TestShardWeights(unittest.TestCase):
    def test_shard_w(self):
        tmp = tempfile.mkdtemp()
        try:
            for name, n in (("train_000", 3000), ("train_001", 1000), ("train_code", 500), ("train_temiz", 500)):
                np.zeros(n, np.uint16).tofile(os.path.join(tmp, name + ".u16"))
            a = train_v6.Shards(tmp)                                   # varsayılan: orantılı (davranış değişmedi)
            np.testing.assert_allclose(a.p, [3000 / 5000, 1000 / 5000, 500 / 5000, 500 / 5000])
            b = train_v6.Shards(tmp, "train_code=0.02,train_temiz.u16=0.05")
            p = dict(zip(b.files, b.p))
            self.assertAlmostEqual(p["train_code.u16"], 0.02)
            self.assertAlmostEqual(p["train_temiz.u16"], 0.05)
            self.assertAlmostEqual(p["train_000.u16"], 0.93 * 0.75)
            self.assertAlmostEqual(p["train_001.u16"], 0.93 * 0.25)
            self.assertAlmostEqual(float(b.p.sum()), 1.0)
            with self.assertRaises(AssertionError):
                train_v6.Shards(tmp, "train_yok=0.1")
            with self.assertRaises(AssertionError):
                train_v6.Shards(tmp, "train_code=0.6,train_temiz=0.5")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestTrainResume(unittest.TestCase):
    def _data(self, d):
        val = np.fromfile(VAL, dtype=np.uint16)
        os.makedirs(d, exist_ok=True)
        val[:60000].tofile(os.path.join(d, "train_000.u16"))
        val[60000:120000].tofile(os.path.join(d, "train_001.u16"))
        val[200000:230000].tofile(os.path.join(d, "v6_val.u16"))
        with np.load(BAYT_NPZ) as z:
            np.save(os.path.join(d, "bayt.npy"), z["bayt"].astype(np.int64))

    def _run(self, data, out, loc, steps, extra=()):
        return train_v6.main(["--data", data, "--out", out, "--local_ckpt", loc, "--bayt", os.path.join(data, "bayt.npy"),
                              "--cfg", "tiny", "--T", "64", "--batch_tokens", "256", "--micro_bs", "2",
                              "--device", "cpu", "--hours", "100", "--max_steps", str(steps), "--warmup", "3",
                              "--log_every", "1", *extra])

    def test_resume_equivalence(self):
        torch.use_deterministic_algorithms(True, warn_only=True)
        tmp = tempfile.mkdtemp()
        try:
            data = os.path.join(tmp, "data")
            self._data(data)
            ra = self._run(data, os.path.join(tmp, "A"), os.path.join(tmp, "A_loc"), 4)
            self._run(data, os.path.join(tmp, "B"), os.path.join(tmp, "B_loc"), 2)
            rb = self._run(data, os.path.join(tmp, "B"), os.path.join(tmp, "B_loc"), 4)
            self.assertEqual((ra["step"], rb["step"]), (4, 4))
            self.assertEqual(ra["tokens"], rb["tokens"])
            ma = torch.load(os.path.join(tmp, "A_loc", "ckpt_last.pt"), weights_only=False)["model"]
            mb = torch.load(os.path.join(tmp, "B_loc", "ckpt_last.pt"), weights_only=False)["model"]
            diff = max(float((ma[k].float() - mb[k].float()).abs().max()) for k in ma)
            self.assertLess(diff, 1e-5, f"devam eden koşu kesintisiz koşudan farklı: {diff}")
            self.assertIn("devam", [e["event"] for e in rb["events"]])
            self.assertTrue(rb["final_eval"])
            self.assertTrue(os.path.exists(os.path.join(tmp, "B", "cinar_v6_tiny_final.pt")))   # Drive kopyası
            self.assertTrue(os.path.exists(os.path.join(tmp, "B", "ckpt_prev.pt")))
            with open(os.path.join(tmp, "B", "butce.json"), encoding="utf-8") as f:
                self.assertEqual(len(json.load(f)["sessions"]), 2)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_budget_exhausted(self):
        tmp = tempfile.mkdtemp()
        try:
            data = os.path.join(tmp, "data")
            self._data(data)
            out = os.path.join(tmp, "C")
            os.makedirs(out)
            train_v6.write_budget(out, {"used_h": 7.8, "sessions": []})
            with self.assertRaises(SystemExit):
                self._run(data, out, os.path.join(tmp, "C_loc"), 4, ("--budget_total_h", "8"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
