"""Qwen2.5-3B-Instruct (3.09B) Gerçek 4. Sütun Muhakeme & OOD Sınavı (Sıfır-CoT Doğrudan Yanıt Protokolü).

Saf PyTorch + safetensors + tokenizers ile (transformers paketi gerektirmeden) Qwen2.5-3B-Instruct
ağırlıklarını yükler ve muhakeme_150m_test.py ile BİREBİR AYNI 7 kategorilik + OOD uzun-ufuk
sınavını (3-Nesne 1..48h, 5-Nesne 1..16h + parite, Yazmaç, 3/5-Kişi Sıralama, Kıyas, Aritmetik)
sıfır-CoT doğrudan yanıt protokolüyle ölçer.

Şeffaflık notu:
  Qwen2.5-3B-Instruct'a her soru resmi sohbet şablonuyla (<|im_start|>user ... <|im_end|>) ve
  "Yalnızca son cevabı yaz, ara adım yazma" yönergesiyle verilir; ardından tüm aday cevaplar
  koşullu ortalama log-olasılıkla puanlanır (muhakeme_150m_test.py ile birebir aynı değerlendirme!).
"""
import argparse
import itertools
import json
import math
import os
import random
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer as HFTokenizer

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
QWEN_DIR = r"E:\cinar_veri\qwen25_3b"
sys.path.insert(0, CINAR_DIR)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        f = x.float()
        return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rope_qwen2(q, k, cos, sin):
    # q: (B, H, L, dh), k: (B, Hkv, L, dh), cos/sin: (1, 1, L, dh)
    def rot(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)
    qf, kf = q.float(), k.float()
    q_out = (qf * cos + rot(qf) * sin).to(q.dtype)
    k_out = (kf * cos + rot(kf) * sin).to(k.dtype)
    return q_out, k_out


class Qwen2Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["hidden_size"]
        im = cfg["intermediate_size"]
        self.nh = cfg["num_attention_heads"]
        self.nkv = cfg["num_key_value_heads"]
        self.dh = d // self.nh
        self.rep = self.nh // self.nkv
        eps = cfg["rms_norm_eps"]
        self.input_layernorm = RMSNorm(d, eps)
        self.post_attention_layernorm = RMSNorm(d, eps)
        self.q_proj = nn.Linear(d, self.nh * self.dh, bias=True)
        self.k_proj = nn.Linear(d, self.nkv * self.dh, bias=True)
        self.v_proj = nn.Linear(d, self.nkv * self.dh, bias=True)
        self.o_proj = nn.Linear(self.nh * self.dh, d, bias=False)
        self.gate_proj = nn.Linear(d, im, bias=False)
        self.up_proj = nn.Linear(d, im, bias=False)
        self.down_proj = nn.Linear(im, d, bias=False)

    def forward(self, x, cos, sin):
        B, L, D = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(B, L, self.nh, self.dh).transpose(1, 2)
        k = self.k_proj(h).view(B, L, self.nkv, self.dh).transpose(1, 2)
        v = self.v_proj(h).view(B, L, self.nkv, self.dh).transpose(1, 2)
        q, k = rope_qwen2(q, k, cos, sin)
        if self.rep > 1:
            k = k.repeat_interleave(self.rep, dim=1)
            v = v.repeat_interleave(self.rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, L, D))
        h2 = self.post_attention_layernorm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class Qwen2Model(nn.Module):
    def __init__(self, cfg, max_len=1024):
        super().__init__()
        self.cfg = cfg
        d = cfg["hidden_size"]
        dh = d // cfg["num_attention_heads"]
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], d)
        self.layers = nn.ModuleList([Qwen2Layer(cfg) for _ in range(cfg["num_hidden_layers"])])
        self.norm = RMSNorm(d, cfg["rms_norm_eps"])
        inv_freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, input_ids, pos_slice=None):
        B, L = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos = self.cos[:, :, :L, :]
        sin = self.sin[:, :, :L, :]
        for layer in self.layers:
            x = layer(x, cos, sin)
        x = self.norm(x)
        if pos_slice is not None:
            x = x[:, pos_slice, :]
        return F.linear(x, self.embed_tokens.weight)


def qwen_yukle(model_dir=QWEN_DIR, dev="xpu"):
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tok = HFTokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    dtype = torch.bfloat16
    with torch.device("meta"):
        M = Qwen2Model(cfg, max_len=1024)
    # RoPE buffer'larını gerçek tensör olarak yeniden kur (meta'da değil):
    dh = cfg["hidden_size"] // cfg["num_attention_heads"]
    inv_freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
    freqs = torch.outer(torch.arange(1024, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    M.register_buffer("cos", emb.cos()[None, None, :, :], persistent=False)
    M.register_buffer("sin", emb.sin()[None, None, :, :], persistent=False)

    # Sıfır-kopya (assign=True) shard-by-shard yükleme (~6.2 GB tepe bellek, 30 GB kopya yok!):
    for fn in sorted(os.listdir(model_dir)):
        if not fn.endswith(".safetensors"):
            continue
        sd = load_file(os.path.join(model_dir, fn), device="cpu")
        part = {}
        for k, v in sd.items():
            nk = k[6:] if k.startswith("model.") else k
            if nk == "lm_head.weight":
                continue
            nk = nk.replace(".self_attn.", ".").replace(".mlp.", ".")
            part[nk] = v.to(dtype=dtype)
        del sd
        M.load_state_dict(part, strict=False, assign=True)
        del part
    M = M.to(dev).eval()
    return M, tok, cfg


def qwen_istem(soru, on_ek=""):
    sys_msg = "Sen dikkatli bir mantık asistanısın. Ara adım yazmadan yalnızca doğrudan son cevabı ver."
    txt = (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{soru.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{on_ek}"
    )
    return txt


@torch.no_grad()
def qwen_aday_puanla(M, tok, soru, on_ek, adaylar, dev, parca=4):
    baz = tok.encode(qwen_istem(soru, on_ek), add_special_tokens=False).ids
    baz_len = len(baz)
    aday_toks = [tok.encode(a, add_special_tokens=False).ids for a in adaylar]
    max_l = max(len(t) for t in aday_toks)
    B = len(adaylar)
    pad_id = 151643
    X = torch.full((B, baz_len + max_l), pad_id, dtype=torch.long)
    for i, t in enumerate(aday_toks):
        X[i, :baz_len] = torch.tensor(baz, dtype=torch.long)
        X[i, baz_len:baz_len + len(t)] = torch.tensor(t, dtype=torch.long)

    sl = slice(baz_len - 1, baz_len - 1 + max_l)
    scores = []
    for p0 in range(0, B, parca):
        xb = X[p0:p0 + parca].to(dev)
        lg = M(xb[:, :-1], pos_slice=sl).float()
        lp = F.log_softmax(lg, dim=-1).cpu()
        for j in range(len(xb)):
            t = aday_toks[p0 + j]
            s_val = sum(float(lp[j, k, tid].item()) for k, tid in enumerate(t))
            scores.append(s_val / max(1, len(t)))
    return max(range(B), key=lambda i: scores[i]), scores


@torch.no_grad()
def qwen_uret(M, tok, soru, dev, max_yeni=20):
    ids = tok.encode(qwen_istem(soru, ""), add_special_tokens=False).ids
    gen = []
    for _ in range(max_yeni):
        xb = torch.tensor([ids], dtype=torch.long, device=dev)
        lg = M(xb, pos_slice=slice(-1, None))[0, 0].float()
        nxt = int(lg.argmax().item())
        if nxt in (151643, 151645):
            break
        ids.append(nxt)
        gen.append(nxt)
    return tok.decode(gen).strip()


def perm_parite(p):
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return inv & 1


def tam_sinav(cihaz="xpu"):
    if cihaz == "xpu" and torch.xpu.is_available():
        torch.xpu.set_per_process_memory_fraction(0.75)
    dev = torch.device(cihaz)
    t0 = time.time()
    print(f"Qwen2.5-3B-Instruct yükleniyor ({cihaz})...", flush=True)
    M, tok, cfg = qwen_yukle(QWEN_DIR, dev=dev)
    print(f"  Yüklendi ({time.time()-t0:.1f}s) | sanity: 'Türkiye başkenti?' -> {qwen_uret(M, tok, 'Türkiye nin başkenti neresidir?', dev, 12)!r}", flush=True)

    rapor = {"model": "Qwen2.5-3B-Instruct", "param": 3_085_938_688, "protokol": "zero-CoT direct answer"}

    # 1) 3-Nesne (1,2,4,8,16 + OOD 32, 48):
    aday3 = ["".join(p) for p in itertools.permutations("ABC")]
    h3 = [
        ("sol ve orta bardak yer değiştirir", lambda s: (s[1], s[0], s[2])),
        ("orta ve sağ bardak yer değiştirir", lambda s: (s[0], s[2], s[1])),
        ("sol ve sağ bardak yer değiştirir", lambda s: (s[2], s[1], s[0])),
        ("bardaklar sola kaydırılır", lambda s: (s[1], s[2], s[0])),
        ("bardaklar sağa kaydırılır", lambda s: (s[2], s[0], s[1])),
    ]
    rapor["t1_3nesne"] = {}
    for k, seed_k, n_q in [(1, 3001, 30), (2, 3001, 30), (4, 3001, 30), (8, 3001, 30), (16, 3001, 30), (32, 77001, 24), (48, 77001, 24)]:
        rng = random.Random(seed_k + k * 17)
        dog = 0
        for _ in range(n_q):
            st = ("A", "B", "C")
            adim = []
            for idx_m in range(1, k + 1):
                ac, fn = rng.choice(h3)
                st = fn(st)
                adim.append(f"{idx_m}. adımda {ac}")
            soru = "Başlangıçta A, B, C sırasıyla dizilmiş üç bardak var. " + "; ".join(adim) + ". Son durumda bardakların sırası ne olur?"
            bi, _ = qwen_aday_puanla(M, tok, soru, "", aday3, dev, parca=6)
            if aday3[bi] == "".join(st):
                dog += 1
        rapor["t1_3nesne"][str(k)] = {"dogru": dog, "toplam": n_q, "oran": round(dog / n_q, 4)}
        print(f"  Qwen3B 3-Nesne {k:2d}h: {dog:2d}/{n_q} (%{100*dog/n_q:5.1f})", flush=True)

    # 2) 5-Nesne (1,2,4,8,16 — 120 aday + parite):
    perms5 = list(itertools.permutations("ABCDE"))
    aday5 = ["".join(p) for p in perms5]
    par5 = {a: perm_parite(p) for a, p in zip(aday5, perms5)}
    h5 = [
        ("1. ve 2. bardak yer değiştirir", lambda s: (s[1], s[0], s[2], s[3], s[4])),
        ("2. ve 3. bardak yer değiştirir", lambda s: (s[0], s[2], s[1], s[3], s[4])),
        ("3. ve 4. bardak yer değiştirir", lambda s: (s[0], s[1], s[3], s[2], s[4])),
        ("4. ve 5. bardak yer değiştirir", lambda s: (s[0], s[1], s[2], s[4], s[3])),
    ]
    rapor["t2_5nesne"] = {}
    for k in [1, 2, 4, 8, 16]:
        rng = random.Random(5001 + k * 19)
        n_q = 16
        d5, d5p = 0, 0
        for _ in range(n_q):
            st = ("A", "B", "C", "D", "E")
            adim = []
            for idx_m in range(1, k + 1):
                ac, fn = rng.choice(h5)
                st = fn(st)
                adim.append(f"{idx_m}. adımda {ac}")
            hedef = "".join(st)
            soru = "Başlangıçta A, B, C, D, E sırasıyla dizilmiş beş bardak var. " + "; ".join(adim) + ". Son durumda beş bardağın sırası ne olur?"
            bi, _ = qwen_aday_puanla(M, tok, soru, "", aday5, dev, parca=8)
            if aday5[bi] == hedef:
                d5 += 1
            if par5[aday5[bi]] == par5[hedef]:
                d5p += 1
        rapor["t2_5nesne"][str(k)] = {"dogru": d5, "toplam": n_q, "oran": round(d5 / n_q, 4), "parite_oran": round(d5p / n_q, 4)}
        print(f"  Qwen3B 5-Nesne {k:2d}h: {d5:2d}/{n_q} (%{100*d5/n_q:5.1f}) | parite=%{100*d5p/n_q:5.1f}", flush=True)

    # 3) Yazmaç 3-adım & OOD 8-adım P,Q,R:
    rng = random.Random(7001)
    d_y3 = 0
    for _ in range(20):
        x, y, z = rng.randint(1, 5), rng.randint(1, 5), rng.randint(1, 5)
        x0, y0, z0 = x, y, z
        x, y = y, x
        vn = rng.randint(6, 9)
        y = vn
        x += 1
        soru = f"Başlangıçta X={x0}, Y={y0}, Z={z0}. Önce X ile Y'nin değeri yer değiştirir, sonra Y'nin değeri {vn} yapılır, sonra X'in değerine 1 eklenir. Son durumda X kaç olur?"
        hedef = str(x)
        aday = sorted(list({hedef, str(x + 1), str(max(0, x - 1)), str(y), str(z)}))[:4]
        if hedef not in aday:
            aday[0] = hedef
        rng.shuffle(aday)
        bi, _ = qwen_aday_puanla(M, tok, soru, "", aday, dev, parca=4)
        if aday[bi] == hedef:
            d_y3 += 1
    rapor["t3_yazmac"] = {"dogru": d_y3, "toplam": 20, "oran": round(d_y3 / 20, 4)}
    print(f"  Qwen3B Yazmaç 3-adım: {d_y3}/20 (%{100*d_y3/20:5.1f})", flush=True)

    # OOD 8-adım P,Q,R:
    rng7 = random.Random(77099)
    d_y8 = 0
    for _ in range(20):
        p_v, q_v, r_v = rng7.randint(1, 5), rng7.randint(1, 5), rng7.randint(1, 5)
        p0, q0, r0 = p_v, q_v, r_v
        ops = []
        for _ in range(8):
            o = rng7.randrange(5)
            if o == 0:
                p_v, q_v = q_v, p_v; ops.append("P ile Q yer değiştirir")
            elif o == 1:
                q_v, r_v = r_v, q_v; ops.append("Q ile R yer değiştirir")
            elif o == 2:
                nv = rng7.randint(1, 9); q_v = nv; ops.append(f"Q değeri {nv} yapılır")
            elif o == 3:
                p_v += 1; ops.append("P değerine 1 eklenir")
            else:
                if p_v == q_v: q_v, r_v = r_v, q_v
                ops.append("eğer P ile Q eşitse Q ile R yer değiştirir")
        soru = f"Başlangıçta P={p0}, Q={q0}, R={r0}. " + ", sonra ".join(ops) + ". Son durumda P kaç olur?"
        hedef = str(p_v)
        aday = sorted(list({hedef, str(p_v + 1), str(max(0, p_v - 1)), str(q_v), str(r_v)}))[:4]
        if hedef not in aday: aday[0] = hedef
        rng7.shuffle(aday)
        bi, _ = qwen_aday_puanla(M, tok, soru, "", aday, dev, parca=4)
        if aday[bi] == hedef: d_y8 += 1
    rapor["t3_ood_yazmac_8h"] = {"dogru": d_y8, "toplam": 20, "oran": round(d_y8 / 20, 4)}
    print(f"  Qwen3B OOD Yazmaç 8-adım: {d_y8}/20 (%{100*d_y8/20:5.1f})", flush=True)

    # 4) Geçişli Sıralama (3 kişi & OOD 5 kişi):
    rng8 = random.Random(8001)
    isimler = ["Ali", "Burak", "Cem", "Deniz", "Emre", "Furkan", "Gizem", "Hande", "Kerem", "Leyla"]
    oz = [("uzundur", "en uzun", "en kısa"), ("yaşlıdır", "en yaşlı", "en genç"), ("hızlıdır", "en hızlı", "en yavaş"), ("ağırdır", "en ağır", "en hafif")]
    d_s3 = 0
    for qi in range(24):
        a, b, c = rng8.sample(isimler, 3)
        kars, ec, ea = rng8.choice(oz)
        eb = (qi % 2 == 0)
        sr = [f"{a}, {b}'den daha {kars}.", f"{b}, {c}'den daha {kars}."]
        if qi % 3 == 0: sr.reverse()
        soru = " ".join(sr) + f" Bu üç kişi arasında {ec if eb else ea} kimdir?"
        hedef = a if eb else c
        aday = [a, b, c]; rng8.shuffle(aday)
        bi, _ = qwen_aday_puanla(M, tok, soru, "", aday, dev, parca=3)
        if aday[bi] == hedef: d_s3 += 1
    rapor["t4_siralama_3k"] = {"dogru": d_s3, "toplam": 24, "oran": round(d_s3 / 24, 4)}
    print(f"  Qwen3B Sıralama 3-kişi: {d_s3}/24 (%{100*d_s3/24:5.1f})", flush=True)

    ood_isim = ["Tolga", "Pınar", "Serkan", "Ece", "Barış", "Yeliz", "Hakan", "Melis", "Onur", "Seda"]
    d_s5 = 0
    for qi in range(20):
        p5 = rng7.sample(ood_isim, 5)
        cm = [f"{p5[i]}, {p5[i+1]}'den daha kısadır." for i in range(4)]
        rng7.shuffle(cm)
        ek = (qi % 2 == 0)
        soru = " ".join(cm) + f" Bu beş kişi arasında {'en kısa' if ek else 'en uzun'} kimdir?"
        hedef = p5[0] if ek else p5[4]
        aday = list(p5); rng7.shuffle(aday)
        bi, _ = qwen_aday_puanla(M, tok, soru, "", aday, dev, parca=5)
        if aday[bi] == hedef: d_s5 += 1
    rapor["t4_ood_siralama_5k"] = {"dogru": d_s5, "toplam": 20, "oran": round(d_s5 / 20, 4)}
    print(f"  Qwen3B OOD Sıralama 5-kişi: {d_s5}/20 (%{100*d_s5/20:5.1f})", flush=True)

    # 5) Kıyas & Mantık (16 soru):
    from muhakeme_150m_test import test_kiyas_ve_mantik
    kiyas_q = [
        ("Tüm kuşlar uçar. Kartal bir kuştur. Buna göre kartal uçar mı?", "Evet"),
        ("Tüm memeliler sıcakkanlıdır. Balina bir memelidir. Balina sıcakkanlı mıdır?", "Evet"),
        ("Hiçbir balık uçamaz. Hamsi bir balıktır. Hamsi uçabilir mi?", "Hayır"),
        ("Hiçbir taş canlı değildir. Granit bir taştır. Granit canlı mıdır?", "Hayır"),
        ("Yağmur yağarsa sokak ıslanır. Bugün yağmur yağdı. Sokak ıslandı mı?", "Evet"),
        ("Yağmur yağarsa sokak ıslanır. Sokak kuru (ıslanmadı). Yağmur yağdı mı?", "Hayır"),
        ("Elektrik kesilirse lamba söner. Elektrik kesildi. Lamba söner mi?", "Evet"),
        ("Elektrik kesilirse lamba söner. Lamba hâlâ yanıyor. Elektrik kesildi mi?", "Hayır"),
        ("Tüm çift sayılar 2'ye bölünür. 14 bir çift sayıdır. 14 sayısı 2'ye bölünür mü?", "Evet"),
        ("Hiçbir asal sayı 1'den küçük değildir. 7 bir asal sayıdır. 7 sayısı 1'den küçük müdür?", "Hayır"),
        ("Eğer güneş açarsa pikniğe gideriz. Güneş açtı. Pikniğe gider miyiz?", "Evet"),
        ("Sadece bilet alanlar konsere girebilir. Ahmet bilet almadı. Ahmet konsere girebilir mi?", "Hayır"),
        ("Tüm üçgenlerin üç kenarı vardır. Bu şekil bir üçgendir. Bu şeklin dört kenarı var mıdır?", "Hayır"),
        ("Ali ya Ankara'da ya İzmir'dedir. Ali Ankara'da değildir. Ali İzmir'de midir?", "Evet"),
        ("Bir kutuda yalnızca kırmızı elmalar vardır. Kutudan rastgele bir meyve seçildi. Bu meyve yeşil elma olabilir mi?", "Hayır"),
        ("Her hafta yedi gündür. İki hafta on dört gün müdür?", "Evet"),
    ]
    d_k = 0
    for s, h in kiyas_q:
        bi, _ = qwen_aday_puanla(M, tok, s, "", ["Evet", "Hayır"], dev, parca=2)
        if ["Evet", "Hayır"][bi] == h: d_k += 1
    rapor["t5_kiyas"] = {"dogru": d_k, "toplam": len(kiyas_q), "oran": round(d_k / len(kiyas_q), 4)}
    print(f"  Qwen3B Kıyas/Mantık: {d_k}/{len(kiyas_q)} (%{100*d_k/len(kiyas_q):5.1f})", flush=True)

    # 6) Aritmetik (2-adım elma + OOD 4-adım tren):
    rng9 = random.Random(9001)
    d_a2 = 0
    for _ in range(20):
        a, b = rng9.randint(4, 15), rng9.randint(2, 9)
        c = rng9.randint(1, min(a + b - 1, 8))
        ans = a + b - c
        soru = f"Bir sepette {a} elma vardı. Sepete {b} elma daha eklendi, sonra {c} elma yenildi. Sepette kaç elma kaldı?"
        hedef = str(ans)
        aday = sorted(list({hedef, str(ans + 1), str(max(1, ans - 1)), str(ans + 2), str(a + b)}))[:4]
        if hedef not in aday: aday[0] = hedef
        rng9.shuffle(aday)
        bi, _ = qwen_aday_puanla(M, tok, soru, "", aday, dev, parca=4)
        if aday[bi] == hedef: d_a2 += 1
    rapor["t6_aritmetik_2a"] = {"dogru": d_a2, "toplam": 20, "oran": round(d_a2 / 20, 4)}
    print(f"  Qwen3B Aritmetik 2-adım: {d_a2}/20 (%{100*d_a2/20:5.1f})", flush=True)

    d_a4 = 0
    for _ in range(20):
        a, b, c, d = rng7.randint(10, 25), rng7.randint(3, 12), rng7.randint(2, 10), rng7.randint(1, 8)
        e = rng7.randint(1, min(a + b - c + d - 1, 9))
        ans = a + b - c + d - e
        soru = f"Bir trende {a} yolcu vardı. İlk durakta {b} yolcu bindi ve {c} yolcu indi. İkinci durakta {d} yolcu bindi ve {e} yolcu indi. Trende kaç yolcu kaldı?"
        hedef = str(ans)
        aday = sorted(list({hedef, str(ans + 1), str(max(1, ans - 1)), str(ans + 2), str(ans - 2 if ans > 2 else ans + 3)}))[:4]
        if hedef not in aday: aday[0] = hedef
        rng7.shuffle(aday)
        bi, _ = qwen_aday_puanla(M, tok, soru, "", aday, dev, parca=4)
        if aday[bi] == hedef: d_a4 += 1
    rapor["t6_ood_aritmetik_4a"] = {"dogru": d_a4, "toplam": 20, "oran": round(d_a4 / 20, 4)}
    print(f"  Qwen3B OOD Aritmetik 4-adım: {d_a4}/20 (%{100*d_a4/20:5.1f})", flush=True)

    rapor["sure_sn"] = round(time.time() - t0, 1)
    jp = os.path.join(CINAR_DIR, "kos", "muhakeme_qwen25_3b_rapor.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(rapor, f, indent=2, ensure_ascii=False)
    print(f"\nQWEN2.5-3B TAMAMLANDI ({rapor['sure_sn']}s) -> {jp}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cihaz", default="xpu")
    p.add_argument("--duman", action="store_true")
    a = p.parse_args()
    if a.duman:
        M, tok, _ = qwen_yukle(QWEN_DIR, dev="cpu")
        ans = qwen_uret(M, tok, "Türkiye'nin başkenti neresidir?", "cpu", max_yeni=10)
        print("QWEN 3B CPU DUMAN OK ->", repr(ans), flush=True)
        assert "Ankara" in ans
    else:
        tam_sinav(cihaz=a.cihaz)
