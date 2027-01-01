r"""P8b Ek 1 — öğrenilen, SABİT BELLEKLİ sembol tablosu (ad -> yazmaç bağlama) ve ParserS.

Neden (P8b teşhisi, `REPORT_P8b.md` §3): ayrıştırıcı op/sabiti kusursuz buluyor, ama "hangi değişken" (dst %79, src1 %50, q %80 iid;
tanım 64 token penceresi dışındayken %20–36) bağlamasında çöküyor. Ayrıca ekintok aynı adı bağlama göre farklı token yapıyor
(' s', ', s', '(s', ' s.'), öğrenilen bir anahtar görülmemiş adlara (p–s) genellenemez.

Mekanizma (her şey öğrenilir, TEK yapısal önsel ad kimliği):
  * AD KİMLİĞİ ÖNSELİ (sabit, öğrenilmez — açıkça belgelenir): token'ın alfabetik içeriği 1–2 harf ise (küçük harfe indirgenmiş) o
    dizgeye sabit rastgele birim vektör ℓ ∈ R^64; aksi halde 0. Rakam bölme / Horner sayı okuyucu ile aynı türden bir GİRDİ KODLAMA
    önselidir; yürütücü değildir (ne zaman/nereye yazılacağı, hangi adın okunacağı öğrenilir).
  * YAZMA: p_t = σ(w_d·a_t) "bu token yeni bir değişken tanımlıyor". Öğrenilen ÖNEK-TOPLAM SAYACI (Poisson-binom dağılımı, yumuşak
    kaydırma monoidi) C_t ∈ Δ^{K}: yuva ağırlığı ω_t = p_t·C_{t−1}[:K]; S_j ← S_j + ω_{t,j}·ℓ_t; w_j ← w_j + ω_{t,j}.
  * OKUMA (alan f ∈ {dst, src1, q}): öğrenilen yerel işaretçi α^f (son W_ptr=16 token, içerik + göreli konum) → ad sorgusu
    n^f_t = Σ_s α^f_{t,s} ℓ_s; yuva skoru τ·n·(S_j/w_j) + log(w_j+ε) → p_tab ∈ Δ^K (yuva j = yazmaç r_j).
  * KARIŞIM: g^f_t = σ(G^f a_t); p^f = g·p_tab + (1−g)·softmax(eski başlık^f) → lg[f] = log p^f.
Durum (akış): C (K+1), S (K×64), w (K), son 15 token'ın a ve ℓ tamponu — L'den bağımsız, sabit.

P8b Ek 2 (`mode=2`, ön kayıt DESIGN_P8b_Ek2.md) — AD-BAĞIMSIZ OKUMA (Ek 1 doğrulama teşhisi: görülmemiş adlarda takas src1 %73,
uzun + yeni adlı programlarda COPY olaylarının %13'ü kaçıyor; ekintok adı bağlama göre '(a' / '(' 'k' / ', s' diye böldüğü için
göreli token konumu ada bağlı):
  * İŞARETÇİ ANAHTARI = AD SIRASI: α^f_{t,s} ∝ exp(q_f(a_t) · E[r(t,s)]) yalnız ad token'larında (ad değil → −5e3), r(t,s) = (s, t]
    aralığındaki ad token'ı sayısı ("kaçıncı en yakın ad"). Anahtar token'ın kimliğini/biçimini görmez; sorgu (op türü) LM'den gelir.
    E ∈ R^{W×dp} öğrenilir. Ek 1'in içerik anahtarı (pk) ve göreli-konum yanlılığı (rel) kullanılmaz.
  * AD GÖSTERGESİ GİRDİSİ: ayrıştırıcı gövdesine 1[token ad] · u (u ∈ R^d öğrenilir, 0'dan başlar) eklenir.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.v5_2.v52_model import R_MAX
from research.v5_2.v52p_model import ParserP

FIELDS = ("dst", "src1", "q")
NAME_DIM = 64


def build_name_table(tok, V: int = 64_064, max_len: int = 2, seed: int = 20261226, rule: int = 0
                     ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
    """token id -> ad indeksi (0 = ad değil) ve sabit ad vektörleri (N+1, 64), satır 0 = 0.
    rule 0 (P8b Ek 1–2, V6-0 Ek 5): alfabetik içeriği 1–2 harf olan her token ad.
    rule 1 (V6-0 Ek 7, serbest Türkçe): alfabetik içeriği TAM 1 harf, kesmeyle (' ’) başlamayan VE SÖZCÜK BAŞI olan token ad.
      Sözcük başı bağlama bağlıdır (PointerSymbolTable.name_index): token'ın ilk karakteri harf değil YA DA önceki token harf
      olmayan bir karakterle biter (dizi başı / özel token dahil). Neden: Türkçe hâl ekleri ayrı token olur ('e, 'yi, 'ya), kısa
      sözcükler (ve, et, da) 2 harflidir, sözcük içi tek harfli parçalar olur (küçül+t); rule 0 bunların hepsini ad sayar.
      Bu tabloda yalnız bağlamsız kısım (1 harf, kesmesiz) uygulanır; ad indeksleri ve vektörler rule 0 ile AYNI kalır."""
    name_id = torch.zeros(V, dtype=torch.long)
    names: Dict[str, int] = {}
    for t in range(V):
        try:
            s = tok.coz([t])
        except Exception:
            continue
        if any(c.isdigit() for c in s):
            continue
        al = "".join(c for c in s if c.isalpha()).lower()
        if 1 <= len(al) <= max_len:
            name_id[t] = names.setdefault(al, len(names) + 1)
            if rule == 1 and (len(al) != 1 or s.lstrip()[:1] in ("'", "\u2019")):
                name_id[t] = 0          # rule 1: maskelenir; ad indeksleri ve vektörler rule 0 ile AYNI kalır
    g = torch.Generator().manual_seed(seed)
    vec = torch.randn(len(names) + 1, NAME_DIM, generator=g)
    vec = vec / vec.norm(dim=-1, keepdim=True)
    vec[0] = 0.0
    return name_id, vec, names


def build_word_flags(tok, V: int = 64_064) -> Tuple[torch.Tensor, torch.Tensor]:
    """rule 1 sözcük başı bayrakları: starts[t] = ilk karakter harf değil; ends[t] = son karakter harf değil (çözülemeyen /
    özel token'lar için True: dizi başı SORU_TOK'tan sonra gelen token sözcük başıdır)."""
    starts = torch.zeros(V, dtype=torch.bool)
    ends = torch.ones(V, dtype=torch.bool)
    for t in range(V):
        try:
            s = tok.coz([t])
        except Exception:
            continue
        if s:
            starts[t] = not s[0].isalpha()
            ends[t] = not s[-1].isalpha()
    return starts, ends


class PointerSymbolTable(nn.Module):
    def __init__(self, d: int, name_id: torch.Tensor, name_vec: torch.Tensor, K: int = 6, W_ptr: int = 16, dp: int = 32, mode: int = 1,
                 word_flags: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        super().__init__()
        self.K, self.W, self.dp, self.mode, self.d = K, W_ptr, dp, mode, d
        self.register_buffer("name_id", name_id, persistent=False)
        self.register_buffer("name_vec", name_vec, persistent=False)
        self.ctx = word_flags is not None          # rule 1: bağlama bağlı sözcük başı koşulu
        if self.ctx:
            self.register_buffer("ws_start", word_flags[0], persistent=False)
            self.register_buffer("ws_end", word_flags[1], persistent=False)
        self.decl = nn.Linear(d, 1)
        self.pq = nn.Linear(d, dp * len(FIELDS))
        if mode == 1:
            self.pk = nn.Linear(d, dp)
            self.rel = nn.Parameter(torch.zeros(len(FIELDS), W_ptr))
            self.name_in = None
        else:      # Ek 2: ad-sırası anahtarı + ad göstergesi girdisi
            self.krank = nn.Parameter(torch.randn(W_ptr, dp) * 0.02)
            self.name_in = nn.Parameter(torch.zeros(d))
        self.gate = nn.Linear(d, len(FIELDS))
        self.log_tau = nn.Parameter(torch.tensor(math.log(8.0)))
        with torch.no_grad():
            self.decl.bias.fill_(-3.0)
            self.gate.bias.zero_()

    def init_state(self, B: int, device) -> Dict[str, torch.Tensor]:
        C = torch.zeros(B, self.K + 1, device=device)
        C[:, 0] = 1.0
        st = {"C": C, "S": torch.zeros(B, self.K, NAME_DIM, device=device), "w": torch.zeros(B, self.K, device=device),
              "a": torch.zeros(B, 0, self.d, device=device), "l": torch.zeros(B, 0, NAME_DIM, device=device)}
        if self.ctx:
            st["last_end"] = torch.ones(B, 1, dtype=torch.bool, device=device)   # dizi başı: sonraki token sözcük başı
        return st

    def name_index(self, ids: torch.Tensor, last_end: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(B,T) ad indeksi; rule 1'de sözcük başı olmayan token'lar 0. last_end (B,1): önceki parçanın son token'ı harf olmayan
        bir karakterle mi bitti (akış; None = dizi başı)."""
        nid = self.name_id.index_select(0, ids.reshape(-1)).view(ids.shape)
        if not self.ctx:
            return nid
        if last_end is None:
            last_end = torch.ones_like(ids[:, :1], dtype=torch.bool)
        en = torch.cat([last_end, self.ws_end.index_select(0, ids[:, :-1].reshape(-1)).view(ids.shape[0], -1)], dim=1)
        st = self.ws_start.index_select(0, ids.reshape(-1)).view(ids.shape)
        return nid * (st | en).long()

    def name_input(self, ids: torch.Tensor, last_end: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        """Ek 2: ayrıştırıcı gövdesine eklenen ad göstergesi (B,T,d); mode 1'de None."""
        if self.name_in is None:
            return None
        isn = (self.name_index(ids, last_end) > 0).float()
        return isn.unsqueeze(-1) * self.name_in

    def forward(self, a: torch.Tensor, ids: torch.Tensor, valid: torch.Tensor, state: Optional[Dict] = None):
        """a (B,T,d), ids (B,T). Döner: p_tab {f: (B,T,K)}, gate (B,T,F), decl_logit (B,T), yeni durum."""
        B, T, _ = a.shape
        with torch.autocast(a.device.type, enabled=False):
            a = a.float()
            st = state if state is not None else self.init_state(B, a.device)
            ell = self.name_vec.index_select(0, self.name_index(ids, st.get("last_end")).reshape(-1)).view(B, T, NAME_DIM)
            dlog = self.decl(a).squeeze(-1)
            p = torch.sigmoid(dlog) * valid.float()
            # önek-toplam sayacı (sıralı; yumuşak kaydırma)
            C = st["C"]
            om = []
            for t in range(T):
                pt = p[:, t:t + 1]
                om.append(pt * C[:, :self.K])
                C = (1.0 - pt) * C + pt * torch.cat([torch.zeros_like(C[:, :1]), C[:, :-2], C[:, -2:].sum(-1, keepdim=True)], dim=-1)
            omega = torch.stack(om, dim=1)                                             # (B,T,K)
            S = st["S"].unsqueeze(1) + torch.cumsum(omega.unsqueeze(-1) * ell.unsqueeze(2), dim=1)   # (B,T,K,64)
            w = st["w"].unsqueeze(1) + torch.cumsum(omega, dim=1)                       # (B,T,K)
            # yerel işaretçi (geçmiş tampon + bu parça)
            a_all = torch.cat([st["a"], a], dim=1)
            l_all = torch.cat([st["l"], ell], dim=1)
            P0 = st["a"].shape[1]
            Lk = a_all.shape[1]
            qf = self.pq(a).view(B, T, len(FIELDS), self.dp).permute(0, 2, 1, 3)       # (B,F,T,dp)
            ti = torch.arange(P0, P0 + T, device=a.device)[:, None]
            sj = torch.arange(Lk, device=a.device)[None, :]
            diff = ti - sj
            inband = (diff >= 0) & (diff < self.W)
            if self.mode == 1:
                kq = self.pk(a_all)                                                    # (B,Lk,dp)
                sc = (qf @ kq.unsqueeze(1).transpose(-1, -2)) / math.sqrt(self.dp)        # (B,F,T,Lk)
                relb = self.rel.index_select(1, diff.clamp(0, self.W - 1).reshape(-1)).view(len(FIELDS), T, Lk)  # XPU: fancy indexing yok
                sc = sc + relb.unsqueeze(0) + torch.where(inband, 0.0, -1e4)[None, None]
            else:
                isn = (l_all.abs().sum(-1) > 0).float()                                # (B,Lk) ad mı
                cs = torch.cumsum(isn, dim=1)
                rank = cs[:, P0:P0 + T].unsqueeze(-1) - cs.unsqueeze(1)                 # (B,T,Lk): (s,t] aralığındaki ad sayısı
                rk = rank.clamp(0, self.W - 1).long()
                qE = (qf @ self.krank.t()) / math.sqrt(self.dp)                         # (B,F,T,W)
                sc = qE.gather(-1, rk.unsqueeze(1).expand(B, len(FIELDS), T, Lk))       # (B,F,T,Lk)
                sc = sc + torch.where(inband, 0.0, -1e4)[None, None] + ((1.0 - isn) * -5e3)[:, None, None, :]
            alpha = sc.softmax(-1)
            nq = (alpha @ l_all.unsqueeze(1)).permute(0, 2, 1, 3)                       # (B,T,F,64)
            Sn = S / w.clamp_min(1e-4).unsqueeze(-1)
            tau = self.log_tau.exp()
            sl = tau * (nq @ Sn.transpose(-1, -2)) + torch.log(w + 1e-4).unsqueeze(2)      # (B,T,F,K)
            ptab = sl.softmax(-1)                                                      # (B,T,F,K)
            g = torch.sigmoid(self.gate(a))                                            # (B,T,F)
            keep = self.W - 1
            new = {"C": C, "S": S[:, -1], "w": w[:, -1], "a": a_all[:, -keep:] if keep > 0 else a_all[:, :0],
                   "l": l_all[:, -keep:] if keep > 0 else l_all[:, :0]}
            if self.ctx:
                new["last_end"] = self.ws_end.index_select(0, ids[:, -1]).view(B, 1)
        return {f: ptab[:, :, i] for i, f in enumerate(FIELDS)}, g, dlog, new


def mix_fields(lg: Dict[str, torch.Tensor], ptab: Dict[str, torch.Tensor], g: torch.Tensor, K: int) -> Dict[str, torch.Tensor]:
    out = dict(lg)
    for i, f in enumerate(FIELDS):
        ph = torch.softmax(lg[f].float(), dim=-1)
        pt = F.pad(ptab[f], (0, R_MAX - K))
        gi = g[..., i:i + 1]
        out[f] = torch.log(gi * pt + (1.0 - gi) * ph + 1e-8)
    return out


class ParserS(ParserP):
    """ParserP + öğrenilen sabit bellekli sembol tablosu. forward(feats, valid, ids) — ids yoksa ParserP gibi davranır."""

    def __init__(self, *args, name_id: torch.Tensor = None, name_vec: torch.Tensor = None, K: int = 6, mode: int = 1,
                 word_flags=None, **kw):
        super().__init__(*args, **kw)
        self.symtab = PointerSymbolTable(self.d, name_id, name_vec, K=K, mode=mode, word_flags=word_flags)

    def forward(self, feats, valid, ids: Optional[torch.Tensor] = None):
        a, lg = super().forward(feats, valid, extra=None if ids is None else self.symtab.name_input(ids))
        if ids is None:
            return a, lg
        ptab, g, dlog, _ = self.symtab(a, ids, valid)
        lg = mix_fields(lg, ptab, g, self.symtab.K)
        lg["decl"] = dlog
        return a, lg

    def init_stream(self, B: int, device, dtype=torch.float32) -> Dict:
        c = super().init_stream(B, device, dtype=dtype)
        c["symtab"] = self.symtab.init_state(B, device)
        return c

    def stream(self, feats, cache: Dict, ids: Optional[torch.Tensor] = None):
        a, lg = super().stream(feats, cache, extra=None if ids is None else
                               self.symtab.name_input(ids, cache["symtab"].get("last_end")))
        if ids is None:
            return a, lg
        valid = torch.ones(ids.shape, device=ids.device)
        ptab, g, dlog, cache["symtab"] = self.symtab(a, ids, valid, cache["symtab"])
        lg = mix_fields(lg, ptab, g, self.symtab.K)
        lg["decl"] = dlog
        return a, lg


_NAME_CACHE = {}


def get_name_table(rule: int = 0):
    if rule not in _NAME_CACHE:
        from research.v5.v5g_bridge.bridge import DigitTokenizer
        _NAME_CACHE[rule] = build_name_table(DigitTokenizer().tok, rule=rule)
    return _NAME_CACHE[rule]


def name_index_list(ids, rule: int = 0):
    """name_index'in CPU/liste karşılığı (veri süzme ve testler için): ids (dizi başı SORU_TOK dahil olabilir) -> ad indeksleri."""
    nid = get_name_table(rule)[0]
    out = [int(nid[t]) for t in ids]
    if rule == 1:
        st, en = get_word_flags()
        prev = [64_020] + list(ids[:-1])
        out = [v if (bool(st[t]) or bool(en[p])) else 0 for v, t, p in zip(out, ids, prev)]
    return out


def get_word_flags():
    if "wf" not in _NAME_CACHE:
        from research.v5.v5g_bridge.bridge import DigitTokenizer
        _NAME_CACHE["wf"] = build_word_flags(DigitTokenizer().tok)
    return _NAME_CACHE["wf"]


def make_parser_s(d_lm: int, n_feats: int, a: dict) -> ParserS:
    rule = int(a.get("name_rule", 0) or 0)
    nid, vec, _ = get_name_table(rule)
    return ParserS(d_lm=d_lm, n_feats=n_feats, d=a["d_a"], n=a["n_a"], name_id=nid, name_vec=vec, K=a.get("symtab_K", 6),
                   mode=int(a.get("symtab", 1) or 1), word_flags=get_word_flags() if rule == 1 else None)
