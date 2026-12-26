r"""P5 — Kontrollü cebirsel eylemler (H-P5).

V5-B `CinarRoutedAlgebraicModel`den TEK yapısal fark: genel çapraz-alan MLP uzmanı (Uzman 3) KALDIRILDI. Çapraz-alan token'ı,
HEDEF dilimin kendi grup eylemiyle (SO(16) / SO(8) Householder çifti, (S^1)^4 dönüşü) uygulanır; eylemin parametreleri
token gömmesi + DİĞER dilimlerden öğrenilen kontrol okumasının fonksiyonudur (kontrollü kapı: kontrol ≠ hedef):
    x'_e = x_t + g_e(x_t) · C_e(S_{-e}),   S_e ← Expert_e(S_e; x'_e)
Böylece hedef eylem hedef durumdan bağımsızdır (öteleme/dönme eşdeğişimi) -> eğitimde görülmemiş (kontrol, hedef) bileşimlerine
genelleme beklenir. g_e için L1 cezası (yalnız gerektiğinde kontrol kullan; en kısa tanım önseli).
`ctrl="self"` ablasyonu: kontrol tüm durumdan (hedef dahil) okunur; `ctrl="none"`: kontrol yok.
Uzmanlar ve okuma V5-B'den değiştirilmeden içe aktarılır. Görev kimliği / oracle yönlendirme YOK.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.v5.v5b_routing.compositional_tasks import NUM_CLASSES, VOCAB_SIZE
from research.v5.v5b_routing.models import ModularCircleExpert, OrthogonalExpert

SL = ((0, 16), (16, 24), (24, 32))     # perm, geom, arith dilimleri (V5-B ile aynı 32 float = 128 B)


class CinarControlledAlgebra(nn.Module):
    def __init__(self, d: int = 64, mode: str = "dense_soft", ctrl: str = "others", d_c: int = 32):
        super().__init__()
        assert mode in ("dense_soft", "sparse_topk") and ctrl in ("others", "self", "none")
        self.mode, self.ctrl, self.d = mode, ctrl, d
        self.d_state = 32
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d, padding_idx=0)
        self.router = nn.Sequential(nn.Linear(d, 48), nn.SiLU(), nn.Linear(48, 3))
        self.experts = nn.ModuleList([OrthogonalExpert(d, 16), OrthogonalExpert(d, 8), ModularCircleExpert(d, n_circles=4)])
        d_in = [32 if ctrl == "self" else 32 - (b - a) for a, b in SL]
        self.ctrl_net = nn.ModuleList([nn.Sequential(nn.Linear(di, d_c), nn.SiLU(), nn.Linear(d_c, d)) for di in d_in])
        self.ctrl_gate = nn.ModuleList([nn.Linear(d, 1) for _ in range(3)])
        for g in self.ctrl_gate:
            nn.init.constant_(g.bias, -2.0)
        self.init_state_p = nn.Parameter(torch.randn(1, 32) * 0.1)
        with torch.no_grad():
            self.init_state_p[:, :16] = F.normalize(self.init_state_p[:, :16], dim=-1)
            self.init_state_p[:, 16:24] = F.normalize(self.init_state_p[:, 16:24], dim=-1)
            z = torch.zeros(1, 4, 2)
            z[..., 0] = 1.0
            self.init_state_p[:, 24:32] = z.view(1, 8)
        self.readout = nn.Sequential(nn.Linear(32 + d, 96), nn.SiLU(), nn.Linear(96, NUM_CLASSES))

    def state_bytes(self) -> int:
        return 32 * 4

    def _apply(self, e: int, S: torch.Tensor, x: torch.Tensor):
        a, b = SL[e]
        if self.ctrl == "none":
            xe, g = x, x.new_zeros(x.shape[0], 1)
        else:
            src = S if self.ctrl == "self" else torch.cat([S[:, :a], S[:, b:]], dim=-1)
            g = torch.sigmoid(self.ctrl_gate[e](x))
            xe = x + g * self.ctrl_net[e](src)
        se = self.experts[e](S[:, a:b], xe)
        return torch.cat([S[:, :a], se, S[:, b:]], dim=-1), g

    def forward(self, batch: Dict[str, torch.Tensor], ablate_expert: Optional[int] = None, return_routes: bool = False,
                return_state: bool = False) -> Dict[str, torch.Tensor]:
        toks = batch["tokens"]
        B, T = toks.shape
        dev = toks.device
        x_all = self.tok_emb(toks)
        S = self.init_state_p.expand(B, -1).clone()
        r_probs = F.softmax(self.router(x_all), dim=-1)
        route_ids = r_probs.argmax(-1)
        no_mut = ((toks == 0) | (toks >= 18)).unsqueeze(-1)
        calls = 0
        g_sum = torch.zeros((), device=dev)
        for t in range(T):
            xt = x_all[:, t]
            pt = r_probs[:, t]
            if self.mode == "sparse_topk" and not self.training:
                S_new = S.clone()
                rt = route_ids[:, t].cpu()
                for e in range(3):
                    if ablate_expert == e:
                        continue
                    idx_cpu = (rt == e).nonzero(as_tuple=False).squeeze(-1)
                    if idx_cpu.numel() > 0:
                        idx = idx_cpu.to(dev)
                        calls += int(idx.numel())
                        y, _ = self._apply(e, S.index_select(0, idx), xt.index_select(0, idx))
                        S_new.index_copy_(0, idx, y)
            else:
                if self.mode == "sparse_topk":
                    hard = F.one_hot(route_ids[:, t], 3).float()
                    w = hard - pt.detach() + pt
                else:
                    w = pt
                S_new = torch.zeros_like(S)
                for e in range(3):
                    if ablate_expert == e:
                        S_e = S
                    else:
                        S_e, g = self._apply(e, S, xt)
                        g_sum = g_sum + (w[:, e:e + 1] * g * (~no_mut[:, t]).float()).sum()
                        calls += B
                    S_new = S_new + w[:, e:e + 1] * S_e
            S = torch.where(no_mut[:, t], S, S_new)
        q_emb = x_all.gather(1, batch["lens"].view(B, 1, 1).expand(B, 1, x_all.shape[-1])).squeeze(1)
        logits = self.readout(torch.cat([S, q_emb], dim=-1))
        valid = (~no_mut.squeeze(-1)).float()
        nv = valid.sum().clamp_min(1.0)
        mean_p = (r_probs * valid.unsqueeze(-1)).sum((0, 1)) / nv
        load_bal = ((mean_p - 1.0 / 3.0) ** 2).sum() * 3.0
        tok_ent = (-(r_probs * r_probs.clamp_min(1e-7).log()).sum(-1) * valid).sum() / nv
        gate_mean = g_sum / nv
        out = {"logits": logits, "aux_loss": 0.5 * load_bal + 0.05 * tok_ent, "gate_mean": gate_mean,
               "expert_calls_per_tok": calls / max(1, B * T)}
        if return_routes:
            out["route_ids"] = route_ids
        if return_state:
            out["state"] = S
        return out
