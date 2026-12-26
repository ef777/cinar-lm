r"""P6 modelleri. Adım hücresi V5-C `InputAnchoredGraphStep` (DEĞİŞTİRİLMEDEN içe aktarılır; girdi-çapalı, paylaşılan ağırlık).

* `reach` (ana): düğüm-düzeyi "ulaşıldı" başı r_i(t) = σ(w·h_i(t)); TAM mesafe = r_dst'nin 0,5'i ilk geçtiği adım sayısı
  (yapısal önsel: çıktı = yineleme sayacı; sınıf başı YOK, bu yüzden görülmemiş mesafeler kapalı değil).
  Öğrenilen doğrulayıcı v(h) (çizge-düzeyi): kendi durumunun tutarlı olup olmadığını tahmin eder -> çıkarımda yeniden hesaplama kararı.
* `class` (kontrol): aynı hücre + V5-C tarzı dst sınıf başı (0..16 + erişilemez); sabit-nokta durması.
Çıkarımda oracle YOK: durma, cevap ve yeniden hesaplama kararı yalnız modelin kendi durumundan.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from research.v5.v5c_adaptive.models import InputAnchoredGraphStep
from research.v5.v5c_adaptive.tasks import NODE_FEAT_DIM

N_CLASS = 18          # 0..16 + erişilemez (17)


class ReachReasoner(nn.Module):
    def __init__(self, d: int = 64, readout: str = "reach"):
        super().__init__()
        assert readout in ("reach", "class")
        self.d, self.readout = d, readout
        self.in_proj = nn.Sequential(nn.Linear(NODE_FEAT_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.step_cell = InputAnchoredGraphStep(d)
        self.reach_head = nn.Linear(d, 1)
        self.class_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, N_CLASS))
        self.verifier = nn.Sequential(nn.Linear(3 * d + 5, 64), nn.SiLU(), nn.Linear(64, 1))

    def init(self, b: Dict[str, torch.Tensor]):
        x0 = self.in_proj(b["node_x"]) * b["node_mask"].unsqueeze(-1).float()
        return x0, x0

    def step(self, h, x0, b):
        return self.step_cell(h, x0, b["adj"], b["node_mask"])

    def reach_logit(self, h):
        return self.reach_head(h).squeeze(-1)

    def class_logits(self, h, b):
        B = h.shape[0]
        q = h.gather(1, b["query_idx"].view(B, 1, 1).expand(B, 1, self.d)).squeeze(1)
        m = b["node_mask"].unsqueeze(-1).float()
        g = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        return self.class_head(torch.cat([q, g], -1))

    def verify_logit(self, h, b, prev_h: Optional[torch.Tensor] = None, traj: Optional[torch.Tensor] = None):
        """traj (B,2): modelin KENDİ yörüngesinden istatistikler — [1→0 bayrak geçişi oranı (BFS'te monoton olmalı),
        dst bayrağının değişim sayısı]. Oracle değil."""
        B = h.shape[0]
        m = b["node_mask"].unsqueeze(-1).float()
        g = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        q = h.gather(1, b["query_idx"].view(B, 1, 1).expand(B, 1, self.d)).squeeze(1)
        src_w = b["node_x"][..., 1:2]
        s = (h * src_w).sum(1)
        r = torch.sigmoid(self.reach_logit(h)) * b["node_mask"].float()
        frac = r.sum(1, keepdim=True) / b["node_mask"].float().sum(1, keepdim=True)
        ent = -(r.clamp(1e-6, 1 - 1e-6) * r.clamp(1e-6, 1 - 1e-6).log()).sum(1, keepdim=True) / b["node_mask"].float().sum(1, keepdim=True)
        dl = torch.zeros_like(frac) if prev_h is None else ((h - prev_h).norm(dim=-1).sum(1, keepdim=True)
                                                            / (h.norm(dim=-1).sum(1, keepdim=True) + 1e-6))
        if traj is None:
            traj = torch.zeros(B, 2, device=h.device)
        return self.verifier(torch.cat([g, q, s, frac, ent, dl, traj], -1)).squeeze(-1)


def swap_inject(h: torch.Tensor, mask: torch.Tensor, frac: float, gen: torch.Generator) -> torch.Tensor:
    """Geçici hata: geçerli düğümlerin `frac` kadarının gizli durumlarını kendi aralarında karıştırır (gerçekçi ama yanlış yerde)."""
    h = h.clone()
    B = h.shape[0]
    for i in range(B):
        idx = torch.nonzero(mask[i], as_tuple=False).flatten()
        k = max(2, int(round(frac * len(idx))))
        if len(idx) < 2:
            continue
        sel = idx[torch.randperm(len(idx), generator=gen)[:k]]
        perm = sel[torch.randperm(len(sel), generator=gen)]
        h[i, sel] = h[i, perm]
    return h
