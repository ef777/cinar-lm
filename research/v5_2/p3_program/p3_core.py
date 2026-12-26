r"""P3a ProgramCore: V5.2b çekirdeği (donmuş) + program belleği + simpleks program sayacı + çerçeve adresleri (öğrenilen: W_pc).

Adım matematiği `StatefulCore.run` ile birebir aynıdır (aynı parametreler); fark: paket her iç adımda program belleğinden PC ile getirilir
ve PC öğrenilmiş bir otomatonla ilerler ya da tepe çerçevenin adresine geri atlar.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.v5_2.v52_model import NOP, NUM_BITS, NUM_OPS, R_MAX, BackEnd
from research.v5.v5a_execution.oracle import OP2ID

FIELDS = ("op", "dst", "src1", "src2", "imm", "loop")


def load_core(path: str, flags: Optional[Dict] = None, stack_cap: int = 12):
    core = BackEnd("bridge").core
    if path:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        core.load_state_dict(ck["state_dict"])
        ar = ck.get("args", {})
        flags = flags or {"product_exec": bool(ar.get("product_exec", 0)), "local_frames": bool(ar.get("local_frames", 0))}
    for k, v in (flags or {}).items():
        setattr(core, k, bool(v))
    core.cf_stack.stack_cap = stack_cap
    core.snap = False
    for p in core.parameters():
        p.requires_grad_(False)
    return core.eval()


def program_memory(progs, N: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Oracle paketleri (çağrı kuralı: kullanılmayan alan 0) -> bellek (B, N+1, ...); son yuva DUR (boş)."""
    from research.v5_2.train_core_v52 import _CTRL_DST0, _CTRL_SRC0, _USES_DST, _USES_IMM, _USES_S1, _USES_S2
    B = len(progs)
    S = N + 1
    P = {"op": torch.zeros(B, S, NUM_OPS), "dst": torch.zeros(B, S, R_MAX), "src1": torch.zeros(B, S, R_MAX),
         "src2": torch.zeros(B, S, R_MAX), "imm": torch.zeros(B, S, NUM_BITS, 2), "loop": torch.zeros(B, S, 2)}
    valid = torch.zeros(B, S)
    for i, pr in enumerate(progs):
        assert len(pr.instrs) <= N, (len(pr.instrs), N)
        for k in range(S):
            if k < len(pr.instrs):
                ins = pr.instrs[k]
                o = ins.op
                P["op"][i, k, o] = 1
                P["dst"][i, k, ins.dst if (o in _USES_DST or o in _CTRL_DST0) else 0] = 1
                P["src1"][i, k, ins.src1 if (o in _USES_S1 or o in _CTRL_SRC0) else 0] = 1
                P["src2"][i, k, ins.src2 if (o in _USES_S2 or o in _CTRL_SRC0) else 0] = 1
                im = ins.imm if o in _USES_IMM else 0
                for j in range(NUM_BITS):
                    P["imm"][i, k, j, (im >> j) & 1] = 1
                P["loop"][i, k, int(ins.loop)] = 1
                valid[i, k] = 1
            else:                                   # boş yuva(lar) + DUR: NOP paketi
                P["op"][i, k, NOP] = 1
                P["dst"][i, k, 0] = P["src1"][i, k, 0] = P["src2"][i, k, 0] = 1
                P["imm"][i, k, :, 0] = 1
                P["loop"][i, k, 0] = 1
    return P, valid


class ProgramCore(nn.Module):
    def __init__(self, core, N: int = 48, seed: int = 0, w_pc_init: Optional[torch.Tensor] = None, pc_gamma: float = 2.0,
                 param: str = "walsh"):
        super().__init__()
        self.core = core
        self.N = N
        self.pc_gamma = float(pc_gamma)
        g = torch.Generator().manual_seed(9_100 + seed)
        self.param = param
        if param == "table":                         # iterasyon 1: (işlem x bağlam) tablosu
            self.W_pc = nn.Parameter(torch.randn(NUM_OPS, 2, 4, generator=g) * 0.1 if w_pc_init is None else w_pc_init.clone())
        else:                                        # iterasyon 2 (Ek 2): çok-doğrusal (Walsh) açılım; etkileşimler sıfırdan
            self.W_pc = nn.Parameter(torch.cat([torch.randn(NUM_OPS, 2, 1, generator=g) * 0.1, torch.zeros(NUM_OPS, 2, 3)], -1)
                                     if w_pc_init is None else w_pc_init.clone())
        self.it_pc = None                            # eğitimde tavlanan PC sıcaklığı; None -> çekirdek inv_t
        S = N + 1
        sh = torch.zeros(S, S)
        for k in range(S - 1):
            sh[k, k + 1] = 1.0
        sh[S - 1, S - 1] = 1.0                      # DUR soğurucu
        self.register_buffer("shift", sh, persistent=False)

    def state_bytes(self) -> Dict[str, int]:
        K = self.core.cf_stack.stack_cap
        S = self.N + 1
        return {"regs": R_MAX * NUM_BITS * 2 * 4, "cf": K * 4 * 4, "frame_addr": K * S * 4, "frame_loop": K * 2 * 4, "pc": S * 4}

    def forward(self, Mem: Dict[str, torch.Tensor], valid: torch.Tensor, steps: int, jump: bool = True,
                record: bool = False, hard_pc: bool = False, force_pc: Optional[torch.Tensor] = None,
                force_mask: Optional[torch.Tensor] = None, halt_every: int = 0, halt_tol: float = 1e-3):
        """force_pc (B,steps) / force_mask: YALNIZ eğitim — öğretmen zorlaması (getirme oracle PC'sinden)."""
        """Döner: son yazmaç bitleri M (B,R,6,2), PC izi (B,steps,S) [record], son durum sözlüğü."""
        c = self.core
        it = c.inv_t
        nc, nm = c.n_carry, c.n_cmp
        B, S = valid.shape
        dev = valid.device
        K = c.cf_stack.stack_cap
        M = torch.zeros(B, R_MAX, NUM_BITS, 2, device=dev)
        M[..., 0] = 1.0
        cf = c.cf_stack.init_state(B, dev).float()
        fa = torch.zeros(B, K, S, device=dev)
        fl = torch.zeros(B, K, 2, device=dev)
        fl[..., 0] = 1.0
        p = torch.zeros(B, S, device=dev)
        p[:, 0] = 1.0
        root = torch.zeros(B, 1, 4, device=dev)
        root[:, :, 0] = 1.0
        root_a = torch.zeros(B, 1, S, device=dev)
        root_l = torch.zeros(B, 1, 2, device=dev)
        root_l[..., 0] = 1.0
        act_slot = (1.0 - Mem["op"][..., NOP]) * valid
        pcs, dbg, pcs_raw = [], [], []
        for _s in range(steps):
            if force_pc is not None:
                fm = force_mask[:, _s:_s + 1]
                p = fm * F.one_hot(force_pc[:, _s], S).float() + (1.0 - fm) * p
            pv = p.unsqueeze(1)                                                     # (B,1,S)
            p_op = torch.bmm(pv, Mem["op"]).squeeze(1)
            p_dst = torch.bmm(pv, Mem["dst"]).squeeze(1)
            p_s1 = torch.bmm(pv, Mem["src1"]).squeeze(1)
            p_s2 = torch.bmm(pv, Mem["src2"]).squeeze(1)
            p_im = torch.bmm(pv, Mem["imm"].reshape(B, S, -1)).view(B, NUM_BITS, 2)
            p_lp = torch.bmm(pv, Mem["loop"]).squeeze(1)
            a_t = torch.bmm(pv, act_slot.unsqueeze(-1)).view(B, 1, 1)
            W_f = torch.matmul(p_op, c.W_fwd.reshape(NUM_OPS, -1)).view(B, 2 + nc, 4 * nc)
            W_c = torch.matmul(p_op, c.W_cmp.reshape(NUM_OPS, -1)).view(B, nm, 4 * nm)
            sel = torch.sigmoid(it * torch.matmul(p_op, c.sel_imm))
            wg = torch.sigmoid(it * torch.matmul(p_op, c.write_logits))
            W_act = torch.matmul(p_op, c.cf_stack.W_act.reshape(NUM_OPS, -1)).view(B, 4, 4)
            W_push = torch.matmul(p_op, c.cf_stack.W_push.reshape(NUM_OPS, -1)).view(B, 4, nm * 4)
            W_upd = torch.matmul(p_op, c.cf_stack.W_upd.reshape(NUM_OPS, -1)).view(B, 4, 4)
            Rr = M.shape[1]
            M_flat = M.reshape(B, Rr, NUM_BITS * 2)
            a_b = torch.bmm(p_s1.unsqueeze(1), M_flat).view(B, NUM_BITS, 2)
            b_b = torch.bmm(p_s2.unsqueeze(1), M_flat).view(B, NUM_BITS, 2)
            old_dst = torch.bmm(p_dst.unsqueeze(1), M_flat).view(B, NUM_BITS, 2)
            cmp_s = torch.zeros(B, nm, device=dev)
            cmp_s[:, 0] = 1.0
            for k in range(NUM_BITS):
                q_k = (a_b[:, k, :, None, None] * b_b[:, k, None, :, None] * cmp_s[:, None, None, :]).reshape(B, 4 * nm, 1)
                cmp_s = F.softmax(it * torch.bmm(W_c, q_k).squeeze(-1), dim=-1)
            top = cf[:, 0, :]
            if getattr(c, "product_exec", False):
                exec_g = torch.sigmoid(it * c.cf_stack.exec_head(cf)).prod(dim=1)
            else:
                exec_g = torch.sigmoid(it * c.cf_stack.exec_head(top))
            # --- PC eylemi (öğrenilen): bağlam = [exec, 1-exec] ⊗ [loop_top, 1-loop_top]; adım ÖNCESİ durumdan
            e1 = exec_g.view(B, 1)
            l1 = fl[:, 0, 1:2]
            if self.param == "table":
                ctx_pc = torch.cat([e1 * l1, e1 * (1 - l1), (1 - e1) * l1, (1 - e1) * (1 - l1)], dim=-1)   # (B,4) tek-sıcak bağlam
            else:
                ctx_pc = torch.cat([torch.ones_like(e1), e1, l1, e1 * l1], dim=-1)                          # (B,4) [1, e, l, e·l]
            W_pc = torch.matmul(p_op, self.W_pc.reshape(NUM_OPS, -1)).view(B, 2, 4)
            itp = it if self.it_pc is None else self.it_pc
            pi = F.softmax(itp * torch.bmm(W_pc, ctx_pc.unsqueeze(-1)).squeeze(-1), dim=-1)           # (B,2): ilerle, atla
            if not jump:
                pi = torch.cat([torch.ones_like(pi[:, :1]), torch.zeros_like(pi[:, 1:])], -1)
            p_next = pi[:, 0:1] * (p @ self.shift) + pi[:, 1:2] * fa[:, 0, :]
            a1 = a_t.view(B, 1)
            p_new = a1 * p_next + (1.0 - a1) * (p @ self.shift)
            # --- yığın (V5.2b çekirdeği ile aynı) + çerçeve adres/döngü biti
            ctx = root[:, 0, :] if getattr(c, "local_frames", False) else top
            ct = (cmp_s[:, :, None] * ctx[:, None, :]).reshape(B, -1, 1)
            act_p = F.softmax(it * torch.bmm(W_act, ctx.unsqueeze(-1)).squeeze(-1), dim=-1)
            vp = F.softmax(it * torch.bmm(W_push, ct).squeeze(-1), dim=-1).unsqueeze(1)
            vu = F.softmax(it * torch.bmm(W_upd, top.unsqueeze(-1)).squeeze(-1), dim=-1).unsqueeze(1)
            w0, w1, w2, w3 = (act_p[:, i].view(B, 1, 1) for i in range(4))
            cf_new = w0 * cf + w1 * torch.cat([vp, cf[:, :-1]], 1) + w2 * torch.cat([cf[:, 1:], root], 1) + w3 * torch.cat([vu, cf[:, 1:]], 1)
            fa_new = w0 * fa + w1 * torch.cat([p.unsqueeze(1), fa[:, :-1]], 1) + w2 * torch.cat([fa[:, 1:], root_a], 1) + w3 * fa
            fl_new = w0 * fl + w1 * torch.cat([p_lp.unsqueeze(1), fl[:, :-1]], 1) + w2 * torch.cat([fl[:, 1:], root_l], 1) + w3 * fl
            cf = a_t * cf_new + (1.0 - a_t) * cf
            fa = a_t * fa_new + (1.0 - a_t) * fa
            fl = a_t * fl_new + (1.0 - a_t) * fl
            # --- ALU (V5.2b çekirdeği ile aynı)
            al = sel.unsqueeze(-1)
            rhs_b = (1.0 - al) * b_b + al * p_im
            c_s = torch.zeros(B, nc, device=dev)
            c_s[:, 0] = 1.0
            bits = []
            for k in range(NUM_BITS):
                u_k = (a_b[:, k, :, None, None] * rhs_b[:, k, None, :, None] * c_s[:, None, None, :]).reshape(B, 4 * nc, 1)
                raw = torch.bmm(W_f, u_k).squeeze(-1)
                bits.append(F.softmax(it * raw[:, :2], dim=-1))
                c_s = F.softmax(it * raw[:, 2:], dim=-1)
            new_bits = torch.stack(bits, dim=1)
            w_d = (exec_g * wg[:, 0:1]).unsqueeze(-1) * a_t
            w_s = (exec_g * wg[:, 1:2]).unsqueeze(-1) * a_t
            g_dst = p_dst.view(B, Rr, 1, 1) * w_d.unsqueeze(1)
            g_s1 = p_s1.view(B, Rr, 1, 1) * w_s.unsqueeze(1)
            same = (p_dst * p_s1).sum(-1).view(B, 1, 1, 1)
            g_s1 = g_s1 * (1.0 - same)
            M = (1.0 - g_dst) * M + g_dst * new_bits.unsqueeze(1)
            M = (1.0 - g_s1) * M + g_s1 * old_dst.unsqueeze(1)
            if record:
                pcs_raw.append(p_new)                    # normalleştirme ÖNCESİ (kayıp: boş hedefe atlama kütle kaybettirir)
            if self.pc_gamma != 1.0:
                # yapısal önsel: PC yeniden normalleştirme + üstel keskinleştirme (simpleks üzerinde softmax(γ·log p) ile aynı)
                p_new = p_new.clamp_min(1e-12) ** self.pc_gamma
                p_new = p_new / p_new.sum(-1, keepdim=True)
            p = p_new
            if halt_every and (_s + 1) % halt_every == 0 and not record:
                # uyarlamalı hesap: tüm programların PC kütlesi program dışındaysa (DUR/boş yuvalar) erken bitir
                if float(((p * act_slot).sum(-1)).max()) < halt_tol:
                    break
            if hard_pc:
                p = F.one_hot(p.argmax(-1), S).float()
            if record:
                pcs.append(p)
                dbg.append(torch.cat([e1, l1, pi, a1], -1))
        out = {"M": M, "p": p, "cf": cf, "steps_run": _s + 1 if steps > 0 else 0}
        if record:
            out["pcs"] = torch.stack(pcs, 1)
            out["pcs_raw"] = torch.stack(pcs_raw, 1)
            out["dbg"] = torch.stack(dbg, 1)           # [exec, loop_top, pi_ilerle, pi_atla, act]
        return out


def values(M: torch.Tensor) -> torch.Tensor:
    return (M.argmax(-1) * (2 ** torch.arange(NUM_BITS, device=M.device))).sum(-1)       # (B,R)
