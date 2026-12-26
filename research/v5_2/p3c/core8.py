r"""P3c sinirsel bilgisayar (ISA-8): donmuş V5.2b çekirdeği 8 bit / 16 yazmaçta + program belleği + PC (P3a) + yeni parçalar.

Yeniden kullanılan (DONMUŞ, bit-konumundan bağımsız tablolar): ALU taşıma otomatı W_fwd, karşılaştırıcı W_cmp, imm seçici, yazma
kapıları, VE-monoidi çerçeve yığını. Genişlik 6 -> 8 bit ve yazmaç sayısı 8 -> 16 bu tabloları değiştirmez (aynı tarama daha uzun).

Yeni (açık yapısal önseller / öğrenilen parçalar):
  * İşaretli karşılaştırma: x ↦ x ⊕ 2^7 (ikiye-tümleyenden işaretsize sıra eşyapısı) karşılaştırıcı girişinde MSB'nin iki simpleks
    bileşenini takas eder (yapısal, parametresiz).
  * REM d,s1,m (Python %): MSB->LSB KALAN OTOMATI, ÖĞRENİLEN: ilk adım tablosu T0[m,b] (işaret biti, ağırlık −128) + geçiş T[m,(r,b)].
    m, imm'in alt 4 bitinin Kronecker çarpımıyla çözülür; kalan -> bitler sabit ikili tablo.
  * LOAD/STORE: adres = (imm + s1) DONMUŞ ADDI taşıma otomatıyla hesaplanır; alt 4 bit -> 16 yazmaç üzerinde Kronecker çarpımı
    (ikili kod çözücü, yapısal). LOAD yumuşak toplar, STORE yumuşak dağıtır.
  * Yeni işlemlerin (REM/LOAD/STORE) yığın ve PC satırları: yığın davranışı ADD satırından kopyalanır (yığın eylemi yok);
    W_pc (P3a) tüm işlemler için ISA-8 programlarında YENİDEN öğrenilir.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.v5_2.p3c import isa8 as I

B8 = I.BITS
R16 = I.R
NO = I.N_OPS
ADD, ADDI, REM, LOAD, STORE, IF_GT, IF_EQ = (I.OP[k] for k in ("ADD", "ADDI", "REM", "LOAD", "STORE", "IF_GT", "IF_EQ"))
S_REM = 8          # kalan durumları 0..7
N_M = 16           # m ∈ 0..15 (imm alt 4 bit)


def bits_table(n_val: int, n_bits: int) -> torch.Tensor:
    t = torch.zeros(n_val, n_bits, 2)
    for v in range(n_val):
        for k in range(n_bits):
            t[v, k, (v >> k) & 1] = 1.0
    return t


def kron_decode(bits: torch.Tensor, n: int) -> torch.Tensor:
    """bits (B, >=n, 2) LSB önce -> (B, 2^n) olasılık; p(v) = Π_k bits[k, v_k]."""
    p = bits[:, 0, :]
    for k in range(1, n):
        p = (p.unsqueeze(1) * bits[:, k, :].unsqueeze(2)).reshape(bits.shape[0], -1)   # yeni bit en anlamlı
    return p


class RemAutomaton(nn.Module):
    """Öğrenilen MSB->LSB kalan otomatı (rastgele başlatılır)."""

    def __init__(self, seed: int = 0, inv_t: float = 12.0):
        super().__init__()
        g = torch.Generator().manual_seed(31_000 + seed)
        self.T0 = nn.Parameter(torch.randn(N_M, 2, S_REM, generator=g) * 0.5)
        self.T = nn.Parameter(torch.randn(N_M, S_REM * 2, S_REM, generator=g) * 0.5)
        self.inv_t = inv_t
        self.register_buffer("out_bits", bits_table(S_REM, B8), persistent=False)

    def forward(self, x_bits: torch.Tensor, p_m: torch.Tensor, it: Optional[float] = None, all_steps: bool = False):
        """x_bits (B,8,2) LSB önce; p_m (B,16). Döner: kalan dağılımı (B,8) [all_steps: MSB'den itibaren her adım, (B,8,S)]."""
        it = self.inv_t if it is None else it
        B = x_bits.shape[0]
        T0 = torch.matmul(p_m, self.T0.reshape(N_M, -1)).view(B, 2, S_REM)
        T = torch.matmul(p_m, self.T.reshape(N_M, -1)).view(B, S_REM * 2, S_REM)
        rho = F.softmax(it * (x_bits[:, B8 - 1, :].unsqueeze(-1) * T0).sum(1), dim=-1)
        seq = [rho]
        for k in range(B8 - 2, -1, -1):
            u = (rho[:, :, None] * x_bits[:, k, None, :]).reshape(B, 1, S_REM * 2)
            rho = F.softmax(it * torch.bmm(u, T).squeeze(1), dim=-1)
            seq.append(rho)
        return torch.stack(seq, 1) if all_steps else rho


def _ext_rows(t: torch.Tensor, src_row: int, n_new: int) -> torch.Tensor:
    return torch.cat([t, t[src_row:src_row + 1].expand(n_new, *t.shape[1:])], 0)


class ProgramCore8(nn.Module):
    def __init__(self, core, N: int = 64, seed: int = 0, w_pc_init: Optional[torch.Tensor] = None, pc_gamma: float = 2.0,
                 rem: Optional[RemAutomaton] = None):
        super().__init__()
        self.core = core
        self.N = N
        self.pc_gamma = float(pc_gamma)
        n_new = NO - core.W_fwd.shape[0]
        assert n_new == 2, n_new
        # ISA-8 tabloları: 0..12 donmuş çekirdek; REM(8) yığın/yazma satırları ADD'den; LOAD/STORE adres = ADDI otomatı
        cs = core.cf_stack
        W_act = _ext_rows(cs.W_act.detach().clone(), ADD, n_new)
        W_push = _ext_rows(cs.W_push.detach().clone(), ADD, n_new)
        W_upd = _ext_rows(cs.W_upd.detach().clone(), ADD, n_new)
        for t in (W_act, W_push, W_upd):
            t[REM] = t[ADD]
        self.register_buffer("W_fwd", _ext_rows(core.W_fwd.detach().clone(), ADDI, n_new), persistent=False)
        self.register_buffer("W_cmp", _ext_rows(core.W_cmp.detach().clone(), ADD, n_new), persistent=False)
        self.register_buffer("sel_imm", _ext_rows(core.sel_imm.detach().clone(), ADDI, n_new), persistent=False)
        self.register_buffer("write_logits", _ext_rows(core.write_logits.detach().clone(), ADD, n_new), persistent=False)
        self.register_buffer("W_act", W_act, persistent=False)
        self.register_buffer("W_push", W_push, persistent=False)
        self.register_buffer("W_upd", W_upd, persistent=False)
        g = torch.Generator().manual_seed(9_100 + seed)
        self.W_pc = nn.Parameter(torch.cat([torch.randn(NO, 2, 1, generator=g) * 0.1, torch.zeros(NO, 2, 3)], -1)
                                 if w_pc_init is None else w_pc_init.clone())
        self.it_pc = None
        self.rem = rem if rem is not None else RemAutomaton(seed)
        S = N + 1
        sh = torch.zeros(S, S)
        for k in range(S - 1):
            sh[k, k + 1] = 1.0
        sh[S - 1, S - 1] = 1.0
        self.register_buffer("shift", sh, persistent=False)
        self.register_buffer("rem_bits", bits_table(S_REM, B8), persistent=False)

    def state_bytes(self) -> Dict[str, int]:
        K = self.core.cf_stack.stack_cap
        S = self.N + 1
        return {"regs": R16 * B8 * 2 * 4, "cf": K * 4 * 4, "frame_addr": K * S * 4, "frame_loop": K * 2 * 4, "pc": S * 4}

    def init_regs(self, B, dev):
        M = torch.zeros(B, R16, B8, 2, device=dev)
        M[..., 0] = 1.0
        return M

    def alu_scan(self, W_f, a_b, rhs_b, it):
        B = a_b.shape[0]
        nc = self.core.n_carry
        c_s = torch.zeros(B, nc, device=a_b.device)
        c_s[:, 0] = 1.0
        bits = []
        for k in range(B8):
            u_k = (a_b[:, k, :, None, None] * rhs_b[:, k, None, :, None] * c_s[:, None, None, :]).reshape(B, 4 * nc, 1)
            raw = torch.bmm(W_f, u_k).squeeze(-1)
            bits.append(F.softmax(it * raw[:, :2], dim=-1))
            c_s = F.softmax(it * raw[:, 2:], dim=-1)
        return torch.stack(bits, dim=1)

    def forward(self, Mem: Dict[str, torch.Tensor], valid: torch.Tensor, steps: int, record: bool = False,
                force_pc: Optional[torch.Tensor] = None, force_mask: Optional[torch.Tensor] = None,
                halt_every: int = 0, halt_tol: float = 1e-3, M0: Optional[torch.Tensor] = None):
        c = self.core
        it = c.inv_t
        nm = c.n_cmp
        B, S = valid.shape
        dev = valid.device
        K = c.cf_stack.stack_cap
        M = self.init_regs(B, dev) if M0 is None else M0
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
        act_slot = (1.0 - Mem["op"][..., 0]) * valid
        pcs, pcs_raw = [], []
        _s = -1
        for _s in range(steps):
            if force_pc is not None:
                fm = force_mask[:, _s:_s + 1]
                p = fm * F.one_hot(force_pc[:, _s], S).float() + (1.0 - fm) * p
            pv = p.unsqueeze(1)
            p_op = torch.bmm(pv, Mem["op"]).squeeze(1)
            p_dst = torch.bmm(pv, Mem["dst"]).squeeze(1)
            p_s1 = torch.bmm(pv, Mem["src1"]).squeeze(1)
            p_s2 = torch.bmm(pv, Mem["src2"]).squeeze(1)
            p_im = torch.bmm(pv, Mem["imm"].reshape(B, S, -1)).view(B, B8, 2)
            p_lp = torch.bmm(pv, Mem["loop"]).squeeze(1)
            a_t = torch.bmm(pv, act_slot.unsqueeze(-1)).view(B, 1, 1)
            nc = c.n_carry
            W_f = torch.matmul(p_op, self.W_fwd.reshape(NO, -1)).view(B, 2 + nc, 4 * nc)
            W_c = torch.matmul(p_op, self.W_cmp.reshape(NO, -1)).view(B, nm, 4 * nm)
            sel = torch.sigmoid(it * torch.matmul(p_op, self.sel_imm))
            wg = torch.sigmoid(it * torch.matmul(p_op, self.write_logits))
            W_act = torch.matmul(p_op, self.W_act.reshape(NO, -1)).view(B, 4, 4)
            W_push = torch.matmul(p_op, self.W_push.reshape(NO, -1)).view(B, 4, nm * 4)
            W_upd = torch.matmul(p_op, self.W_upd.reshape(NO, -1)).view(B, 4, 4)
            M_flat = M.reshape(B, R16, B8 * 2)
            a_b = torch.bmm(p_s1.unsqueeze(1), M_flat).view(B, B8, 2)
            b_b = torch.bmm(p_s2.unsqueeze(1), M_flat).view(B, B8, 2)
            old_dst = torch.bmm(p_dst.unsqueeze(1), M_flat).view(B, B8, 2)
            # işaretli karşılaştırma: MSB bileşen takası (x ⊕ 2^7)
            a_c = torch.cat([a_b[:, :B8 - 1], a_b[:, B8 - 1:].flip(-1)], 1)
            b_c = torch.cat([b_b[:, :B8 - 1], b_b[:, B8 - 1:].flip(-1)], 1)
            cmp_s = torch.zeros(B, nm, device=dev)
            cmp_s[:, 0] = 1.0
            for k in range(B8):
                q_k = (a_c[:, k, :, None, None] * b_c[:, k, None, :, None] * cmp_s[:, None, None, :]).reshape(B, 4 * nm, 1)
                cmp_s = F.softmax(it * torch.bmm(W_c, q_k).squeeze(-1), dim=-1)
            top = cf[:, 0, :]
            if getattr(c, "product_exec", False):
                exec_g = torch.sigmoid(it * c.cf_stack.exec_head(cf)).prod(dim=1)
            else:
                exec_g = torch.sigmoid(it * c.cf_stack.exec_head(top))
            e1 = exec_g.view(B, 1)
            l1 = fl[:, 0, 1:2]
            ctx_pc = torch.cat([torch.ones_like(e1), e1, l1, e1 * l1], dim=-1)
            W_pc = torch.matmul(p_op, self.W_pc.reshape(NO, -1)).view(B, 2, 4)
            itp = it if self.it_pc is None else self.it_pc
            pi = F.softmax(itp * torch.bmm(W_pc, ctx_pc.unsqueeze(-1)).squeeze(-1), dim=-1)
            p_next = pi[:, 0:1] * (p @ self.shift) + pi[:, 1:2] * fa[:, 0, :]
            a1 = a_t.view(B, 1)
            p_new = a1 * p_next + (1.0 - a1) * (p @ self.shift)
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
            # --- ALU (genel yol) + REM + LOAD/STORE
            al = sel.unsqueeze(-1)
            rhs_b = (1.0 - al) * b_b + al * p_im
            alu_bits = self.alu_scan(W_f, a_b, rhs_b, it)                    # LOAD/STORE için: adres = s1 + imm
            pr, pl, ps = p_op[:, REM:REM + 1], p_op[:, LOAD:LOAD + 1], p_op[:, STORE:STORE + 1]
            p_m = kron_decode(p_im, 4)
            rho = self.rem(a_b, p_m, it)
            rem_bits = torch.einsum("bs,skc->bkc", rho, self.rem_bits)
            addr = kron_decode(alu_bits, 4)                                    # (B,16)
            ld_bits = torch.einsum("br,brkc->bkc", addr, M)
            gen = (1.0 - pr - pl - ps).view(B, 1, 1)
            new_bits = gen * alu_bits + pr.view(B, 1, 1) * rem_bits + pl.view(B, 1, 1) * ld_bits
            w_d = (exec_g * (wg[:, 0:1] * (1.0 - pr - pl - ps) + pr + pl)).unsqueeze(-1) * a_t
            w_s = (exec_g * wg[:, 1:2] * (1.0 - pr - pl - ps)).unsqueeze(-1) * a_t
            g_dst = p_dst.view(B, R16, 1, 1) * w_d.unsqueeze(1)
            g_s1 = p_s1.view(B, R16, 1, 1) * w_s.unsqueeze(1)
            same = (p_dst * p_s1).sum(-1).view(B, 1, 1, 1)
            g_s1 = g_s1 * (1.0 - same)
            M = (1.0 - g_dst) * M + g_dst * new_bits.unsqueeze(1)
            M = (1.0 - g_s1) * M + g_s1 * old_dst.unsqueeze(1)
            g_st = addr.view(B, R16, 1, 1) * (exec_g * ps).view(B, 1, 1, 1) * a_t.view(B, 1, 1, 1)
            M = (1.0 - g_st) * M + g_st * b_b.unsqueeze(1)
            if record:
                pcs_raw.append(p_new)
            if self.pc_gamma != 1.0:
                p_new = p_new.clamp_min(1e-12) ** self.pc_gamma
                p_new = p_new / p_new.sum(-1, keepdim=True)
            p = p_new
            if halt_every and (_s + 1) % halt_every == 0 and not record:
                if float(((p * act_slot).sum(-1)).max()) < halt_tol:
                    break
            if record:
                pcs.append(p)
        out = {"M": M, "p": p, "cf": cf, "steps_run": _s + 1}
        out["halted"] = 1.0 - (p * act_slot).sum(-1)
        if record:
            out["pcs"] = torch.stack(pcs, 1)
            out["pcs_raw"] = torch.stack(pcs_raw, 1)
        return out


def program_memory8(progs, N: int):
    """Derlenmiş ISA-8 programları -> oracle paket belleği (çağrı kuralı: kullanılmayan alan 0). Son yuva DUR."""
    B = len(progs)
    S = N + 1
    P = {"op": torch.zeros(B, S, NO), "dst": torch.zeros(B, S, R16), "src1": torch.zeros(B, S, R16),
         "src2": torch.zeros(B, S, R16), "imm": torch.zeros(B, S, B8, 2), "loop": torch.zeros(B, S, 2)}
    valid = torch.zeros(B, S)
    for i, pr in enumerate(progs):
        assert len(pr) <= N, (len(pr), N)
        for k in range(S):
            if k < len(pr):
                ins = pr[k]
                o = ins.op
                P["op"][i, k, o] = 1
                P["dst"][i, k, ins.dst if o in I.USES_DST else 0] = 1
                P["src1"][i, k, ins.src1 if o in I.USES_S1 else 0] = 1
                P["src2"][i, k, ins.src2 if o in I.USES_S2 else 0] = 1
                im = ins.imm % I.MOD if o in I.USES_IMM else 0
                for j in range(B8):
                    P["imm"][i, k, j, (im >> j) & 1] = 1
                P["loop"][i, k, int(ins.loop)] = 1
                valid[i, k] = 1
            else:
                P["op"][i, k, 0] = 1
                P["dst"][i, k, 0] = P["src1"][i, k, 0] = P["src2"][i, k, 0] = 1
                P["imm"][i, k, :, 0] = 1
                P["loop"][i, k, 0] = 1
    return P, valid


def values8(M: torch.Tensor) -> torch.Tensor:
    u = (M.argmax(-1) * (2 ** torch.arange(B8, device=M.device))).sum(-1)
    return torch.where(u >= 128, u - 256, u)
