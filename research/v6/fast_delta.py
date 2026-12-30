"""V6 hızlı parçalı Delta kuralı: katmanlar.delta_parcali ile MATEMATİKSEL OLARAK AYNI, daha az işlem.

Neden: 161M modelde (T=1024) bir eğitim adımı hesapla değil işlem başlatma yüküyle sınırlı; ileri geçişteki gerçek
çekirdeklerin ~%54'ü hipokamp bloğundaki delta_parcali'nin parça döngüsünden geliyor (16 parça x ~13 işlem).

Eşdeğerlik: başvuru sürümünde her parçada
    u = (I + L)^-1 [ b*(v - k S^T) ] ,   o = q S^T + (q k^T * dahil) u ,   S <- S + u^T k
L ve (I + L)^-1 yalnız parçanın kendi k, b'sine bağlıdır (S'ye değil). Doğrusallıkla
    u = U - W S^T ,  U = (I+L)^-1 (b*v) ,  W = (I+L)^-1 (b*k)
    o = (q - QK W) S^T + QK U ,  QK = (q k^T) * dahil
U, W, QK ve (q - QK W) tüm parçalar için TEK SEFERDE (toplu) hesaplanır; sıralı döngüde parça başına yalnız 3 baddbmm
kalır. Sonuç yalnız kayan nokta yuvarlama sırası kadar farklıdır (fp32; testte |fark| ~1e-6).

Kullanım: enable() katmanlar.delta_parcali adını bu sürüme yönlendirir (CiftHafizaBlok onu modül adı üzerinden çağırır).
katmanlar.py ve önceki deneyler DEĞİŞMEZ; yalnız V6 eğitimi --fast_delta 1 ile açar ve açmadan önce self_check() yapar.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import katmanlar

_REF = katmanlar.delta_parcali


def delta_parcali_hizli(q, k, v, be, CH=64):
    """q, k: (B, H, T, dk), v: (B, H, T, dv), be: (B, H, T, 1) -> (B, H, T, dv). katmanlar.delta_parcali ile aynı."""
    # Tüm işlem autocast DIŞINDA, fp32: bf16 eğitimde autocast baddbmm/matmul girdilerini (birikmeli durum Sᵀ dahil) bf16'ya
    # çevirirdi. Böylece hassasiyet en az başvuru kadardır (başvuruda matmul'lar autocast altında bf16'dır).
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf, kf, vf, bf = q.float(), k.float(), v.float(), be.float()
        b, h, t, dk = kf.shape
        dv = vf.shape[-1]
        kalan = t % CH
        if kalan != 0:
            ek = CH - kalan
            qf = F.pad(qf, (0, 0, 0, ek))
            kf = F.pad(kf, (0, 0, 0, ek))
            vf = F.pad(vf, (0, 0, 0, ek))
            bf = F.pad(bf, (0, 0, 0, ek))
        n = kf.shape[2] // CH
        bh = b * h
        qc = qf.reshape(bh, n, CH, dk)
        kc = kf.reshape(bh, n, CH, dk)
        vc = vf.reshape(bh, n, CH, dv)
        bc = bf.reshape(bh, n, CH, 1)

        alt = torch.tril(torch.ones(CH, CH, device=q.device, dtype=torch.float32), -1)
        I = torch.eye(CH, device=q.device, dtype=torch.float32)
        dahil = alt + I
        # toplu (parçadan bağımsız) kısım
        Lc = (bc * (kc @ kc.transpose(-1, -2))) * alt                              # (bh, n, CH, CH)
        WU = torch.linalg.solve_triangular(I + Lc, torch.cat([bc * kc, bc * vc], dim=-1), upper=False,
                                           unitriangular=True)                     # (bh, n, CH, dk+dv)
        W, U = WU.split([dk, dv], dim=-1)
        QK = (qc @ kc.transpose(-1, -2)) * dahil                                   # (bh, n, CH, CH)
        Qt = qc - QK @ W                                                           # (bh, n, CH, dk)
        QKU = QK @ U                                                               # (bh, n, CH, dv)
        kT = kc.transpose(-1, -2)                                                  # (bh, n, dk, CH)

        St = qf.new_zeros(bh, dk, dv)                                              # S^T
        O = []
        for i in range(n):
            u = torch.baddbmm(U[:, i], W[:, i], St, alpha=-1.0)                    # U - W S^T
            O.append(torch.baddbmm(QKU[:, i], Qt[:, i], St))                       # (q - QK W) S^T + QK U
            St = torch.baddbmm(St, kT[:, i], u)                                    # S^T + k^T u
        cik = torch.stack(O, dim=1).reshape(b, h, n * CH, dv)
        if kalan != 0:
            cik = cik[:, :, :t]
    return cik.to(q.dtype)


def self_check(device, tol: float = 1e-4) -> float:
    """Başvuru ile ileri + geri farkını ölç (rastgele, T parça katı olmayan). En büyük göreli farkı döndürür.
    Algoritma eşdeğerliği tam fp32'de denetlenir (TF32 geçici kapalı; aksi hâlde iki sürümün TF32 yuvarlaması karışır)."""
    prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        return _self_check(device, tol)
    finally:
        torch.set_float32_matmul_precision(prec)


def _self_check(device, tol: float) -> float:
    g = torch.Generator().manual_seed(0)
    B, H, T, dk, dv = 2, 3, 150, 16, 8
    base = [torch.randn(B, H, T, d, generator=g) for d in (dk, dk, dv)]
    base[0] = F.normalize(base[0], dim=-1)
    base[1] = F.normalize(base[1], dim=-1)
    be = torch.sigmoid(torch.randn(B, H, T, 1, generator=g)) * 2.0
    worst = 0.0
    outs, grads = [], []
    for fn in (_REF, delta_parcali_hizli):
        xs = [x.clone().to(device).requires_grad_(True) for x in base + [be]]
        o = fn(*xs, CH=64)
        o.pow(2).sum().backward()
        outs.append(o.detach().cpu())
        grads.append([x.grad.detach().cpu() for x in xs])
    worst = max(worst, float((outs[0] - outs[1]).abs().max() / outs[0].abs().max().clamp_min(1e-12)))
    for ga, gb in zip(*grads):
        worst = max(worst, float((ga - gb).abs().max() / ga.abs().max().clamp_min(1e-12)))
    if not worst <= tol:
        raise AssertionError(f"hızlı delta başvurudan farklı: göreli fark {worst:.3e} > {tol}")
    return worst


def enable(device=None) -> float:
    """Eşdeğerliği cihazda doğrula, sonra katmanlar.delta_parcali'yi hızlı sürüme yönlendir. Göreli farkı döndürür."""
    worst = self_check(device or torch.device("cpu"))
    katmanlar.delta_parcali = delta_parcali_hizli
    return worst


def disable() -> None:
    katmanlar.delta_parcali = _REF
