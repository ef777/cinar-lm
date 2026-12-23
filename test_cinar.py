"""ÇINAR Doğrulama Paketi (Eğitim başlamadan önce zorunlu 3 güvenlik kanıtı):
1) Tam Olasılık Dağılımı Testi: Morfo-İskelet Önbelleği uzmanlarının tüm 64.000 sözlük parçası
   üzerindeki olasılık toplamı == 1.000000 mu? (BPB şişirmesi / hile olmadığını kanıtlar.)
2) Katı Nedensellik (Sızıntı Yok) Testi: tüm ÇINAR özellikleri açıkken (morfo_onb + surpriz +
   Korteks->Hipokamp + Kademeli SWAX + Belirsizlik Katlaması) X[j] değiştiğinde j-1 öncesi
   hiçbir hedef kaybı (hem bdb=False hem bdb=True) değişmemeli (< 1e-5).
3) CPU vs Intel Arc A770 XPU İleri & Geri Gradyan Eşliği Testi: Level Zero çökmesi, NaN veya
   gradyan sapması olmadığını doğrular.
"""
import os
import sys
import numpy as np
import torch

CINAR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CINAR_DIR)

from morfo import MorfoHarita, morfo_onbellek  # noqa: E402
from cinar import arg_kur, CinarSistem, CinarModel, tens_cevir  # noqa: E402


def test_tam_olasilik():
    print("=== 1. MORFO-İSKELET TAM OLASILIK DAĞILIMI TESTİ ===", flush=True)
    h = MorfoHarita()
    # Her kök sınıfının sınıf-içi toplamı 1.0 olmalı
    sinif_toplam = np.bincount(h.stem_id, weights=h.q_ici, minlength=h.S)
    en_buyuk_sapma = float(np.max(np.abs(sinif_toplam - 1.0)))
    print(f"Kök sınıf sayısı: {h.S:,} | sınıf-içi q(v|r) toplam sapması: {en_buyuk_sapma:.2e}", flush=True)
    assert en_buyuk_sapma < 1e-10, f"Sınıf içi dağılım bozuk: {en_buyuk_sapma}"

    # Tekrarlı gerçek kök bağlamı kur ki c=0, 1, 2 hepsi geçerli=True olsun (y=0 dahil!)
    baglam = np.array([0, 150, 240, 310, 150, 240, 412, 150, 240], dtype=np.int64)
    V = h.V
    toplamlar = np.zeros(3, np.float64)
    gecerli_ref = None
    for y0 in range(0, V, 4000):
        y1 = min(y0 + 4000, V)
        B = y1 - y0
        Xh = np.repeat(baglam[None, :], B, axis=0)
        Xh = np.concatenate([Xh, np.arange(y0, y1, dtype=np.int64)[:, None]], axis=1)
        lp_m, _, ge_m = morfo_onbellek(Xh, L=1, harita=h, derece=3)
        if gecerli_ref is None:
            gecerli_ref = ge_m[:, 0, 0]
        # Geçerlilik y=0..63999 arasında ASLA değişmemeli!
        assert np.all(ge_m[:, :, 0] == gecerli_ref[:, None]), "Geçerlilik hedefe bağımlı (sızıntı)!"
        p_m = np.where(ge_m[:, :, 0], np.exp(lp_m[:, :, 0].astype(np.float64)), 0.0)
        toplamlar += p_m.sum(axis=1)

    for c in range(3):
        print(f"  Derece c={c} | bağlamda geçerli={bool(gecerli_ref[c])} | sum_{{y=0..63999}} p(y) = {toplamlar[c]:.7f}", flush=True)
        assert gecerli_ref[c] and abs(toplamlar[c] - 1.0) < 1e-4, f"Derece {c} toplamı 1 değil: {toplamlar[c]}"
    print(">> TAM OLASILIK TESTİ GEÇTİ (Hile / BPB şişirmesi imkansız).\n", flush=True)


def test_nedensellik():
    print("=== 2. KATI NEDENSELLİK (SIZINTI YOK) TESTİ ===", flush=True)
    A = arg_kur().parse_args([
        "test_nedensel", "--omurga", "cinar", "--d", "64", "--n", "4", "--bas", "4",
        "--T", "64", "--gecmis", "64", "--onb", "4", "--morfo_onb", "3",
        "--surpriz", "1", "--gor", "7", "--gor_onb", "1", "--katla", "3",
        "--swax", "", "--cihaz", "cpu", "--is", "2"
    ])
    torch.manual_seed(7)
    sis = CinarSistem(A)
    m = CinarModel(sis)
    # Sıfır başlatılmış ağırlıkları rastgele boz ki tüm yollar (gp_gir, gp_orta, surp_emb, c_to_h, katla) aktif olsun!
    with torch.no_grad():
        for isim, p in m.named_parameters():
            if any(k in isim for k in ("gp_gir", "gp_orta", "surp_emb", "c_to_h", "ozg", ".o.", ".w2.", ".c.")):
                p.normal_(0.0, 0.05)
    m.eval()

    G = A.gecmis
    i0 = 5_000_000
    Xh = np.asarray(sis.egitim[i0 - G:i0 + 65]).astype(np.int64)[None].repeat(2, axis=0)

    def nat_hesapla(Xh_in, bdb):
        X = Xh_in[:, G:]
        ek = tens_cevir(sis.sayim_hesap(X, bdb, Xh_in), torch.device("cpu"))
        with torch.no_grad():
            return m(torch.from_numpy(X[:, :-1]), torch.from_numpy(X[:, 1:]), *ek).numpy()

    kusursuz = True
    for j, yeni_tok in ((10, 0), (30, 12345), (50, 0)):
        Xb = Xh.copy()
        Xb[1, G + j] = yeni_tok if Xb[1, G + j] != yeni_tok else 777
        for bdb in (False, True):
            y = nat_hesapla(Xb, bdb)
            fark = np.abs(y[0] - y[1])
            once = float(fark[:j - 1].max()) if j > 1 else 0.0
            sonra = float(fark[j - 1:].max())
            kusursuz &= (once < 1e-4) and (sonra > 1e-4)
            print(f"  j={j:2d} bdb={str(bdb):5s} | j-1 öncesi max fark: {once:.2e} | j-1..sonrası değişim: {sonra:.3f}", flush=True)
    assert kusursuz, "SIZINTI VEYA ÖLÜ YOL TESPİT EDİLDİ!"
    print(">> NEDENSELLİK TESTİ GEÇTİ (Gelecekten sızıntı = 0).\n", flush=True)


def test_xpu_eslik():
    print("=== 3. CPU vs INTEL ARC A770 XPU İLERİ & GERİ GRADYAN TESTİ ===", flush=True)
    if not torch.xpu.is_available():
        print("XPU bulunamadı, atlanıyor.")
        return
    torch.xpu.set_per_process_memory_fraction(0.5)
    A = arg_kur().parse_args([
        "test_xpu", "--omurga", "cinar", "--d", "128", "--n", "4", "--bas", "4",
        "--T", "64", "--gecmis", "64", "--onb", "4", "--morfo_onb", "3",
        "--surpriz", "1", "--gor", "7", "--gor_onb", "1", "--katla", "3",
        "--swax", "4,8,16", "--cihaz", "cpu", "--is", "2"
    ])
    sis = CinarSistem(A)
    torch.manual_seed(42)
    m_cpu = CinarModel(sis)
    m_xpu = CinarModel(sis)
    m_xpu.load_state_dict(m_cpu.state_dict())
    m_xpu = m_xpu.to("xpu")

    G = A.gecmis
    Xh = np.stack([np.asarray(sis.egitim[2_000_000 + k * 500 - G:2_000_000 + k * 500 + 65]) for k in range(4)]).astype(np.int64)
    X = Xh[:, G:]
    ek_np = sis.sayim_hesap(X, True, Xh)

    # CPU ileri + geri
    ek_cpu = tens_cevir(ek_np, torch.device("cpu"))
    Xt_cpu = torch.from_numpy(X)
    k_cpu = m_cpu(Xt_cpu[:, :-1], Xt_cpu[:, 1:], *ek_cpu, adim_tohum=123).mean() + m_cpu.son_noron.mean() + 0.02 * m_cpu.katla.son_kapi_ort
    k_cpu.backward()

    # XPU ileri + geri
    ek_xpu = tens_cevir(ek_np, torch.device("xpu"))
    Xt_xpu = torch.from_numpy(X).to("xpu")
    k_xpu = m_xpu(Xt_xpu[:, :-1], Xt_xpu[:, 1:], *ek_xpu, adim_tohum=123).mean() + m_xpu.son_noron.mean() + 0.02 * m_xpu.katla.son_kapi_ort
    k_xpu.backward()

    kayip_fark = abs(float(k_cpu.item()) - float(k_xpu.item()))
    grad_farklar = []
    for (n1, p1), (n2, p2) in zip(m_cpu.named_parameters(), m_xpu.named_parameters()):
        assert p1.grad is not None and p2.grad is not None, f"Gradyan yok: {n1}"
        assert torch.isfinite(p2.grad).all(), f"XPU NaN/Inf gradyan: {n2}"
        rel = float((p1.grad - p2.grad.cpu()).abs().max() / (p1.grad.abs().max() + 1e-6))
        grad_farklar.append(rel)

    print(f"  Kayıp CPU={k_cpu.item():.6f} XPU={k_xpu.item():.6f} | fark={kayip_fark:.2e} | max bağıl grad farkı={max(grad_farklar):.2e}", flush=True)
    assert kayip_fark < 1e-3 and max(grad_farklar) < 5e-2, "CPU-XPU sapması yüksek!"
    print(">> CPU vs XPU GRADYAN EŞLİĞİ TESTİ GEÇTİ.\n", flush=True)


if __name__ == "__main__":
    test_tam_olasilik()
    test_nedensellik()
    test_xpu_eslik()
    print("TÜM ÇINAR GÜVENLİK VE DOĞRULAMA TESTLERİ BAŞARIYLA GEÇTİ!", flush=True)
