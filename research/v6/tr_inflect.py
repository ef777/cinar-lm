r"""Küçük Türkçe fiil çekim yardımcısı (V6-0 Ek 11). YALNIZ bu projedeki eğitim köklerini hedefler; kurallar açıkça yazılıdır ve
tüm biçimler `python research/v6/tr_inflect.py` ile basılıp elle denetlenir (genel amaçlı bir çözümleyici değildir).

Kurallar: son ünlüye göre iki / dört yönlü ünlü uyumu; ünlüyle biten köke ünlüyle başlayan ekten önce kaynaştırma y'si; -Iyor
önünde kök sonu ünlü düşer (ekle → ekliyor); ötümsüz ünsüzden sonra D → t; "et" → "ed" ünlüyle başlayan ekten önce; geniş zaman
tek heceli köklerde -Ar (ver, al, kal, ol, bil, gel ... istisna: -Ir), çok heceli ünsüzle bitende -Ir, ünlüyle bitende -r;
edilgen ünlüyle biten kökte -n, l ile bitende -In, diğerlerinde -Il.
"""
from __future__ import annotations

VOW = "aeıioöuü"
BACK = "aıou"
HARD = "pçtksşhf"
AOR_IR_MONO = {"ver", "al", "kal", "ol", "bil", "gel", "bul", "gör", "öl", "san", "var", "vur", "dur", "ver"}


def last_vowel(s: str) -> str:
    for ch in reversed(s):
        if ch in VOW:
            return ch
    return "e"


def h2(s: str) -> str:
    return "a" if last_vowel(s) in BACK else "e"


def h4(s: str) -> str:
    v = last_vowel(s)
    return {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}[v]


def n_syll(s: str) -> int:
    return sum(ch in VOW for ch in s)


def _split(verb: str):
    """"ilave et" → ("ilave ", "et"); "yer değiştir" → ("yer ", "değiştir")."""
    if " " in verb:
        pre, root = verb.rsplit(" ", 1)
        return pre + " ", root
    return "", verb


def _vstem(root: str) -> str:
    """Ünlüyle başlayan ekten önce gövde: et → ed."""
    return "ed" if root == "et" else root


def _D(stem: str) -> str:
    return "t" if stem[-1] in HARD else "d"


def passive(root: str) -> str:
    if root == "et":
        return "edil"
    if root[-1] in VOW:
        return root + "n"
    if root[-1] == "l":
        return root + h4(root) + "n"
    return root + h4(root) + "l"


def inflect(verb: str, kind: str) -> str:
    pre, r = _split(verb)
    v = _vstem(r)
    ends_v = r[-1] in VOW
    if kind == "prog1pl":      # şimdiki zaman 1. çoğul: artırıyoruz, ekliyoruz
        base = r[:-1] if ends_v else v          # ekle → ekl-, et → ed-
        out = base + h4(base) + "yoruz"
    elif kind == "past1pl":    # geçmiş zaman 1. çoğul: artırdık, yaptık
        out = r + _D(r) + h4(r) + "k"
    elif kind == "past3sg":    # geçmiş zaman 3. tekil: artırdı
        out = r + _D(r) + h4(r)
    elif kind == "fut1pl":     # gelecek zaman 1. çoğul: artıracağız, ekleyeceğiz
        a = h2(v)
        out = v + ("y" if ends_v else "") + a + "c" + a + "ğ" + h4(a) + "z"
    elif kind == "nec1pl":     # gereklilik 1. çoğul: artırmalıyız
        a = h2(r)
        out = r + "m" + a + "l" + h4(a) + "y" + h4(a) + "z"
    elif kind == "aor1pl":     # geniş zaman 1. çoğul: artırırız, yaparız, ekleriz
        if ends_v:
            st = r + "r"
        elif r == "et":
            st = "eder"
        elif n_syll(r) == 1 and r not in AOR_IR_MONO:
            st = r + h2(r) + "r"
        else:
            st = v + h4(v) + "r"
        out = st + h4(st) + "z"
    elif kind == "cv_ip":      # ulaç -(y)Ip: artırıp, ekleyip
        out = v + ("y" if ends_v else "") + h4(v) + "p"
    elif kind == "cv_inca":    # ulaç -(y)IncA: artırınca, ekleyince
        i = h4(v)
        out = v + ("y" if ends_v else "") + i + "nc" + h2(i)
    elif kind == "cv_arak":    # ulaç -(y)ArAk: artırarak, ekleyerek
        a = h2(v)
        out = v + ("y" if ends_v else "") + a + "r" + a + "k"
    elif kind == "cv_dikten":  # -DIktAn sonra: artırdıktan sonra
        i = h4(r)
        out = r + _D(r) + i + "kt" + h2(i) + "n sonra"
    elif kind == "pass_prog3sg":   # edilgen şimdiki zaman 3. tekil: artırılıyor, ekleniyor
        p = passive(r)
        out = p + h4(p) + "yor"
    elif kind == "pass_aor3sg":    # edilgen geniş zaman 3. tekil: artırılır, eklenir
        p = passive(r)
        out = p + h4(p) + "r"
    else:
        raise KeyError(kind)
    return pre + out


KINDS = ["prog1pl", "past1pl", "past3sg", "fut1pl", "nec1pl", "aor1pl", "cv_ip", "cv_inca", "cv_arak", "cv_dikten", "pass_prog3sg",
         "pass_aor3sg"]
ROOTS = ["artır", "yükselt", "çoğalt", "ekle", "kat", "ilave et", "azalt", "düşür", "eksilt", "çıkar", "yap", "ata", "yaz",
         "ayarla", "güncelle", "kopyala", "ver", "değiştir", "takas et", "yer değiştir"]

if __name__ == "__main__":
    for r in ROOTS:
        print(f"{r:13s}", " | ".join(inflect(r, k) for k in KINDS))
