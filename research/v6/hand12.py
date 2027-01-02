r"""V6-0 Ek 12 el yazısı soru kümesi H12 (deneme prototipi ölçümü; Ek 12 eğitiminden ÖNCE sabitlendi, seçme yok).

Her soru doğal Türkçe yazıldı; kökler Ek 12 eğitim sözlüğünden, ama cümleler el ile ve karışık (ör. "y'yi de 2 artıralım",
"en son", tek cümlede ulaç zinciri). Cevap iki kez yazıldı: metin ve ondan bağımsız kısa işlem dizisi (DSL); `simulate(dsl)`
cevabı hesaplar ve bildirilen cevapla karşılaştırılır (test: `tests/test_v6_ek12.py`).

DSL: "a=3 b=5 | a+2 | b-1 | a:=4 (atama) | a<-b (kopya: a, b'nin değerini alır) | a<>b (takas) | ?a (soru)".
Değerler 0..9, ±1–2 (eğitim dağılımı); adlar eğitim adları, 3 soruda görülmemiş p–s.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

H12: List[Tuple[str, str, str]] = [
    ("Önce a 3 olsun, b 6 olsun. a'yı 2 artıralım, sonra a ile b'nin yerlerini değiştirelim. b kaç olur?",
     "a=3 b=6 | a+2 | a<>b | ?b", "5"),
    ("x 4 ile başlasın, y 7 ile başlasın. x'in değerini y'ye aktaralım. Ardından y'den 1 düşelim. y kaç oldu?",
     "x=4 y=7 | y<-x | y-1 | ?y", "3"),
    ("Elimizde m=2 ve n=9 var. m'yi 3 olarak belirleyelim, n'yi 1 küçültelim, sonra m ile n takas edilsin. m kaçtır?",
     "m=2 n=9 | m:=3 | n-1 | m<>n | ?m", "8"),
    ("Başta k 5 ve t 1 olsun. t'yi k'ya eşitleyelim, sonra k'yı 2 fazlalaştıralım. Peki t şu an kaç?",
     "k=5 t=1 | t<-k | k+2 | ?t", "5"),
    ("a 8 olsun, b 2 olsun, c 6 olsun. b, a'nın değerini alsın. c'den 2 çıkaralım. a ile c yer değiştirsin. a kaç olur?",
     "a=8 b=2 c=6 | b<-a | c-2 | a<>c | ?a", "4"),
    ("İlk olarak d 1 olsun, e 4 olsun. d'yi 2 büyütüp e ile d'nin yerini değiştirelim. e kaç?",
     "d=1 e=4 | d+2 | e<>d | ?e", "3"),
    ("u 9 ile başlasın, v 3 ile başlasın. u'yu 2 azaltıyoruz, sonra v'ye u'nun değerini kopyalıyoruz. v kaçtır?",
     "u=9 v=3 | u-2 | v<-u | ?v", "7"),
    ("Önce g 0 olsun, h 5 olsun. g'ye 2 ekleyelim. h'nin değerini 1 indirelim. g ile h'nin değerlerini karşılıklı "
     "değiştirelim. g kaç oldu?", "g=0 h=5 | g+2 | h-1 | g<>h | ?g", "4"),
    ("i 7 olsun, j 7 olsun. i'yi 3 yap, j'yi 1 artır. i ile j'yi takas et. Son olarak j kaç olur?",
     "i=7 j=7 | i:=3 | j+1 | i<>j | ?j", "3"),
    ("Diyelim ki v 2 olsun, z 8 olsun. z'nin değerini v'ye taşıyalım, sonra z'yi 5 olarak güncelleyelim. v kaç?",
     "v=2 z=8 | v<-z | z:=5 | ?v", "8"),
    ("a 1 olsun, b 2 olsun, c 3 olsun. a ile c'nin yerini değiştirelim, b'yi 2 artıralım, sonra c, b'nin değerini alsın. "
     "c kaç olur?", "a=1 b=2 c=3 | a<>c | b+2 | c<-b | ?c", "4"),
    ("Başlangıçta o 6 olsun ve l 4 olsun. l'yi o'ya eşitleyip o'dan 1 çıkaralım. l kaç oldu?",
     "o=6 l=4 | l<-o | o-1 | ?l", "6"),
    ("f 3 olsun, y 0 olsun. f'yi 2 artırdık, sonra y'ye f'nin değerini yazdık, sonra f'den 1 düştük. y kaç oldu?",
     "f=3 y=0 | f+2 | y<-f | f-1 | ?y", "5"),
    ("p 4 olsun, q 9 olsun, r 2 olsun. q'yü 2 azalt, p ile r'nin yerini değiştir, sonra q'nün değerini p'ye ver. "
     "p kaç olur?", "p=4 q=9 r=2 | q-2 | p<>r | p<-q | ?p", "7"),
    ("Elimizdeki değerler şöyle: a=5, b=5, c=0. c'ye 2 ekle, a'yı 1 küçült, sonra b ile c'nin yerlerini değiştir. "
     "b kaçtır?", "a=5 b=5 c=0 | c+2 | a-1 | b<>c | ?b", "2"),
    ("m 7 olsun, n 1 olsun. n'yi 2 yükseltelim, m'yi n'ye eşitleyelim, sonra n'yi 0 yapalım. m kaç olur?",
     "m=7 n=1 | n+2 | m<-n | n:=0 | ?m", "3"),
    ("x 6 olsun, y 3 olsun. x ile y yer değiştirsin, sonra x'ten 1 çıkaralım, y'yi de 2 artıralım. y kaç olur?",
     "x=6 y=3 | x<>y | x-1 | y+2 | ?y", "8"),
    ("k 2 olsun, m 5 olsun, t 8 olsun. t'nin değerini k'ya aktar, m'yi 1 azalt, k ile m'nin yerini değiştir, sonra t'yi "
     "4 olarak ayarla. k kaç?", "k=2 m=5 t=8 | k<-t | m-1 | k<>m | t:=4 | ?k", "4"),
    ("a 3 olsun, b 9 olsun. b'yi 2 düşürelim, a'yı 1 artıralım, a ile b'yi takas edelim, sonra b'ye a'nın değerini "
     "kopyalayalım. b kaç olur?", "a=3 b=9 | b-2 | a+1 | a<>b | b<-a | ?b", "7"),
    ("Önce d 8 olsun, e 2 olsun. d'yi 2 eksiltelim, e'yi d yapalım. e kaçtır?",
     "d=8 e=2 | d-2 | e<-d | ?e", "6"),
    ("c 4 olsun, h 1 olsun. c'yi 2 artırıyoruz, h'ye c'nin değerini veriyoruz, sonra c'den 2 çıkarıyoruz. h kaç olur?",
     "c=4 h=1 | c+2 | h<-c | c-2 | ?h", "6"),
    ("i 5 olsun, j 8 olsun. i ile j'nin yerlerini değiştirdikten sonra j'yi 1 artıralım. j kaç?",
     "i=5 j=8 | i<>j | j+1 | ?j", "6"),
    ("a 2 olsun, b 7 olsun, c 4 olsun. a'yı 2 büyütünce c'ye a'nın değerini aktaralım; sonra b ile c yer değiştirsin. "
     "b kaç olur?", "a=2 b=7 c=4 | a+2 | c<-a | b<>c | ?b", "4"),
    ("u 1 olsun, v 6 olsun. v'den 2 çıkarıp u'ya v'nin değerini yazalım. u kaçtır?",
     "u=1 v=6 | v-2 | u<-v | ?u", "4"),
    ("x 9 olsun, z 0 olsun. z'yi 3 olarak belirledik. x'i z'ye eşitledik. Sonra z'yi 1 artırdık. x kaç oldu?",
     "x=9 z=0 | z:=3 | x<-z | z+1 | ?x", "3"),
    ("Başta g 4 olsun, h 4 olsun, k 9 olsun. k'nın değerini g'ye taşı, h'yi 2 indir, g ile h'nin yerini değiştir. "
     "g kaç olur?", "g=4 h=4 k=9 | g<-k | h-2 | g<>h | ?g", "2"),
    ("a 6 olsun, b 1 olsun. a'yı 1 küçültüp b'ye 2 ekleyelim, sonra a ile b takas edilsin. a kaç?",
     "a=6 b=1 | a-1 | b+2 | a<>b | ?a", "3"),
    ("m 3 olsun, n 8 olsun, o 5 olsun. n, o'nun değerini alsın; o'yu 2 artıralım; m ile o'nun yerlerini değiştirelim. "
     "m kaç olur?", "m=3 n=8 o=5 | n<-o | o+2 | m<>o | ?m", "7"),
    ("t 2 olsun, v 5 olsun. t için 6 seçelim, sonra v'yi t'ye eşitleyelim, en son t'den 1 düşelim. v kaçtır?",
     "t=2 v=5 | t:=6 | v<-t | t-1 | ?v", "6"),
    ("Değerler: a=4, b=6. b'yi 1 arttır, a ile b'nin değerlerini karşılıklı değiştir. a kaç oldu?",
     "a=4 b=6 | b+1 | a<>b | ?a", "7"),
    ("q 5 olsun, s 2 olsun. s'yi 2 artır, q'ye s'nin değerini kopyala, s'yi 1 azalt, sonra s ile q yer değiştirsin. "
     "Son olarak q kaç olur?", "q=5 s=2 | s+2 | q<-s | s-1 | s<>q | ?q", "3"),
    ("e 0 olsun, f 9 olsun. e'yi 2 artıralım, f'yi 2 azaltalım, e'ye f'nin değerini verelim. e kaç?",
     "e=0 f=9 | e+2 | f-2 | e<-f | ?e", "7"),
    ("c 5 olsun, d 3 olsun. c ile d'nin yerini değiştir, sonra c'yi 2 büyüt, sonra d'yi c yap. d kaç olur?",
     "c=5 d=3 | c<>d | c+2 | d<-c | ?d", "5"),
    ("x 1 olsun, y 4 olsun, z 7 olsun. y'yi 2 küçült, z'nin değerini x'e aktar, x ile y'nin yerini değiştir. y kaç olur?",
     "x=1 y=4 z=7 | y-2 | x<-z | x<>y | ?y", "7"),
    ("a 9 ile başlasın, b 0 ile başlasın. a'dan 2 çıkaralım, b'yi 1 olarak ayarlayalım, a ile b'yi takas edelim. b kaç?",
     "a=9 b=0 | a-2 | b:=1 | a<>b | ?b", "7"),
    ("j 3 olsun, k 6 olsun. k'yı j'ye eşitleyelim, sonra j'yi 2 fazlalaştıralım. k kaç olur?",
     "j=3 k=6 | k<-j | j+2 | ?k", "3"),
    ("Önce m 2 olsun, n 2 olsun. m'yi 1 artır, n'yi 1 azalt, m ile n'nin yerini değiştir, m'yi 1 artır. m kaç olur?",
     "m=2 n=2 | m+1 | n-1 | m<>n | m+1 | ?m", "2"),
    ("u 4 olsun, t 8 olsun. t'nin değeri u'ya aktarılsın, t 3 olsun. u kaç?",
     "u=4 t=8 | u<-t | t:=3 | ?u", "8"),
    ("b 7 olsun, c 1 olsun, d 5 olsun. c'ye 2 ekle, b ile d'nin yerini değiştir, c'yi b'ye eşitle. c kaç olur?",
     "b=7 c=1 d=5 | c+2 | b<>d | c<-b | ?c", "5"),
    ("i 6 olsun, l 2 olsun. l'yi 2 artırıp i ile l'nin yerlerini değiştirip i'den 1 çıkaralım. i kaç olur?",
     "i=6 l=2 | l+2 | i<>l | i-1 | ?i", "3"),
]


def simulate(dsl: str) -> str:
    parts = [p.strip() for p in dsl.split("|")]
    vals: Dict[str, int] = {}
    for kv in parts[0].split():
        k, v = kv.split("=")
        vals[k] = int(v)
    for st in parts[1:]:
        if st.startswith("?"):
            return str(vals[st[1:]])
        if ":=" in st:
            k, v = st.split(":=")
            vals[k] = int(v)
        elif "<>" in st:
            a, b = st.split("<>")
            vals[a], vals[b] = vals[b], vals[a]
        elif "<-" in st:
            a, b = st.split("<-")
            vals[a] = vals[b]
        elif "+" in st:
            k, d = st.split("+")
            vals[k] += int(d)
        elif "-" in st:
            k, d = st.split("-")
            vals[k] -= int(d)
        else:
            raise ValueError(st)
        assert all(0 <= v <= 9 for v in vals.values()), (dsl, vals)
    raise ValueError("soru yok: " + dsl)
