"""ÇINAR V6 Colab paketi üretir (yerelde çalışır; veri indirmez):
  <out>/cinar_v6_paket.zip  : kod (git HEAD'deki tüm .py + research/v6) + ekintok (Rust kaynağı, a8b.ekt) + ref (temiz_tr_val, bayt.npy)
  <out>/CINAR_V6_colab.ipynb: Bölüm A (CPU: veri) + Bölüm B (A100: 8 sa eğitim, kopmada devam, bitince otomatik kapanır)
Kullanım: python research/v6/make_colab.py --out E:\\cinar_cikti\\v6\\colab_paket
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import zipfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOK_DIR = r"E:\code\turkce_llm\tok"
VAL = r"E:\cinar_veri\temiz_tr_val.u16"
BAYT_NPZ = r"E:\code\dusun\veri\dusun_veri.npz"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_zip(path: str) -> dict:
    man = {}
    files = subprocess.run(["git", "-C", REPO, "ls-files", "*.py"], capture_output=True, text=True, check=True).stdout.split()
    files += [f"research/v6/{f}" for f in os.listdir(os.path.join(REPO, "research", "v6")) if f.endswith((".py", ".md"))]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(set(files)):
            p = os.path.join(REPO, f)
            if os.path.exists(p):
                z.write(p, f"code/{f}")
        for rel in ["ekintok.py", "rust/Cargo.toml", "rust/Cargo.lock"] + \
                   [f"rust/src/{f}" for f in os.listdir(os.path.join(TOK_DIR, "rust", "src"))]:
            z.write(os.path.join(TOK_DIR, rel), f"ekintok/{rel}")
        tok = open(os.path.join(TOK_DIR, "t4", "a8b.ekt"), "rb").read()
        z.writestr("ekintok/a8b.ekt", tok)
        val = open(VAL, "rb").read()
        z.writestr("ref/temiz_tr_val.u16", val)
        with np.load(BAYT_NPZ) as d:
            buf = io.BytesIO()
            np.save(buf, d["bayt"].astype(np.int64))
        z.writestr("ref/bayt.npy", buf.getvalue())
        man = {"a8b.ekt": sha(tok), "temiz_tr_val.u16": sha(val), "bayt.npy": sha(buf.getvalue()),
               "n_code_files": len(set(files)),
               "git_head": subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
        z.writestr("PAKET_MANIFEST.json", json.dumps(man, indent=1))
    return man


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


CELLS = [
    md("""
# ÇINAR V6 — sıfırdan eğitim (Colab)

**Hazırlık (bir kez):** Google Drive'da `CINAR_V6` klasörü aç, içine `cinar_v6_paket.zip` dosyasını yükle.
Drive'da en az **~12 GB boş yer** olmalı (veri ~6 GB, iki ara kayıt ~4 GB, son ağırlık ~0,7 GB).
Kod: GitHub `ef777/cinar-lm`, dal `research/v6` (paketteki kod bu dalın `PAKET_MANIFEST.json` içindeki commit'idir).

| Bölüm | Çalışma zamanı | Süre | Kredi |
|---|---|---|---|
| **S · Duman testi** (isteğe bağlı, önerilir) | **T4** (ücretsiz GPU) | ~15–25 dk | yok / çok az |
| **A · Veri** | **CPU** (Çalışma zamanı → Çalışma zamanı türünü değiştir → CPU) | ~1–1,5 sa | çok az |
| **B · Eğitim** (sıfırdan) | **A100** | **en fazla 8 sa** (toplam bütçe, kopsa bile aşmaz) | ~176 |
| **B2 · V6-0'dan devam** (B yerine, seçenek) | **A100** | **en fazla 8 sa** | ~176 |
| **S2 · Devam duman testi** (yalnız B2 seçilirse) | **T4** | ~15–25 dk | yok / çok az |

**B ve B2'den yalnız birini çalıştır.** B2 için Drive'da `CINAR_V6/v6_0/` klasörüne üç dosya yükle: `cinar_v6_S161_final.pt`
(V6-0 ağırlığı, ~645 MB), `temiz_tr_egitim.u16` (161M'nin eski Türkçe verisi, 110 MB), `train_code.u16` (GitHub Python, ~41 MB).

- Önce **0. hücreyi**, sonra yalnız o bölümün hücrelerini sırayla çalıştır.
- Bölüm B bitince çalışma zamanı **kendiliğinden kapanır** (kredi boşa yanmaz). Sonuçlar Drive'da `CINAR_V6/ckpt/` altında.
- Bağlantı koparsa: aynı çalışma zamanı türünü seç, 0. hücre + Bölüm B hücrelerini tekrar çalıştır → **kaldığı yerden devam eder**,
  toplam A100 süresi `butce.json` ile 8 saatte sınırlı kalır.
- Sekmeyi açık tut (Colab boşta kalan oturumları kapatabilir).
- İsteğe bağlı: Hugging Face hesabın varsa Colab'ın sol menüsündeki **Gizli anahtarlar** bölümüne `HF_TOKEN` ekle (okuma
  yetkisi yeter, bu deftere erişim ver). Zorunlu değil; anonim indirme sınırına takılma olasılığını azaltır.
"""),
    md("## 0 · Ortak kurulum (her iki bölümde de önce bu)"),
    code("""
from google.colab import drive
drive.mount('/content/drive')
import os, sys, json
KOK = '/content/drive/MyDrive/CINAR_V6'
PAKET = f'{KOK}/cinar_v6_paket.zip'
assert os.path.exists(PAKET), 'Drive/CINAR_V6/cinar_v6_paket.zip bulunamadı'
!rm -rf /content/paket && mkdir -p /content/paket && unzip -q -o "$PAKET" -d /content/paket
EK = '/content/paket/ekintok'
SO = f'{KOK}/libekintok.so'
if os.path.exists(SO):
    !cp "$SO" $EK/
else:
    !curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null 2>&1
    !cd $EK/rust && $HOME/.cargo/bin/cargo build --release -q
    !cp $EK/rust/target/release/libekintok.so $EK/ && cp $EK/libekintok.so "$SO"
os.environ['EKINTOK'] = EK
try:                                   # isteğe bağlı: Colab "Gizli anahtarlar"da HF_TOKEN varsa indirme sınırı rahatlar
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN'); print('HF_TOKEN kullanılıyor')
except Exception:
    print('HF_TOKEN yok (sorun değil; anonim indirme)')
sys.path.insert(0, EK)
from ekintok import Tokenizer
t = Tokenizer(f'{EK}/a8b.ekt'); print('tokenizer', len(t), t.parcala('Kitaplarımızı getirdiler.'))
%cd /content/paket/code
print(open('/content/paket/PAKET_MANIFEST.json').read())
V60_SHA = '4eb8c184e2ea03e7cc2b8bb7c5f01f08d103a93faa79eb77aa0c6c992bd4fd4a'   # B2/S2: V6-0 ağırlığının SHA-256'sı
"""),
    md("""## S · Duman testi (T4, ücretsiz; isteğe bağlı ama önerilir)
Eğitim kodunun NVIDIA kartta ilk kez çalıştığı yer A100 olmasın diye: **gerçek boyut** (161M, T=1024), birkaç adım, ardından
**kaldığı yerden devam** ve V3.2 sınavı. Veri, paketteki başvuru dosyasından kurulur (Bölüm A gerekmez); kayıtlar Drive'a değil
`/content/smoke` altına yazılır, **bütçeye (`butce.json`) dokunmaz**. Sayılar anlamsızdır, yalnız kod yolu sınanır.
Sonda `DUMAN TESTİ: GEÇTİ` görünmeli. T4 bf16'yı desteklemiyorsa test fp32'ye düşer (A100'de bf16 kullanılır)."""),
    code("""
import numpy as np, torch, shutil
!nvidia-smi --query-gpu=name,memory.total --format=csv
D = '/content/smoke'
shutil.rmtree(D, ignore_errors=True); os.makedirs(f'{D}/veri')
v = np.fromfile('/content/paket/ref/temiz_tr_val.u16', dtype=np.uint16)          # 1M token: yalnız kod yolu için
v[:300_000].tofile(f'{D}/val_ref.u16'); v[300_000:500_000].tofile(f'{D}/veri/v6_val.u16'); v[500_000:].tofile(f'{D}/veri/train_000.u16')
json.dump({'smoke': True}, open(f'{D}/veri/manifest.json', 'w'))
ORTAK = (f'--data {D}/veri --out {D}/ckpt --local_ckpt {D}/yerel --val_ref {D}/val_ref.u16 --bayt /content/paket/ref/bayt.npy '
         f'--cfg S161 --T 1024 --batch_tokens 8192 --hours 1 --reserve_min 1 --ckpt_min 0.2 --log_every 1')
cap = torch.cuda.get_device_capability()
HASSAS = '' if cap[0] >= 8 else '--no_amp'
print('GPU yeteneği', cap, '->', 'bf16' if not HASSAS else 'fp32 (bu kart bf16 desteklemiyor; A100 bf16 kullanır)')
!python research/v6/train_v6.py $ORTAK $HASSAS --max_steps 4 > $D/kosu1.txt 2>&1
rc1 = _exit_code
!tail -n 25 $D/kosu1.txt
assert rc1 == 0, '1. koşu hata verdi (yukarıdaki çıktıya bak)'
!python research/v6/train_v6.py $ORTAK $HASSAS --max_steps 6 --tok $EK/a8b.ekt > $D/kosu2.txt 2>&1
rc2 = _exit_code
!tail -n 12 $D/kosu2.txt
assert rc2 == 0, '2. koşu (devam + V3.2 sınavı) hata verdi (yukarıdaki çıktıya bak)'
log = open(f'{D}/ckpt/train_log.txt', encoding='utf-8').read()
r = json.load(open(f'{D}/ckpt/v6_result.json', encoding='utf-8'))
denetim = {'hızlı delta öz-denetimi': 'hızlı delta etkin' in log,
           'kaldığı yerden devam': 'DEVAM: adım 4' in log,
           'ara kayıt': 'kayıt: adım' in log,
           'son adım 6': r['step'] == 6,
           'son değerlendirme': bool(r['final_eval']),
           'V3.2 sınavı': isinstance(r.get('final_v32'), dict) and 'error' not in r['final_v32'],
           'ağırlık dosyası': os.path.exists(f"{D}/ckpt/cinar_v6_{r['cfg_name']}_final.pt")}
for k, ok in denetim.items():
    print('TAMAM' if ok else 'YOK  ', k)
print('mikro', r['micro'], 'x birikim', r['accum'], '| hız (T4, A100 değil):', [h['tps'] for h in r['hist'] if 'tps' in h][-1], 'tok/s')
print('DUMAN TESTİ:', 'GEÇTİ' if all(denetim.values()) else 'KALDI (yukarıdaki YOK satırlarına bak)')
"""),
    md("## A · Veri (CPU çalışma zamanı)\nÖnce küçük bir duman testi (her kaynaktan 1 satır grubu), sonra tam veri (~3 milyar token → Drive'a ~6 GB)."),
    code("""
!python research/v6/data_v6.py --smoke --out /content/v6_smoke --tok $EK/a8b.ekt --val_ref /content/paket/ref/temiz_tr_val.u16 --target_tokens 4e6
print(json.dumps(json.load(open('/content/v6_smoke/manifest.json'))['sources'], ensure_ascii=False, indent=1)[:1500])
"""),
    code("""
!python research/v6/data_v6.py --out $KOK/veri --tok $EK/a8b.ekt --val_ref /content/paket/ref/temiz_tr_val.u16 --target_tokens 3e9 2>&1 | tee $KOK/veri_log.txt
m = json.load(open(f'{KOK}/veri/manifest.json'))
print('toplam token:', f"{m['total_tokens']:,}", '| parça:', len(m['shards']), '| karışım:', m['mix_actual'])
"""),
    md("## B · Eğitim (A100 çalışma zamanı) — en fazla 8 saat, bitince otomatik kapanır"),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
assert os.path.exists(f'{KOK}/veri/manifest.json'), 'Önce Bölüm A (veri) tamamlanmalı'
!mkdir -p /content/veri && cp $KOK/veri/*.u16 $KOK/veri/manifest.json /content/veri/ && du -sh /content/veri
"""),
    code("""
# BUTCE: tüm A100 oturumlarının toplamı (saat). Kopup yeniden başlatınca kalan süre otomatik hesaplanır.
BUTCE = 8.0
!python research/v6/train_v6.py --data /content/veri --out $KOK/ckpt --val_ref /content/paket/ref/temiz_tr_val.u16 --bayt /content/paket/ref/bayt.npy --tok $EK/a8b.ekt --cfg S161 --T 1024 --hours $BUTCE --budget_total_h $BUTCE 2>&1 | tee -a $KOK/train_stdout.txt
# Eğitim bitti ya da durdu: A100'ü hemen bırak (kredi korunur). Kayıtlar ve günlük Drive'da.
# Not: runtime.unassign() bu hücreden (defter çekirdeğinden) çağrılmalı; alt süreçten güvenilir çalışmaz.
!tail -n 5 $KOK/ckpt/train_log.txt
from google.colab import runtime
runtime.unassign()
"""),
    md("""## S2 · Devam duman testi (T4; yalnız B2'yi seçtiysen, B2'den önce)
V6-0 ağırlığından katı yükleme, tekrar partisi, sabit parça payları ve V3.2 sınavı NVIDIA kartta ilk kez burada çalışır.
Gerçek boyut, birkaç adım; kayıtlar `/content/smoke2` altına yazılır, bütçeye dokunmaz. Sonda `DEVAM DUMAN TESTİ: GEÇTİ` görünmeli."""),
    code("""
import numpy as np, torch, shutil
V0 = f'{KOK}/v6_0'
for f_ in ('cinar_v6_S161_final.pt', 'temiz_tr_egitim.u16', 'train_code.u16'):
    assert os.path.exists(f'{V0}/{f_}'), f'Drive/CINAR_V6/v6_0/{f_} yok'
D = '/content/smoke2'
shutil.rmtree(D, ignore_errors=True); os.makedirs(f'{D}/veri')
v = np.fromfile('/content/paket/ref/temiz_tr_val.u16', dtype=np.uint16)
v[:300_000].tofile(f'{D}/val_ref.u16'); v[300_000:500_000].tofile(f'{D}/veri/v6_val.u16'); v[500_000:].tofile(f'{D}/veri/train_000.u16')
np.fromfile(f'{V0}/train_code.u16', dtype=np.uint16, count=300_000).tofile(f'{D}/veri/train_code.u16')
np.fromfile(f'{V0}/temiz_tr_egitim.u16', dtype=np.uint16, count=300_000).tofile(f'{D}/veri/train_temiz.u16')
json.dump({'smoke': True}, open(f'{D}/veri/manifest.json', 'w'))
cap = torch.cuda.get_device_capability()
HASSAS = '' if cap[0] >= 8 else '--no_amp'
ORTAK2 = (f'--data {D}/veri --out {D}/ckpt --local_ckpt {D}/yerel --val_ref {D}/val_ref.u16 --bayt /content/paket/ref/bayt.npy '
          f'--cfg S161 --T 1024 --batch_tokens 8192 --hours 1 --reserve_min 1 --ckpt_min 0.2 --log_every 1 '
          f'--init {V0}/cinar_v6_S161_final.pt --init_sha {V60_SHA} --aux_v5 1 --replay_w 0.3 --replay_lm {V0}/temiz_tr_egitim.u16 '
          f'--shard_w train_code=0.02,train_temiz=0.05 --tok {EK}/a8b.ekt --final_fp32 1')
!python research/v6/train_v6.py $ORTAK2 $HASSAS --max_steps 3 > $D/kosu.txt 2>&1
rc = _exit_code
!tail -n 20 $D/kosu.txt
assert rc == 0, 'devam duman testi hata verdi (yukarıdaki çıktıya bak)'
log = open(f'{D}/ckpt/train_log.txt', encoding='utf-8').read()
r = json.load(open(f'{D}/ckpt/v6_result.json', encoding='utf-8'))
denetim = {'V6-0 ağırlığı katı yüklendi': 'başlangıç ağırlığı:' in log and 'katı yükleme' in log,
           'tekrar partisi': 'tekrar partisi:' in log,
           'parça payları': abs(r['shard_p']['train_code.u16'] - 0.02) < 1e-6 and abs(r['shard_p']['train_temiz.u16'] - 0.05) < 1e-6,
           'son adım 3': r['step'] == 3,
           'son değerlendirme': bool(r['final_eval']),
           'V3.2 sınavı': isinstance(r.get('final_v32'), dict) and 'error' not in r['final_v32'],
           'ağırlık dosyası': os.path.exists(f"{D}/ckpt/cinar_v6_{r['cfg_name']}_final.pt")}
for k, ok in denetim.items():
    print('TAMAM' if ok else 'YOK  ', k)
print('başlangıçta v6_val BPB (3 adım sonra, küçük küme):', r['final_eval'].get('v6_val1024', r['final_eval']))
print('DEVAM DUMAN TESTİ:', 'GEÇTİ' if all(denetim.values()) else 'KALDI (yukarıdaki YOK satırlarına bak)')
"""),
    md("""## B2 · V6-0'dan devam (A100; B yerine, seçenek) — en fazla 8 saat, bitince otomatik kapanır
V6-0 reçetesi (ön kayıt `research/v6/DESIGN.md` Ek 6): V6-0 ağırlığından katı başlangıç, öğrenme hızları sıfırdan reçetenin 0,3 katı,
161M görev karışımından tekrar partisi (ağırlık 0,3), sabit paylar: GitHub Python %2, eski Türkçe %5; kalan %93 Bölüm A verisi.
Kayıtlar `CINAR_V6/ckpt_devam/` altında (B'nin `ckpt/` klasörüne dokunmaz)."""),
    code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
assert os.path.exists(f'{KOK}/veri/manifest.json'), 'Önce Bölüm A (veri) tamamlanmalı'
V0 = f'{KOK}/v6_0'
for f_ in ('cinar_v6_S161_final.pt', 'temiz_tr_egitim.u16', 'train_code.u16'):
    assert os.path.exists(f'{V0}/{f_}'), f'Drive/CINAR_V6/v6_0/{f_} yok'
!mkdir -p /content/veri && cp $KOK/veri/*.u16 $KOK/veri/manifest.json /content/veri/
!cp "$V0/train_code.u16" /content/veri/train_code.u16 && cp "$V0/temiz_tr_egitim.u16" /content/veri/train_temiz.u16 && cp "$V0/cinar_v6_S161_final.pt" /content/v6_0_init.pt
!du -sh /content/veri && ls /content/veri
"""),
    code("""
# BUTCE: tüm A100 oturumlarının toplamı (saat). Kopup yeniden başlatınca kalan süre otomatik hesaplanır.
BUTCE = 8.0
!python research/v6/train_v6.py --data /content/veri --out $KOK/ckpt_devam --val_ref /content/paket/ref/temiz_tr_val.u16 --bayt /content/paket/ref/bayt.npy --tok $EK/a8b.ekt --cfg S161 --T 1024 --init /content/v6_0_init.pt --init_sha $V60_SHA --aux_v5 1 --replay_w 0.3 --replay_lm /content/veri/train_temiz.u16 --shard_w train_code=0.02,train_temiz=0.05 --lr_muon 0.006 --lr_adam 3.6e-4 --lr_lie 6e-4 --warmup 150 --decay_frac 0.2 --final_fp32 1 --hours $BUTCE --budget_total_h $BUTCE 2>&1 | tee -a $KOK/train_devam_stdout.txt
!tail -n 5 $KOK/ckpt_devam/train_log.txt
from google.colab import runtime
runtime.unassign()
"""),
    md("## C · Sonuç (isteğe bağlı; eğitim bittikten sonra herhangi bir çalışma zamanında)"),
    code("""
SONUC = f'{KOK}/ckpt_devam' if os.path.exists(f'{KOK}/ckpt_devam/v6_result.json') else f'{KOK}/ckpt'   # B2 ya da B
print('sonuç klasörü:', SONUC)
r = json.load(open(f'{SONUC}/v6_result.json'))
print('adım', r['step'], '| token', f"{r['tokens']:,}", '| süre', r['elapsed_h'], 'sa')
print(json.dumps(r['final_eval'], indent=1))
print('V3.2 durum takibi sınavı (K6):', json.dumps(r.get('final_v32'), ensure_ascii=False))
print('ağırlık:', f"{SONUC}/cinar_v6_{r['cfg_name']}_final.pt", r['weights_sha256'])
print(open(f'{SONUC}/butce.json').read())
"""),
]


def build_nb(path: str):
    nb = {"cells": CELLS, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"E:\cinar_cikti\v6\colab_paket")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = build_zip(os.path.join(a.out, "cinar_v6_paket.zip"))
    build_nb(os.path.join(a.out, "CINAR_V6_colab.ipynb"))
    sz = os.path.getsize(os.path.join(a.out, "cinar_v6_paket.zip")) / 1e6
    print(f"paket: {sz:.1f} MB, {man['n_code_files']} kod dosyası, HEAD {man['git_head'][:7]} -> {a.out}")


if __name__ == "__main__":
    main()
