"""Compare CPU greedy decoding with a fixed set of new Turkish prompts."""
from pathlib import Path
import json, sys, torch
from collections import Counter
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
here=root/"kos"/"audit"
from cinar_sohbet import CinarSohbetModel, cevap_uret, sft_yukle, VERI_DIR, CIKTI_DIR, TOK_YOL
from ekintok import Tokenizer

examples=[
 ("Türkiye Cumhuriyeti hangi şehirden yönetilir? Sadece şehir adını yaz.","Ankara"),
 ("Osmanlılar İstanbul’u hangi yılda fethetti? Yalnızca yılı yaz.","1453"),
 ("Güneş çevresinde dönen gezegenlerden boyutu en büyük olan hangisidir?","Jüpiter"),
 ("Türkiye sınırları içinde yüzölçümü en büyük gölün adını yaz.","Van Gölü"),
 ("Birinci kartta mor, ikinci kartta sarı yazıyor. İkinci kartta ne yazıyor?","sarı"),
 ("Zarf önce Ece’deydi. Ece zarfı Can’a verdi, Can da Gül’e verdi. Zarf en son kimde?","Gül"),
 ("Bir notta oda 17 yazıyordu. Düzeltilmiş notta oda 24 yazıyor. Güncel oda numarası nedir?","24"),
 ("Pazartesi herkes evden çalışıyor. Sadece Deniz ofise gidiyor. Pazartesi ofise kim gidecek?","Deniz"),
 ("Soldan sağa A B C dizili üç fincan var. İlk ikisi, ardından son ikisi yer değiştiriyor. Yeni sırayı üç harfle yaz.","BCA"),
 ("Soldan sağa A B C dizili üç fincan var. Önce son ikisi, sonra ilk ikisi yer değiştiriyor. Yeni sırayı üç harfle yaz.","CAB"),
 ("Bir kutuda yedi kalem var. Üçünü çıkarınca kutuda kaç kalem kalır?","4"),
 ("Kırmızı anahtar solda, mavi anahtar sağda. Yerlerini iki kez değiştiriyorum. Solda hangi renk var?","kırmızı")
]
def dump(name,data):
    here.mkdir(parents=True, exist_ok=True)
    (here/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8")
def main(model_name):
    torch.set_num_threads(3)
    tok=Tokenizer(TOK_YOL)
    old=json.loads((root/'results/cinar_sohbet_59m_ornekler.json').read_text(encoding='utf8'))
    counts=[]
    for split in ('egitim','val'):
        a,o,c=sft_yukle(str(Path(VERI_DIR)/f"sohbet_sft_{split}.npz"))
        counts.append(Counter(tuple(a[i+1:i+n]) for i,n in zip(o,c)))
    def occurrences(q):
        k=tuple(tok.kodla(q.strip()))
        return [v[k] for v in counts]
    dump('sft_ortusme.json',dict(sorular_egitim_val=[[q['soru'],*occurrences(q['soru'])] for q in old['ornekler']],
        val_egitimde=sum(n for k,n in counts[1].items() if k in counts[0]), val_toplam=sum(counts[1].values())))
    for q,_ in examples:
        assert occurrences(q)==[0,0],q
    ck=torch.load(Path(CIKTI_DIR)/(model_name+'.pt'),weights_only=True,map_location='cpu')
    print(model_name,ck['param'],ck['durum_O1'],ck.get('sft_gecmis',ck.get('gecmis'))[-1])
    model=CinarSohbetModel(**ck['cfg'])
    model.load_state_dict(ck['model'])
    model.eval()
    model.cik.register_forward_pre_hook(lambda layer,args:(args[0][:,-1:],))
    out=[]
    for q,y in examples:
        r=cevap_uret(model,tok,q,'cpu',max_yeni=40,sicaklik=0.0,rep_pen=1.1)
        out.append(dict(soru=q,beklenen=y,yanit=r))
        print(y,r[:70],flush=True)
    dump(model_name+'_yeni12.json',out)
if __name__=='__main__':
    main(sys.argv[1])
