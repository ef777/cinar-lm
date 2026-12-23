from pathlib import Path
import os, sys, random, torch, numpy as np, json
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from sinav_krohn_rhodes import kr_op_ornekle,kr_tablo_kur,S_BAS
from s3_model import CinarS3Model,s3_dizi
torch.set_num_threads(3)
torch.set_grad_enabled(False)
base=Path(os.environ.get("CINAR_OUTPUT",root/"checkpoints"))
corpus=os.environ.get("CINAR_DATA",root/"data"/"dusun_veri.npz")
out=root/"kos"/"audit"
def dump(name,obj):
    out.mkdir(parents=True,exist_ok=True)
    (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
def load(name):
    ck=torch.load(base/(name+".pt"),weights_only=True,map_location="cpu")
    kr=name.startswith("kr_")
    model=CinarS3Model(V=256 if kr else 64064, d=256,n=4,h=4,T_max=300 if kr else 512,hg=16 if kr else 8,omurga=ck.get("omurga","cinar"),kapi_kipi="yok" if kr else "ikili")
    model.load_state_dict(ck["model"] if "model" in ck else ck["m"])
    model.eval()
    model.cik.register_forward_pre_hook(lambda layer,inputs:(inputs[0][:,-1:],))
    return model
def score(m,x,y):
    pred=torch.cat([m(t)[:,-1].argmax(-1) for t in x.split(12)])
    return int((pred==y).sum())
def ssl():
    with np.load(corpus) as z:
        web=z["web"]
    batches={}
    for L in (64,256):
        rng=random.Random(9000+L)
        rows=[s3_dizi(L,rng) for _ in range(120)]
        y=torch.tensor([lab for _,(_,lab) in rows])
        for w in ([0,48,96] if L==64 else [0]):
            x=torch.tensor([web[i*197:i*197+w].tolist()+row[:pos+1] for i,(row,(pos,_)) in enumerate(rows)])
            batches[f"L{L}_web{w}"]=(x,y)
    res={}
    for name in ("ssl_ent_kapi_tam_t0","ssl_ent_kapi_t0","v27_proto_000_05_t0","v26_kontrol_0_0_t0"):
        m=load(name)
        res[name]={key:score(m,x,y) for key,(x,y) in batches.items()}
        print(name,res[name],flush=True)
        dump("ssl_120.json",res)
def kr():
    tab=kr_tablo_kur()
    tasks=[("mixed",64),("mixed",256),("overwrite",64),("branch",32),("carry",256)]
    data={}
    res={"exact_last_8":{},"exact_last_16":{},"exact_last_32":{},"independent_of_prefix":{}}
    for idx,(kind,L) in enumerate(tasks):
        ops,y=kr_op_ornekle(270,L,torch.Generator().manual_seed(913502+idx),kind)
        key=kind+str(L)
        data[key]=(torch.cat([torch.ones((270,1),dtype=torch.long),ops+16,torch.full((270,1),2,dtype=torch.long)],1),y+64)
        for n in (8,16,32):
            states=torch.arange(27).expand(270,27)
            for op in ops[:,-n:].T:
                states=tab[states,op[:,None]]
            res["exact_last_"+str(n)][key]=int((states[:,S_BAS]==y).sum())
            res["independent_of_prefix"][key+"_"+str(n)]=int((states==states[:,:1]).all(1).sum())
    for name in ("kr_cinar_kontrol_t0","kr_cinar_proto_t0","kr_dp_proto_t0","kr_duz_proto_t0"):
        m=load(name)
        res[name]={key:score(m,x,y) for key,(x,y) in data.items()}
        print(name,res[name],flush=True)
        dump("kr_270.json",res)
if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in {"kr","ssl"}:
        raise SystemExit("python audit/kontrol.py kr | ssl")
    (kr if sys.argv[1]=="kr" else ssl)()
