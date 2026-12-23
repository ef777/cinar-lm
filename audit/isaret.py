"""Out-of-distribution readout interventions on 120 sequences of 256 moves."""
from kontrol import corpus,random,torch,load,score,s3_dizi,dump
import numpy as np
rng=random.Random(9256)
rows=[s3_dizi(256,rng) for _ in range(120)]
x=torch.tensor([row[:k+1] for row,(k,_) in rows])
y=torch.tensor([target for _,(_,target) in rows])
with np.load(corpus) as z:
    web=z["web"]
prefixed=torch.cat((torch.tensor([web[i*197:i*197+96].tolist() for i in range(120)]),x),dim=1)
res={}
for name in ["ssl_ent_kapi_tam_t0","v27_proto_000_05_t0"]:
    m=load(name)
    def both(inp):
        pred=torch.cat([m(t)[:,-1] for t in inp.split(10)])
        return [int((pred.argmax(-1)==y).sum()),int((pred[:,64010:64016].argmax(-1)+64010==y).sum())]
    res[name]={"full":both(x),"no_equal":both(x[:,:-1]),"prefix96":both(prefixed)}
    print(name,res[name],flush=True)
    dump("isaret_120.json",res)
