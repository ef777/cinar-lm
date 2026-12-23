"""Fixed validation examples disjoint by question from train and monitored sample."""
from pathlib import Path
import sys, random, torch, json
from torch.nn.functional import cross_entropy
from sohbet_kontrol import sft_yukle, CinarSohbetModel, CIKTI_DIR, VERI_DIR, here, dump
torch.set_num_threads(3)
torch.set_grad_enabled(False)

def pool():
    train,ti,ta=sft_yukle(str(Path(VERI_DIR)/'sohbet_sft_egitim.npz'))
    data,vi,va=sft_yukle(str(Path(VERI_DIR)/'sohbet_sft_val.npz'))
    seen={tuple(train[a+1:a+l]) for a,l in zip(ti,ta)}
    rng=random.Random(12345)
    used=[rng.randrange(len(va)) for _ in range(320)]
    monitored={tuple(data[vi[i]+1:vi[i]+va[i]]) for i in used}
    overlaps=sum(tuple(data[vi[i]+1:vi[i]+va[i]]) in seen for i in used[:160])
    eligible=[]
    for i,l in enumerate(va):
        question=tuple(data[vi[i]+1:vi[i]+l])
        if question in seen or question in monitored or l>=256:
            continue
        seen.add(question)
        eligible.append(i)
    indices=random.Random(120047).sample(eligible,96)
    return data,vi,va,indices,overlaps

def run(name):
    data,vi,va,indices,overlaps=pool()
    ck=torch.load(Path(CIKTI_DIR)/(name+'.pt'),map_location="cpu",weights_only=True,mmap=True)
    model=CinarSohbetModel(**ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval()
    def select(layer,inputs):
        return (inputs[0][active],)
    model.cik.register_forward_pre_hook(select)
    indices.sort(key=lambda i:vi[i+1]-vi[i])
    nll,ntokens=0,0
    for start in range(0,len(indices),6):
        batch=indices[start:start+6]
        length=min(256,max(vi[i+1]-vi[i]-1 for i in batch))
        x=torch.full((len(batch),length),64022,dtype=torch.long)
        y=torch.full_like(x,-100)
        for j,i in enumerate(batch):
            seq=torch.tensor(data[vi[i]:vi[i+1]].astype('int64'))
            l=min(length,len(seq)-1)
            x[j,:l]=seq[:l]
            y[j,va[i]:l]=seq[va[i]+1:l+1]
        active=y!=-100
        logits=model(x)
        nll+=cross_entropy(logits,y[active],reduction="sum").item()
        ntokens+=int(active.sum())
    row={"name":name,"validation_ids":indices,"tokens":ntokens,"nll":nll/ntokens,"monitored_160_in_train":overlaps}
    print(name,ntokens,row["nll"],overlaps,flush=True)
    dump(name+'_val96.json',row)
if __name__=="__main__":
    for name in sys.argv[1:]: run(name)
