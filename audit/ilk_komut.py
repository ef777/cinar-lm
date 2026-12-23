"""Vary the first assignment across each of 90 otherwise identical programs."""
from kontrol import torch, kr_op_ornekle, kr_tablo_kur, S_BAS, load, dump

def run():
    tab=kr_tablo_kur()
    result={}
    for L in (64,256):
        ops,_=kr_op_ornekle(90,L,torch.Generator().manual_seed(301780+L),"overwrite")
        ops=ops.repeat_interleave(3,dim=0)
        ops[:,0]=7+torch.arange(3).repeat(90)
        y=torch.full((270,),S_BAS,dtype=torch.long)
        for op in ops.T:
            y=tab[y,op]
        assert torch.equal(y.view(90,3)//9,torch.arange(3).expand(90,3))
        assert (y.view(90,3)%9==y.view(90,3)[:,0:1]%9).all()
        x=torch.cat((torch.ones((270,1),dtype=torch.long),ops+16,torch.full((270,1),2,dtype=torch.long)),1)
        result[str(L)]={}
        for name in ("kr_cinar_kontrol_t0","kr_cinar_proto_t0","kr_dp_proto_t0","kr_duz_proto_t0"):
            m=load(name)
            pred=torch.cat([m(t)[:,-1].argmax(-1) for t in x.split(12)])-64
            correct_a=pred//9==y//9
            correct=pred==y
            row=dict(A=int(correct_a.sum()),ABC=int(correct.sum()),
                     A_triplets=int(correct_a.view(-1,3).all(1).sum()),
                     ABC_triplets=int(correct.view(-1,3).all(1).sum()))
            result[str(L)][name]=row
            print(L,name,row,flush=True)
            dump("ilk_komut.json",result)
if __name__=="__main__":
    run()
