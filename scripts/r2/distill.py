"""Short, fixed-budget probes. Training uses X_train only. No test selection."""
import math
import csv
import hashlib
import json
import copy
import time
import h5py
import numpy as np
import torch
from torch import nn
from assets import OUT,V1,ASSET,digest
from core import load,prepare,samples,Pathway,window,noisy,BF,BS,timing

TRAIN=["D3","D4","D7","D8","D11","D12","D13","D16"]
PROBES=[("small",2,1),("small",3,2),("base",3,1)]
STEPS=256
B=16

def training_split():
    meta=[]
    tensors=[]
    for ds in TRAIN:
        src=V1/"dataset4train"/ds/"X_train.mat"
        with h5py.File(src) as f:
            a=f["X_train"][...,:512]
        z=np.stack((a["real"].T,a["imag"].T),1).astype("float32")
        meta.append(dict(ds=ds,selection="X_train[...,0:512]",shape=z.shape,
                         sha256_float32=hashlib.sha256(z.tobytes()).hexdigest()))
        tensors.append(torch.from_numpy(z).contiguous().cuda())
    (OUT/"training_inputs.json").write_text(json.dumps(meta,indent=2))
    return tensors

def truncate(m,e,d,arm):
    # A destructive comparison: evenly spaced endpoints including last block.
    def select(layers,n,even):
        idx=[math.ceil((i+1)*len(layers)/n)-1 if even else i for i in range(n)]
        return nn.ModuleList([layers[i] for i in idx])
    m.blocks=select(m.blocks,e,arm=="uniform")
    m.decoder_blocks=select(m.decoder_blocks,d,arm in ["uniform","drop1"])
    return m

def path(m,shape):
    p=Pathway(m,shape)
    def run(obs):
        x=m.Embedding(obs)+p.enc
        for blk in m.blocks: x=blk(x)
        x=m.decoder_embed(m.norm(x))
        x=torch.cat([x,m.mask_token.expand(len(x),p.n//2,-1)],1)+p.dec
        h=m.decoder_blocks[0](x)
        x=h
        for blk in m.decoder_blocks[1:]: x=blk(x)
        from common import unpack
        return unpack(m.decoder_pred(m.decoder_norm(x)[:,p.n//2:]),p.h,p.w),h
    return run

@torch.no_grad()
def evaluate(m,tests,info,phase,score,lat,dist):
    net=copy.deepcopy(m).eval().to(BF)
    for ds,(x,y) in tests.items():
        p=Pathway(net,[len(x),2,x.size(2)*2,*x.shape[3:]])
        pred=torch.cat([p(batch) for batch in x.to(BF).split(16)])
        val=window(pred,y)
        assert torch.isfinite(val).all()
        score.writerow([*info,phase,ds,val.mean().item(),val.std().item()/len(val)**.5])
        dist.writerows([*info,phase,ds,i,v] for i,v in enumerate(val.tolist()))
        print(*info,phase,ds,round(val.mean().item(),6),flush=True)
        if phase=="post" and info[-1] in ("protected","keep14"):
            host=x[:16].to(BF).cpu().pin_memory()
            for b in BS:
                ts=timing(p,host[:b],80)
                lat.writerows([*info,ds,b,i,v] for i,v in enumerate(ts))

def train(teacher,m,data,arm,info,trace):
    torch.manual_seed(724)
    rng=np.random.default_rng(724)
    order=rng.permutation(STEPS)
    opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=.01,fused=True)
    student=[path(m,z.shape) for z in data]
    teachers=[path(teacher,z.shape) for z in data]
    start=time.perf_counter()
    for step,q in enumerate(order):
        idx=q%len(data)
        z=data[idx][(q//len(data))*B:(q//len(data)+1)*B]
        x,y=z.chunk(2,2)
        x=x.contiguous()
        x=x+torch.randn_like(x)*(.01*x.square().mean((1,2,3,4),keepdim=True)).sqrt()
        lr=2.e-4*min((step+1)/16,1)*(.1+.9*(1+math.cos(math.pi*step/STEPS))/2)
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=BF):
            with torch.no_grad():
                ty,th=teachers[idx](x)
            py,ph=student[idx](x)
        fit=window(py,y).mean()
        kd=window(py,ty.float()).mean()
        hid=window(ph,th.float()).mean()
        loss=.5*fit+.5*kd+(.0 if arm=="noalign" else .1)*hid
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        if step%8==0 or step==STEPS-1:
            values=torch.stack([fit,kd,hid,loss]).detach().tolist()
            assert np.isfinite(values).all()
            trace.writerow([*info,step+1,TRAIN[idx],lr,*values,time.perf_counter()-start])

def main():
    torch.set_num_threads(4)
    data=training_split()
    tests={}
    for ds in ["D17","D18"]:
        obs,y=samples(ds).cuda().chunk(2,2)
        tests[ds]=noisy(obs),y.contiguous()
    handles=[]
    def writer(name,keys):
        f=(OUT/f"kd_{name}.csv").open("w",newline="")
        handles.append(f)
        w=csv.writer(f)
        w.writerow(["size","enc","dec","arm",*keys.split()])
        return w
    score=writer("results","phase ds nmse se")
    trace=writer("train","step ds lr fit kd hidden loss seconds")
    lat=writer("timing","ds batch i us")
    dist=writer("samples","phase ds id nmse")
    for size,e,d in PROBES+[("base",6,1)]:
        teacher=prepare(load(size),"full",True).requires_grad_(False)
        arms=["protected","uniform"]
        if (e,d)==(3,2): arms+=["drop1","noalign"]
        if e==6: arms=["protected"]
        for arm in arms:
            info=[size,e,d,arm]
            net=truncate(copy.deepcopy(teacher),e,d,arm).requires_grad_(True)
            evaluate(net,tests,info,"pre",score,lat,dist)
            train(teacher,net,data,arm,info,trace)
            evaluate(net,tests,info,"post",score,lat,dist)
            torch.save(net.state_dict(),ASSET/f"r2_{size}_{e}_{d}_{arm}.pth")
            for f in handles: f.flush()
    for f in handles: f.close()

if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
