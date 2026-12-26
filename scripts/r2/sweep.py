"""Run each generation in a separate process. Check serving maps against upstream."""
import sys, csv, math
from types import SimpleNamespace
import numpy as np
import torch
from assets import V2, OUT, ckpt, SIZES
from core import BF,BS,FAMILY,load,samples,make,noisy,unpack,timing,window

def v2models():
    for name in ("model","Embed","mask_strategy"):
        sys.modules.pop(name,None)
    sys.path.insert(0,".local/WiFo-2")
    from model import WiFo2_model
    models={}
    for size in SIZES:
        a=SimpleNamespace(size="basepro1" if size=="base" else size+"pro",patch_size=4,t_patch_size=4,
                        pos_emb="SinCos_3D",no_qkv_bias=0,MoE=False,device_id="0")
        m=WiFo2_model(a)
        m.load_state_dict(torch.load(ckpt(size),map_location="cpu",weights_only=True),strict=True)
        models[size]=m.eval().cuda()
    return models

def split(z,task,ratio):
    if task=="CE":
        return noisy(z[:,:,::4,:,::12]),z
    axis=2 if task=="temporal" else 4
    n=int(z.size(axis)//4*(1-ratio))*4
    x,t=z.split([n,z.size(axis)-n],axis)
    return noisy(x),t.contiguous()

class Serving:
    def __init__(self,m,shape,task,ratio,v2=False):
        self.m,self.task,self.v2=m,task,v2
        _,_,T,H,W=shape
        t,h,w=self.grid=T//4,H//4,W//4
        self.n=t*h*w
        self.width=W
        if task=="temporal":
            self.k=int(t*(1-ratio))*h*w
            ids=torch.arange(int(t*(1-ratio))).repeat_interleave(h*w)
        elif task=="fre":
            self.keep=int(w*(1-ratio))
            self.k=t*h*self.keep
            ids=torch.arange(self.keep).repeat(t*h)
        else:
            self.k=self.n
            ids=torch.arange(self.n)
            from ce import interpolation
            self.interpolate=interpolation(T,H,W)
        ids=ids[None].cuda()
        self.enc=m.pos_embed_enc_3d(ids,1,self.grid,[1]*3).to(m.mask_token)
        self.dec=m.pos_embed_dec_3d(ids,1,self.grid,[1]*3).to(m.mask_token)

    def embed(self,x):
        m=self.m
        if self.task=="CE": x=self.interpolate(x)
        if not self.v2: return m.Embedding(x)
        a=m.patchify(x).flatten(2)
        return (m.Embedding_encoder_CE if self.task=="CE" else m.Embedding_encoder)(a)

    def restore(self,x):
        t,h,w=self.grid
        if self.task=="CE": return x
        if self.task=="temporal":
            return torch.cat([x,self.m.mask_token.expand(len(x),self.n-self.k,-1)],1)
        a=x.reshape(len(x),t*h,self.keep,-1)
        mask=self.m.mask_token.expand(len(x),t*h,w-self.keep,-1)
        return torch.cat([a,mask],2).flatten(1,2)

    def readout(self,x):
        t,h,w=self.grid
        if self.task=="temporal":
            x=x[:,self.k:]
        if self.task=="fre":
            x=x.reshape(len(x),t*h,w,-1)[:,:,self.keep:].flatten(1,2)
            w-=self.keep
        y=self.m.decoder_pred(x)
        if self.v2:
            y=y.reshape(len(x),-1,2,4,4,4).permute(0,1,3,4,5,2).flatten(2)
        return unpack(y,4*h,4*w).contiguous()

    def __call__(self,x):
        m=self.m
        z=self.embed(x)+self.enc
        for b in m.blocks: z=b(z)
        z=self.restore(m.decoder_embed(m.norm(z)))+self.dec
        for b in m.decoder_blocks: z=b(z)
        return self.readout(m.decoder_norm(z))

def parity(p,x):
    m=p.m
    task=p.task
    t,h,w=p.grid
    full=x.new_zeros(len(x),2,4*t,4*h,4*w)
    if task=="CE":
        full[:,:,::4,:,::12]=x
        ratio=[4,1,12]
    else:
        full[:,:,:x.size(2),:,:x.size(4)]=x
        ratio=1-p.k/p.n
        # Preserve the original integer keep count under floating-point rounding.
        ratio=round(ratio,2) if abs(ratio-round(ratio,2))<1e-6 else ratio-1.e-8
    z,_,ids,shape,*_=m.forward_encoder(full,ratio,task,scale=[1]*3)
    z=m.forward_decoder(z,ids,task,input_size=shape,scale=[1]*3)
    if p.v2: z=z[0]
    raw=m.decoder_pred(z)
    if p.v2:
        raw=raw.view(len(x),-1,2,64).transpose(2,3).flatten(2)
    ref=unpack(raw,4*h,4*w)
    if task=="temporal": ref=ref[:,:,x.size(2):]
    if task=="fre": ref=ref[:,:,:,:,x.size(4):]
    y=p(x)
    delta=(ref-y).abs().max().item()
    torch.testing.assert_close(y,ref,atol=1.e-3,rtol=1.e-3)
    return delta

def features(x):
    power=x.square().mean((1,2,3,4)).clamp_min(1e-12)
    a=x.square().mean((1,3,4))
    return torch.stack([x.diff(dim=2).square().mean((1,2,3,4))/power if x.size(2)>1 else power*0,
        x.diff(dim=4).square().mean((1,2,3,4))/power,
        a.std(1,correction=0)/power,power],1)

def sweep(gen):
    v2=gen!="v1"
    models=v2models() if v2 else {s:load(s) for s in FAMILY}
    if not v2:
        datasets=[f"D{i}" for i in [17,18,*range(1,17)]]
    else:
        datasets=sorted(p.name for p in V2.iterdir() if (p/"X_test.pt").exists() and ("CE" in p.name)==(gen=="ce"))
    rows=[]
    with (OUT/f"{gen}_timing.csv").open("w",newline="") as ft,(OUT/f"{gen}_accuracy.csv").open("w",newline="") as fa:
        wt,wa=csv.writer(ft),csv.writer(fa)
        keys=["ds","task","mask","size"]
        wt.writerow(keys+["batch","i","us"])
        wa.writerow(keys+["T","H","W","visible","total","N","nmse","max_abs","enc","dec","width"])
        for ds in datasets:
            z=(torch.load(V2/ds/"X_test.pt",map_location="cpu",weights_only=True) if v2 else samples(ds)).cuda()
            tasks=[("temporal",.5),("fre",.5)]
            if gen=="v2":
                tasks=[("fre",.25)] if ds.startswith("Argos") else [("temporal",.25),("fre",.25)]
                if ds in ("D17","D18","D19"): tasks+=[("temporal",.5),("fre",.5)]
            if gen=="ce": tasks=[("CE",0.)]
            for task,ratio in tasks:
                x,t=split(z,task,ratio)
                f=features(x).cpu().numpy()
                host=x[:16].to(BF).cpu().pin_memory()
                scores=[]
                for size,m in models.items():
                    info=[ds,task,ratio,size]
                    # Always retain a pristine FP32 upstream instance.
                    import copy
                    delta=parity(Serving(m,z.shape,task,ratio,v2),x[:2])
                    model=copy.deepcopy(m)
                    model=model.to(BF) if v2 else make(model)
                    p=Serving(model,z.shape,task,ratio,v2)
                    y=torch.cat([p(batch) for batch in x.to(BF).split(16)])
                    err=window(y,t)
                    assert torch.isfinite(err).all()
                    scores.append(err.cpu().numpy())
                    wa.writerow(info+[*z.shape[2:],p.k,p.n,len(z),err.mean().item(),delta,
                                      len(m.blocks),len(m.decoder_blocks),m.embed_dim])
                    for b in BS:
                        ts=timing(p,host[:b],32)
                        wt.writerows([*info,b,i,us] for i,us in enumerate(ts))
                print(ds,task,ratio,np.mean(scores,axis=1),flush=True)
                rows.extend([ds,task,ratio,i,*v] for i,v in enumerate(np.column_stack([f,*scores])))
                ft.flush()
                fa.flush()
    with (OUT/f"{gen}_samples.csv").open("w",newline="") as fs:
        w=csv.writer(fs)
        w.writerow(["ds","task","mask","id","time_diff","freq_diff","power_cv","power",*models])
        w.writerows(rows)

if __name__=="__main__":
    torch.set_num_threads(4)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        sweep(sys.argv[1])
