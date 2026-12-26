"""Matched CUDA Graph service tests. Prepared pinned host groups in, results back."""
import csv
import faulthandler
import time
import copy
import random
import numpy as np
import torch
from torch.nn import functional as F
from core import BF,make,graph,load,samples,noisy,timing
from sweep import Serving,v2models,split,features
from assets import OUT,V2
from torch.nn.attention.varlen import varlen_attn

def blocks(layers,x):
    for layer in layers: x=layer(x)
    return x

def capture(func,x):
    g,y=graph(lambda:func(*x))
    return g,y

def runset(w,info,inputs,independent,extra,reps=300):
    print("begin",*info,flush=True)
    faulthandler.dump_traceback_later(40,exit=True)
    if "prefix" in extra:
        contiguous=torch.cat(inputs).cuda()
        xs=list(contiguous.chunk(2))
    else:
        xs=[h.cuda() for h in inputs]
    plans={}
    main=torch.cuda.current_stream()
    other=torch.cuda.Stream()
    a=capture(independent[0],[xs[0]])
    # Capture on different streams for separate library workspaces.
    torch.cuda.synchronize()
    with torch.cuda.stream(other):
        b=capture(independent[1],[xs[1]])
    torch.cuda.synchronize()
    ref=(a[1].clone(),b[1].clone())
    plans["serial"]=([a[0],b[0]],(a[1],b[1]))
    plans["dual"]=plans["serial"]
    # A single split graph controls for Python replay count.
    def pair(x,y): return independent[0](x),independent[1](y)
    for tag,fn in {"split_graph":pair,**extra}.items():
        try:
            g,ys=capture(fn,xs)
            plans[tag]=([g],ys)
        except (RuntimeError,NotImplementedError) as e:
            if tag!="varlen": raise
            print("varlen unavailable",str(e)[:300],flush=True)
    dest=[torch.empty_like(y,device="cpu",pin_memory=True) for y in ref]
    errors={}
    for tag,(gs,ys) in plans.items():
        for g in gs: g.replay()
        errors[tag]=max(float((y.float()-r).norm()/r.float().norm()) for y,r in zip(ys,ref))
        assert errors[tag]<.06,(info,tag,errors[tag])
    main.synchronize()
    def step(tag):
        gs,ys=plans[tag]
        start=time.perf_counter_ns()
        if tag=="dual":
            # Independent input, graph and output on each stream. No inter-stream waits.
            for i,stream in enumerate((main,other)):
                with torch.cuda.stream(stream):
                    xs[i].copy_(inputs[i],non_blocking=True)
                    gs[i].replay()
                    dest[i].copy_(ys[i],non_blocking=True)
            torch.cuda.synchronize()
        else:
            for x,h in zip(xs,inputs): x.copy_(h,non_blocking=True)
            for g in gs: g.replay()
            for d,y in zip(dest,ys): d.copy_(y,non_blocking=True)
        if tag!='dual': main.synchronize()
        return (time.perf_counter_ns()-start)/1e3
    tags=list(plans)
    obs={t:[] for t in tags}
    for tag in tags:
        print('warm',tag,flush=True)
        for _ in range(12): step(tag)
        for dst,y in zip(dest,ref):
            assert float((dst.float()-y.cpu().float()).norm()/y.float().cpu().norm())<.06
    for r in range(6):
        random.shuffle(tags)
        for tag in tags:
            for i in range(reps//6):
                val=step(tag)
                obs[tag].append(val)
                w.writerow([*info,tag,r,i,val,errors[tag]])
    faulthandler.cancel_dump_traceback_later()
    print(*info,{t:int(np.median(v)) for t,v in obs.items()},flush=True)

def shared(p,b,join):
    m=p.m
    # Write decoder projections directly into preallocated row slices.
    buf=torch.empty(2*b,p.k,m.embed_dim,dtype=BF,device="cuda")
    def decode(z):
        z=p.restore(m.decoder_embed(m.norm(z)))+p.dec
        return p.readout(m.decoder_norm(blocks(m.decoder_blocks,z)))
    def run(a,c):
        # a and c are adjacent views in the same allocation.
        x=a.as_strided((2*b,*a.shape[1:]),a.stride())
        z=blocks(m.blocks[:3],p.embed(x)+p.enc)
        u,v=z[:b],blocks(m.blocks[3:],z[b:])
        if not join: return decode(u),decode(v)
        for src,sl in ((u,buf[:b]),(v,buf[b:])):
            torch.addmm(m.decoder_embed.bias,m.norm(src).flatten(0,1),
                        m.decoder_embed.weight.T,out=sl.flatten(0,1))
        out=p.readout(m.decoder_norm(blocks(m.decoder_blocks,p.restore(buf)+p.dec)))
        return out[:b],out[b:]
    return run

def mixed(paths,b,kind):
    m=paths[0].m
    def stack(ls,lens):
        maxlen=max(lens)
        lengths=[n for n in lens for _ in range(b)]
        cu=torch.tensor([0,*np.cumsum(lengths)],dtype=torch.int32,device="cuda")
        mask=(torch.arange(maxlen,device="cuda")[None,:] <
              torch.tensor(lengths,device="cuda")[:,None])[:,None,None,:]
        def run(parts):
            if kind=="equal":
                assert lens[0]==lens[1]
                return blocks(ls,torch.cat(parts,0)).chunk(2)
            pad=kind=="padded"
            if pad:
                x=torch.cat([F.pad(a,(0,0,0,maxlen-n)) for a,n in zip(parts,lens)],0)
            else:
                x=torch.cat([a.flatten(0,1) for a in parts],0)
            def separate(y):
                return [z.view(b,n,*y.shape[1:]) for z,n in zip(y.split([b*l for l in lens]),lens)]
            for layer in ls:
                a=layer.attn
                heads=a.num_heads if hasattr(a,"num_heads") else a.heads
                z=layer.norm1(x)
                q,k,v=[proj(z).unflatten(-1,(heads,-1)) for proj in (a.q,a.k,a.v)]
                if pad:
                    out=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                                                      attn_mask=mask).transpose(1,2)
                elif kind=="varlen":
                    out=varlen_attn(q,k,v,cu,cu,maxlen,maxlen)
                else:
                    out=torch.cat([F.scaled_dot_product_attention(qi.transpose(1,2),ki.transpose(1,2),
                            vi.transpose(1,2)).transpose(1,2).flatten(0,1)
                            for qi,ki,vi in zip(separate(q),separate(k),separate(v))])
                x=x+a.proj(out.flatten(-2))
                x=x+layer.mlp(layer.norm2(x))
            if pad: return [z[:,:n] for z,n in zip(x.chunk(2),lens)]
            return separate(x)
        return run
    enc=stack(m.blocks,[p.k for p in paths])
    dec=stack(m.decoder_blocks,[p.n for p in paths])
    def run(*inputs):
        parts=enc([p.embed(x)+p.enc for x,p in zip(inputs,paths)])
        parts=dec([p.restore(m.decoder_embed(m.norm(z)))+p.dec for z,p in zip(parts,paths)])
        return tuple(p.readout(m.decoder_norm(z)) for p,z in zip(paths,parts))
    return run

def main():
    torch.set_num_threads(4)
    random.seed(451)
    with (OUT/"runtime.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["gen","mix","batch","plan","rep","i","us","rel_l2"])
        for v2 in (False,True):
            gen="v2" if v2 else "v1"
            models=v2models() if v2 else {s:make(load(s)) for s in ("tiny","little","small","base")}
            for m in models.values(): m.to(BF)
            def get(ds):
                z=torch.load(V2/ds/"X_test.pt",weights_only=True) if v2 else samples(ds)
                z=z[:16].cuda()
                x,_=split(z,"temporal",.25 if v2 else .5)
                return z.shape,x.to(BF).cpu().pin_memory()
            def path(m,shape): return Serving(m,shape,"temporal",.25 if v2 else .5,v2)
            shape,x=get("D17")
            base=models["base"]
            slow=path(base,shape)
            shallow=copy.deepcopy(base)
            shallow.blocks=shallow.blocks[:3]
            for total in (4,8,16):
                b=total//2
                for name,fast in [("E3",shallow),("small",models["small"]),("tiny",models["tiny"])]:
                    extra={}
                    if name=="E3":
                        extra={"prefix":shared(slow,b,False),"prefix_merge":shared(slow,b,True)}
                    runset(w,[gen,name+"+base",total],[x[:b],x[b:total]],[path(fast,shape),slow],extra)
                    f.flush()
            for left,right in ([("D17","D18"),("RM_070703","D18")] if v2 else [("D17","D8"),("D17","D3")]):
                a,xa=get(left)
                c,xc=get(right)
                paths=[path(base,a),path(base,c)]
                for total in (4,8,16):
                    b=total//2
                    versions=["padded","bucket"]
                    if paths[0].k==paths[1].k: versions+=["equal"]
                    else: versions+=["varlen"]
                    extra={tag:mixed(paths,b,tag) for tag in versions}
                    runset(w,[gen,left+"+"+right,total],[xa[:b],xc[:b]],paths,extra)
                    f.flush()

if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
