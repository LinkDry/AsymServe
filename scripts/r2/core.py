"""Shared evaluation and latency primitives for round 02."""
import sys
import time
import csv
from pathlib import Path
import numpy as np
import torch
from assets import OUT, ASSET, SIZES

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import samples,load,prepare,Pathway,graph,unpack
BF=torch.bfloat16
BS=(1,4,8,16)
FAMILY=SIZES+["large"]

def window(y,t):
    return (y.float()-t).square().flatten(1).sum(1)/t.square().flatten(1).sum(1)

def noisy(x):
    torch.manual_seed(451)
    x=x.contiguous()
    return x + torch.randn_like(x)*(.01*x.square().mean((1,2,3,4),keepdim=True)).sqrt()

def make(m,mode="full"):
    return prepare(m,mode,True).eval().to(BF)

def timing(fn,host,reps=48):
    x=host.cuda()
    g,y=graph(lambda:fn(x))
    dst=torch.empty(y.shape,dtype=y.dtype,pin_memory=True)
    sync=torch.cuda.current_stream().synchronize
    ts=[]
    for i in range(reps+10):
        t=time.perf_counter_ns()
        x.copy_(host,non_blocking=True)
        g.replay()
        dst.copy_(y,non_blocking=True)
        sync()
        if i>=10: ts.append((time.perf_counter_ns()-t)/1000)
    return ts

def depth():
    z=samples("D17").cuda()
    host=noisy(z[:,:,:8])[:16].to(BF).cpu().pin_memory()
    from copy import copy
    import random
    models={s:make(load(s)) for s in FAMILY}
    jobs=[(s,len(m.blocks),4) for s,m in models.items()]
    jobs+=[(s,e,d) for s in ("base","small") for e in range(1,7) for d in range(1,5) if 3<=e+d<=7]
    random.Random(28).shuffle(jobs)
    with (OUT/"depth.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["size","enc","dec","batch","i","us"])
        for size,e,d in jobs:
            m=models[size]
            p=Pathway(m,z.shape)
            old=m.blocks,m.decoder_blocks
            m.blocks,m.decoder_blocks=m.blocks[:e],m.decoder_blocks[:d]
            med=[]
            for b in BS:
                ts=timing(p,host[:b])
                w.writerows([size,e,d,b,i,v] for i,v in enumerate(ts))
                med.append(round(float(np.median(ts)),1))
            m.blocks,m.decoder_blocks=old
            print(size,e,d,med,flush=True)
            f.flush()

if __name__=="__main__":
    torch.set_num_threads(4)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        depth()
