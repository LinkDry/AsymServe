"""Paced Poisson arrivals on a real GPU. Inputs are pinned before t=0."""
from bisect import bisect_right
from time import perf_counter_ns
import random
import torch
import numpy as np
import pandas as pd
from common import load, prepare, Pathway, samples, graph, OUT
from replay import arrivals, choose, read, BINS, DT, LIMIT, SLOS

def build(ds,shape,bmax,policies):
    cache={}
    for mode in set(policies)-{"switch"} | {"full","E3"}:
        m = load("small" if mode=="small" else "base")
        path = Pathway(prepare(m,mode,True).bfloat16(),shape)
        for b in BINS:
            if b>bmax:
                break
            x=torch.zeros(b,2,shape[2]//2,*shape[3:],device="cuda",dtype=torch.bfloat16)
            g,y=graph(lambda:path(x))
            cache[mode,b]=(x,g,y,path)
    return cache

def run(ds,policy,cap,rate,seed,med,cache,host,outputs):
    a=arrivals(rate,seed,len(host))
    sync=torch.cuda.current_stream().synchronize
    # Heat the active path, including host copies, before each trajectory.
    for k in range(32):
        b=2**(k%cap.bit_length())
        x,g,y,_=cache[choose(policy,ds,0.,b,med),b]
        x.copy_(host[:b],non_blocking=True)
        g.replay()
        outputs[:b].copy_(y,non_blocking=True)
        sync()
    i=0
    events=[]
    t0=perf_counter_ns()
    while i<len(a):
        now=(perf_counter_ns()-t0)*1.e-6
        if now<a[i]:
            continue
        j=bisect_right(a,now,i,min(i+cap,len(a)))
        b=1<<((j-i).bit_length()-1)
        mode=choose(policy,ds,now-a[i],b,med)
        x,g,y,_=cache[mode,b]
        x.copy_(host[i:i+b],non_blocking=True)
        g.replay()
        outputs[i:i+b].copy_(y,non_blocking=True)
        sync()
        end=(perf_counter_ns()-t0)*1.e-6
        events.append((i,b,mode,now,end))
        i+=b
    return pd.DataFrame([(k,a[k],now,end,b,m) for i,b,m,now,end in events for k in range(i,i+b)],
                        columns=["id","arrival_ms","dispatch_ms","end_ms","batch","mode"])

def main():
    torch.set_num_threads(4)
    _,med,_=read()
    random.seed(125)
    results=[]
    policies=["full","E3","switch","small"]
    for ds,cap,rates in [("D17",4,[800,1600,2000]),("D18",8,[1000,1500,1800])]:
        torch.manual_seed(451)
        z=samples(ds)
        obs,target=z.chunk(2,dim=2)
        obs=obs.contiguous().cuda()
        noisy=obs+torch.randn_like(obs)*(.01*obs.square().mean((1,2,3,4),keepdim=True)).sqrt()
        host=noisy.bfloat16().cpu().pin_memory()
        outputs=torch.empty_like(host,pin_memory=True)
        cache=build(ds,z.shape,cap,policies)
        tasks=[(r,s,p) for r in rates for s in (71,72,73) for p in policies]
        random.shuffle(tasks)
        for r,s,p in tasks:
            df=run(ds,p,cap,r,s,med,cache,host,outputs)
            df["latency"]=df.end_ms-df.arrival_ms
            df["step"]=np.ceil(df.latency/DT[ds]).astype(int)
            valid=df.latency<=LIMIT[ds]
            idx=torch.arange(len(df))
            k=torch.tensor(df.step.clip(1,target.size(2)).to_numpy())-1
            y=outputs[idx,:,k].float()
            t=target[idx,:,k]
            err=(y-t).square().sum((1,2,3))/t.square().sum((1,2,3))
            df["nmse"]=np.where(valid,err.numpy(),1.)
            df["expired"]=~valid
            print(ds,r,s,p,df.latency.quantile(.99),df.nmse.mean(),flush=True)
            results.append(df.assign(dataset=ds,cap=cap,rate=r,seed=s,policy=p))
        del cache
    all_rows=pd.concat(results,ignore_index=True)
    all_rows.to_csv(OUT/"live_requests.csv",index=False,float_format="%.9g")
    df=all_rows[all_rows.id>=100].copy()
    for s in SLOS:
        df[f"miss{s}"]=df.latency>s
    keys=["dataset","cap","rate","policy","seed"]
    a=df.groupby(keys).agg(p50=("latency","median"),p95=("latency",lambda x:x.quantile(.95)),
        p99=("latency",lambda x:x.quantile(.99)),nmse_zero=("nmse","mean"),expired=("expired","mean"),
        e3_share=("mode",lambda x:(x=="E3").mean()),**{f"miss{s}":(f"miss{s}","mean") for s in SLOS})
    a.to_csv(OUT/"live_seeds.csv",float_format="%.7g")
    a.groupby(keys[:-1]).mean().to_csv(OUT/"live.csv",float_format="%.7g")

if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main()
