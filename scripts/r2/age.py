"""Repeat the round 01 D17 1600/s trajectory with fixed official and KD candidates."""
import sys,random,csv
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from assets import OUT,ASSET
from core import graph,make,BF,Pathway,load,prepare,samples,window,noisy
from distill import truncate,PROBES
from live import run

def main(extra=False):
    torch.set_num_threads(4)
    z=samples("D17").cuda()
    x,t=z.chunk(2,2)
    host=noisy(x).to(BF).cpu().pin_memory()
    result=torch.empty_like(host,pin_memory=True)
    jobs={s:make(load(s)) for s in ["tiny","little","small","base"]}
    for s,e,d in PROBES:
        m=truncate(prepare(load(s),"full",True),e,d,"protected")
        m.load_state_dict(torch.load(ASSET/f"r2_{s}_{e}_{d}_protected.pth",weights_only=True))
        jobs[f"{s}_{e}_{d}"]=m.to(BF)
    prefix="live"
    if extra:
        prefix="matched_live"
        m=truncate(prepare(load("small"),"full",True),3,2,"protected")
        m.load_state_dict(torch.load(ASSET/"r2_small_3_2_keep14.pth",weights_only=True))
        jobs={"tiny":jobs["tiny"],"little":jobs["little"],"keep14":m.to(BF)}
    cache={}
    rows=[]
    for name,m in jobs.items():
        p=Pathway(m,z.shape)
        for b in (1,2,4):
            buf=host[:b].cuda()
            g,y=graph(lambda:p(buf))
            cache[name,b]=buf,g,y,p
    ordered=[(s,name) for s in (71,72,73) for name in jobs]
    random.Random(101).shuffle(ordered)
    for seed,name in ordered:
        df=run("D17",name,4,1600,seed,{},cache,host,result)
        lat=df.end_ms-df.arrival_ms
        k=torch.tensor(np.ceil(lat/.5).to_numpy().astype("int64"),device="cuda").clamp(1,8)-1
        idx=torch.arange(len(t),device="cuda")
        err=window(result.cuda()[idx,:,k],t[idx,:,k]).cpu().numpy()
        rows.append(df.assign(seed=seed,latency=lat,nmse=np.where(lat>4.,1.,err),miss=lat>4.))
    all_rows=pd.concat(rows)
    all_rows.to_csv(OUT/f"{prefix}_requests.csv",index=False,float_format="%.9g")
    a=all_rows[all_rows.id>=100].groupby(["mode","seed"]).agg(
        p95=("latency",lambda x:x.quantile(.95)),p99=("latency",lambda x:x.quantile(.99)),
        miss=("miss","mean"),nmse=("nmse","mean"))
    a.to_csv(OUT/f"{prefix}_seeds.csv")
    print(a.groupby("mode").mean())
if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        main("--matched" in sys.argv)
