"""Discrete-event replay using empirical graph wall samples. No GPU required."""
from pathlib import Path
from bisect import bisect_right
import numpy as np
import pandas as pd

OUT = Path("reports/01")
DT = {"D17":.5,"D18":1.}
LIMIT = {"D17":4,"D18":12}
SLOS = [1,2,3,4,6,8,12]
RATES = {"D17":[400,800,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3400,4000],
         "D18":[300,600,800,1000,1100,1200,1300,1400,1500,1600,1700,1800,2000,2200,2600]}
BINS = (1,2,4,8,16,32)
POLICIES = ["full","E5","E4","E3","D3","D2","D1","E3D1","small","switch"]

def read():
    t = pd.read_csv(OUT/"timing.csv")
    c = pd.read_csv(OUT/"horizons.csv")
    t = t[(t.method=="graph") & (t.backend=="sdpa") & (t.dtype=="bf16")].copy()
    c = c[(c.backend=="sdpa") & (c.dtype=="bf16")].copy()
    for x in (t,c):
        x.loc[x["size"]=="small","mode"]="small"
    samples = {k:g.wall_ms.to_numpy() for k,g in t.groupby(["dataset","mode","batch"])}
    medians = {k:np.median(a) for k,a in samples.items()}
    curves = {k:g.sort_values("step")[["aligned","fixed_first"]].to_numpy()
              for k,g in c.groupby(["dataset","mode"])}
    return samples,medians,curves

def arrivals(rate,seed,n):
    return np.random.default_rng(seed).exponential(1000/rate,n).cumsum()

def choose(policy,ds,oldest_wait,b,medians):
    # Batch-wide switch. Fixed, independent of actual future service samples.
    if policy=="switch":
        if oldest_wait + medians[ds,"full",b] > LIMIT[ds]*.60:
            return "E3"
        return "full"
    return policy

def score(ds,lat,mode,curves):
    step = np.maximum(1,np.ceil(lat/DT[ds]).astype(int))
    valid = lat <= LIMIT[ds]
    loss = np.ones((len(lat),2))  # expired -> explicit zero-channel fallback
    for m in np.unique(mode):
        idx = (mode==m)&valid
        loss[idx] = curves[ds,m][step[idx]-1]
    return dict(p50=np.median(lat),p95=np.percentile(lat,95),p99=np.percentile(lat,99),
                expired=1-valid.mean(),nmse_zero=loss[:,0].mean(),fixed_zero=loss[:,1].mean(),
                covered_nmse=loss[valid,0].mean() if valid.any() else np.nan,
                **{f"miss{s}":(lat>s).mean() for s in SLOS})

def replay(ds,cap,rate,seed,policy,lookup,n=3600,warm=400):
    times,med,curves=lookup
    a=arrivals(rate,seed,n)
    choices=np.random.default_rng(seed+4000).integers(0,120,n)
    lat=np.empty(n)
    modes=np.empty(n,dtype="U8")
    i=count=0
    end=0.
    while i<n:
        now=max(a[i],end)
        stop=bisect_right(a,now,i,min(i+cap,n))
        b=1<<((stop-i).bit_length()-1)  # largest measured bucket <= pending
        m=choose(policy,ds,now-a[i],b,med)
        end=now+times[ds,m,b][choices[count]]
        lat[i:i+b]=end-a[i:i+b]
        modes[i:i+b]=m
        i+=b
        count+=1
    return dict(dataset=ds,cap=cap,rate=rate,seed=seed,policy=policy,avg_batch=n/count,
                e3_share=(modes[warm:]=="E3").mean(),tail_backlog_ms=end-a[-1],
                **score(ds,lat[warm:],modes[warm:],curves))

if __name__=="__main__":
    tables=read()
    assert all(len(v)==120 for v in tables[0].values())
    raw=pd.DataFrame([replay(ds,b,r,s,m,tables) for ds in DT for b in (1,4,8,16,32)
                      for r in RATES[ds] for s in (41,42,43) for m in POLICIES])
    raw.to_csv(OUT/"replay_seeds.csv",index=False,float_format="%.7g")
    groups=raw.groupby(["dataset","cap","rate","policy"])
    result=groups.mean().drop(columns="seed")
    for col in ["nmse_zero","p99"]:
        result[col+"_min"]=groups[col].min()
        result[col+"_max"]=groups[col].max()
    result.to_csv(OUT/"replay.csv",float_format="%.7g")
