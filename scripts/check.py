"""Independent consistency checks, paired in-window errors, strongest grid points."""
from pathlib import Path
import numpy as np
import pandas as pd

out=Path("reports/01")
read=lambda name:pd.read_csv(out/f"{name}.csv")
t=read("latency")
assert len(t)==378 and t.median_ms.min()>0
assert len(read("timing"))==45360 and len(read("segments"))==30960
s=read("shares")
assert len(s)==36
assert np.allclose(s.enc_pct+s.dec_pct+s["embed"]+s.readout+s.restore,100,atol=.0001)
a=read("accuracy")
parity=a[a.backend=="upstream"]
assert len(a)==40 and len(parity)==6 and (parity.fp32_max_abs==0).all()
h=read("horizons")
assert len(h)==340 and h.aligned.min()>0
merge=read("merge")
assert len(merge)==1500 and merge.gpu_us.min()>0 and merge.wall_us.min()>0
q=read("replay_seeds")
assert len(q)==4500
for data in [q,read("live_seeds")]:
    assert data.p99.ge(data.p95).all() and data.p95.ge(data.p50).all()
    misses=data[["miss1","miss2","miss3","miss4","miss6","miss8","miss12"]]
    assert (np.diff(misses,axis=1)<=0).all()
    assert np.allclose(data.expired,np.where(data.dataset=="D17",data.miss4,data.miss12))
    assert data.nmse_zero.ge(data.expired).all()
live=read("live_requests")
assert len(live)==72000 and live.nmse.notna().all()
assert np.allclose(live.end_ms-live.arrival_ms,live.latency,atol=1e-5)
assert (live.dispatch_ms>=live.arrival_ms-1.e-5).all()
assert (live.batch<=live.cap).all() and live.batch.isin([1,2,4,8]).all()
assert (live.loc[live.expired,"nmse"]==1).all()
live=live[live.id>=100]
pair=[]
for (ds,r,seed),g in live.groupby(["dataset","rate","seed"]):
    z=g.pivot(index="id",columns="policy",values="arrival_ms")
    assert (z.nunique(axis=1)==1).all()
    valid=~g.pivot(index="id",columns="policy",values="expired")
    losses=g.pivot(index="id",columns="policy",values="nmse")
    for m in ("E3","switch","small"):
        ids=valid.full & valid[m]
        pair.append([ds,r,seed,m,ids.sum(),losses.full[ids].mean(),losses[m][ids].mean()])
pd.DataFrame(pair,columns=["dataset","rate","seed","policy","common_n","full_nmse","alt_nmse"]).to_csv(
    out/"paired.csv",index=False,float_format="%.7g")
# Require simultaneous improvement in every paired seed, including SLO.
k=["dataset","cap","rate","seed"]
p=q[q.policy=="switch"].merge(q[q.policy=="full"],on=k,suffixes=("_s","_f"))
records=[]
for ds in ["D17","D18"]:
    x=p[p.dataset==ds].copy()
    for cutoff in ([1,2,3,4] if ds=="D17" else [2,4,6,8,12]):
        col=f"miss{cutoff}"
        x["gain_nmse"]=x.nmse_zero_f-x.nmse_zero_s
        x["gain_miss"]=x[col+"_f"]-x[col+"_s"]
        x["gain_p99"]=x.p99_f-x.p99_s
        x["joint"]=(x.gain_nmse>0)&(x.gain_miss>0)&(x.gain_p99>0)
        g=x.groupby(["cap","rate"])
        summary=g[["gain_nmse","gain_miss","gain_p99","expired_f","expired_s"]].mean()
        summary["wins"]=g.joint.sum()
        records.append(summary.reset_index().assign(dataset=ds,slo_ms=cutoff))
pd.concat(records).to_csv(out/"joint.csv",index=False,float_format="%.7g")
print("Verified timing, segment, parity, merge, replay and live records")
