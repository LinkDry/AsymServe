"""Round 3.7 primary scoring never credits a shed. Offline LNO is a separate column."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
D=Path("reports/03_7")
C=Path("reports/03_6")
K=["group","rate","policy","seed","rep"]
J=K[:-1]
L=J[:-1]
SCENES=["Argos_43","D19","D17","RM_070703","D18","Argos_56"]
def save(z,path):
    z.to_csv(path,index=False,float_format="%.10g")

def labels(a):
    dt=np.take([0,500,500,500,1000,0],a.ds)
    a["scene"]=np.take(SCENES,a.ds)
    a["lat"]=(a.end-a.arrival)/1000
    a["shed"]=a.model=="shed"
    a["late"]=(a.end-a.arrival)>a.slo
    a["miss"]=a.shed|a.late
    a["tight"]=a.slo<5000
    a["temporal"]=dt>0
    a["k"]=np.where(dt,np.maximum(1,np.ceil((a.end-a.arrival)/np.maximum(1,dt))),0).astype(int)
    a["expired"]=a.k>4
    a["invalid"]=a.miss|a.expired
    e=a["window k1 k2 k3 k4".split()].values[np.arange(len(a)),a.k.clip(0,4)]
    a["eff"]=np.where(a.invalid,1.,e)
    assert np.isfinite(a.eff).all()
    a["aux"]=a.eff
    a["fallback"]=a.shed&a.temporal
    a["in_frame"]=a.fallback&~a.expired
    lno=pd.read_csv(C/"lno.csv.gz").set_index(["ds","sample"])
    idx=a.in_frame
    v=a[idx]
    x=lno.loc[list(zip(v.scene,v["sample"]))].values
    a.loc[idx,"aux"]=x[np.arange(len(v)),v.k.values-1]
    a["fresh"]=((~a.shed)&(~a.expired)).astype(float).where(a.temporal)
    a["fresh_aux"]=(~a.expired).astype(float).where(a.temporal)
    a["fresh_slo"]=(~a.invalid).astype(float).where(a.temporal)
    a["phys_loss"]=(a.shed|a.expired)&a.temporal
    a["gpu_expired"]=(~a.shed)&a.expired
    a["tight_miss"]=a.miss.astype(float).where(a.tight)
    a["tight_eff"]=a.eff.where(a.tight)
    a["tight_lat"]=a.lat.where(a.tight)
    a["gpu_lat"]=a.lat.where(~a.shed)
    a["time_nmse"]=a.eff.where(a.temporal)
    a["time_aux"]=a.aux.where(a.temporal)
    a["arg_base"]=(a.model=="base").astype(float).where(~a.temporal)
    for m in ("little","small","base"):a[m]=(a.model==m).astype(float)
    return a

def scores(a):
    g=a.groupby(K)
    r=g["eff aux miss late shed invalid expired gpu_expired phys_loss fallback in_frame fresh fresh_aux fresh_slo tight_miss tight_eff time_nmse time_aux arg_base little small base".split()].mean()
    r["n"]=g.size()
    assert (r.n==900).all()
    for k in ("shed","miss","tight","tight_miss","fallback","in_frame","gpu_expired","invalid"):
        r[k+"_n"]=g[k].sum()
    for p in [.5,.95,.99]:r["p"+str(int(100*p))]=g.lat.quantile(p)
    r["tight99"]=g.tight_lat.quantile(.99)
    r["gpu99"]=g.gpu_lat.quantile(.99)
    r["elapsed"]=(g.end.max()-g.arrival.min())/1e6
    r["gpu_rps"]=(r.n-r.shed_n)/r.elapsed
    r["goodput"]=(r.n-r.miss_n)/r.elapsed
    r["valid_rps"]=(r.n-r.invalid_n)/r.elapsed
    r["pass99"]=(r.miss<=.01).astype(int)
    r["tightpass"]=(r.tight_miss<=.01).astype(float).where(r.tight_n>0)
    return r.reset_index()
