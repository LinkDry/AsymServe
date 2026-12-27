"""Validate raw measurements and reconstruct the effective-deadline head independently."""
import pandas as pd
import numpy as np
import re, ast, json, hashlib, bisect
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from asset_audit import check_archive_hash
from analyze import D,K

def verify(mode,n):
    root=D/mode
    read=lambda name:pd.read_csv(root/(name+".csv.gz"))
    req=read("requests")
    b=read("batches")
    d=read("decisions")
    key=K+["bid"]
    assert len(req)==1000*n and len(read("mem"))==n
    assert not req.duplicated(K+["id"]).any()
    assert not b.duplicated(key).any()
    assert not d.duplicated(key).any()
    assert (req["sample"]%2==int(mode=="test")).all()
    assert (req.groupby(["group","rate","seed","id"])[["slo","ds","sample","arrival"]].nunique()==1).all().all()
    assert set(req.seed)<=set(json.loads((D/"frozen.json").read_text())["test" if mode=="test" else "calibration"])
    assert (req.loc[req.group=="B2","arrival"]%1000==0).all()
    assert (req.end>=req.arrival).all()
    j=req.merge(b,on=key,suffixes=("","_batch"),validate="m:1")
    assert len(j)==len(req) and (j.end-j.finish).abs().max()<=.00006
    assert (j.sent>=j.arrival-.0001).all() and (j.finish>=j.launched).all()
    assert (j.model.eq(j.model_batch)|j.model_batch.eq("mixed")).all()
    assert (req.groupby(key).size()==b.set_index(key).sort_index().n).all()
    bd=b.merge(d,on=key,validate="1:1")
    assert len(bd)==len(d)
    assert ((bd.pred<=bd.slack)==bd.feasible).all()
    assert (bd.loc[bd.bypass==1,"model"]=="little").all()
    assert (bd.loc[bd.feasible==0,"model"]=="little").all()
    pair=bd[bd.plan=="pair"]
    assert (pair.policy=="gate").all() and (pair.conflict==1).all() and (pair.margin>0).all()
    assert (pair.feasible==1).all() and (pair.n==2).all()
    if mode=="test":
        assert (req.groupby(K[:-1]).seed.nunique()==5).all()
        # Depth at tick plus already dispatched count identifies all admitted IDs.
        grouped={k:v for k,v in bd.groupby(K)}
        for k,t in req.groupby(K):
            if k not in grouped:continue
            assert np.array_equal(t.id,np.arange(1000))
            deadlines=t.arrival+np.minimum(t.slo,np.take([5000,2000,2000,2000,4000,5000],t.ds))
            order=list(zip(deadlines,t.arrival+t.slo,t.id))
            membership=[[] for _ in range(t.bid.max()+1)]
            for i,v in enumerate(t.bid):membership[v].append(i)
            queue=[]
            incoming=done=0
            for z in grouped[k].itertuples():
                while incoming<done+z.pending:
                    bisect.insort(queue,order[incoming])
                    incoming+=1
                ids=membership[z.bid]
                assert queue[0][2] in ids
                if z.policy!="shape" and (z.policy=="strict" or z.pending<=4):
                    assert max(order[i][:2] for i in ids)==queue[z.n-1][:2]
                for i in ids:queue.remove(order[i])
                done+=len(ids)
            assert done==1000 and not queue
        a=req[req.id>=100].copy()
        a["lat"]=a.end-a.arrival
        a["miss"]=a.lat>a.slo
        a["fast"]=a.lat.where(a.slo==2000)
        dt=np.take([0,500,500,500,1000,0],a.ds)
        step=np.where(dt,np.ceil(a.lat/np.maximum(dt,1)),0).astype(int)
        v=a[["window","k1","k2","k3","k4"]].values[np.arange(len(a)),step.clip(0,4)]
        a["eff"]=np.where(a.miss|(step>4),1,v)
        assert np.isfinite(a.eff).all()
        s=pd.read_csv(root/"seeds.csv").set_index(K).sort_index()
        g=a.groupby(K)
        for u,v in [(s.eff,g.eff.mean()),(s.p99,g.lat.quantile(.99)/1000),(s.tight99,g.fast.quantile(.99)/1000),
                    (s.miss,g.miss.mean()),(s.goodput,(1-g.miss.mean())*900e6/(g.end.max()-g.arrival.min()))]:
            np.testing.assert_allclose(u,v,rtol=1e-6,atol=1e-7)
    print(mode,len(req),len(b),len(d),len(pair))

def main():
    for p in Path("scripts/r35").glob("*.py"):ast.parse(p.read_text(encoding="utf-8"))
    cfg=json.loads((D/"frozen.json").read_text())
    for p,h in cfg["sha256_lf"].items():
        check_archive_hash(p,hashlib.sha256(Path(p).read_bytes().replace(b"\r\n",b"\n")).hexdigest(),h)
    assert not set(cfg["calibration"])&set(cfg["test"])
    assert (pd.read_csv(D/"calibration.csv.gz")["sample"]%2==0).all()
    assert len(pd.read_csv(D/"split_time.csv"))==1280
    for mode,n in [("cost",4),("pilot",30),("fill",35),("test",cfg["jobs"])]:verify(mode,n)
    for p in [D/"README.md",Path("README.md")]:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding="utf-8")):
            if not link.startswith("https://"):assert (p.parent/link).exists(),link
    print("PASS")
if __name__=="__main__":main()
