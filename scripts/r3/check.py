"""Offline audit. Rerun from the repository root."""
from pathlib import Path
import ast
import re
import pandas as pd
import numpy as np
from calibrate import OUT
from results import ID,DS,value

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-7)

def check(dir,runs):
    read=lambda name:pd.read_csv(dir/name)
    a=read("requests.csv.gz")
    b=read("batches.csv.gz")
    assert len(a)==runs*1000 and len(read("live_mem.csv.gz"))==runs
    assert not a.duplicated(ID+["id"]).any()
    assert (a["sample"]%2==1).all()
    assert (a.end>=a.arrival).all() and not b.duplicated(ID+["bid"]).any()
    assert (b.n.between(1,16)).all() and (b.finish>=b.launched).all()
    assert (a.groupby(["group","seed","rate","id"])[["ds","sample","slo","arrival"]].nunique()==1).all().all()
    z=a.merge(b,on=ID+["bid"],validate="m:1",suffixes=("","_batch"))
    assert len(z)==len(a) and (z.sent>=z.arrival-.0001).all()
    assert ((z.model_batch=="mixed")|(z.model_batch==z.model)).all()
    assert (z.end-z.finish).abs().max()<.00011
    counts=a.groupby(ID+["bid"]).size()
    assert (counts==b.set_index(ID+["bid"]).sort_index().n).all()
    assert (a.loc[a.policy=="asym"].query("ds==0 or ds==5").model!="base").all()
    if dir.name=="extra":
        pairs=a[a.policy.isin(["staticpool","static"])].pivot(index=["seed","rate","id"],columns="policy",values="model")
        assert (pairs.static==pairs.staticpool).all()
    a=a[a.id>=100].copy()
    a["lat"]=a.end-a.arrival
    a["argos"]=a.ds.isin([0,5])
    dt=np.take([0,500,500,500,1000,0],a.ds)
    err,expired=value(a,dt)
    a["miss"]=a.lat>a.slo
    a["eff"]=np.where(a.miss,1,err)
    assert np.isfinite(a.eff).all()
    v=a.groupby(ID)
    s=read("seeds.csv").set_index(ID).sort_index()
    close(s.eff,v.eff.mean())
    close(s.p99,v.lat.quantile(.99)/1000)
    close(s.miss,v.miss.mean())
    close(s.goodput,(1-v.miss.mean())*900e6/(v.end.max()-v.arrival.min()))
    print(dir,len(a),len(b),"valid")
def main():
    for p in Path("scripts/r3").glob("*.py"):
        ast.parse(p.read_text(encoding="utf8"))
    for folder in [OUT,Path(".")]:
        for link in re.findall(r'\]\(([^)]+)\)',(folder/"README.md").read_text(encoding="utf8")):
            if not link.startswith("https://"):assert (folder/link).exists(),link
    for name,n in [("lut",1056),("fresh",696)]:
        a=pd.read_csv(OUT/(name+".csv"))
        assert len(a)==40*n and (a.us>0).all()
        assert (a.groupby(["size","combo","batch","plan"]).size()==40).all()
        print(name,len(a))
    for name in ["parity","fresh_parity"]:
        a=pd.read_csv(OUT/(name+".csv"))
        assert a.rel_l2.max()<.06
    z=pd.read_csv(OUT/"selector.csv")
    assert z.groupby(["size","combo","batch"]).selected.sum().eq(1).all()
    assert pd.read_csv(OUT/"protocol.csv").ds.nunique()==15
    assert len(pd.read_csv(OUT/"frames.csv.gz"))==90000
    assert len(pd.read_csv(OUT/"zf.csv"))==1250
    check(OUT,264)
    check(OUT/"extra",72)
    print("Passed")
if __name__=="__main__":main()
