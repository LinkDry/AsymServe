from analyze import *
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from asset_audit import check_archive_hash
import hashlib, json, bisect, re, ast
D=Path("reports/03_6")
def check(mode):
    test=mode=="test"
    cfg=json.loads((D/"frozen.json").read_text()) if test else {}
    root=D/mode
    read=lambda f:pd.read_csv(root/(f+".csv.gz"),low_memory=False)
    o=pd.read_csv(root/"order.csv")
    a=read("requests")
    b=read("batches")
    d=read("decisions")
    mem=read("mem")
    assert mem[K].equals(o[K])
    assert not o.duplicated(K).any()
    assert len(a)==1000*len(o)
    assert (a["sample"]%2==int(test)).all()
    assert np.array_equal(a.id,np.tile(np.arange(1000),len(o)))
    assert (a.end>=a.arrival).all()
    for g,t in [("B2",1000),("P2",2000)]:assert (a[a.group==g].arrival%t==0).all()
    assert (a[a.group=="P2"].slo==5000).all()
    assert (a.groupby(["group","rate","seed","id"])[["arrival","sample","ds","slo"]].nunique()==1).all().all()
    key=K+["bid"]
    j=a.merge(b[key+["sent","finish","model"]],on=key,validate="m:1",suffixes=("","_batch"))
    assert len(j)==len(a) and (j.end-j.finish).abs().max()<.00006 and (j.sent>=j.arrival-.0001).all()
    assert (j.model.eq(j.model_batch)|j.model_batch.eq("mixed")).all()
    del j
    assert (a.groupby(key).size()==b.set_index(key).sort_index().n).all()
    bd=b.merge(d,on=key,validate="1:1")
    assert len(bd)==len(d)
    assert (bd["tail"]>=bd.host).all()
    assert ((bd.pred+bd["tail"]-bd.host<=bd.slack)==bd.feasible).all()
    assert (bd.loc[bd.pressure==1,"bypass"]==1).all()
    assert (bd.loc[(bd.feasible==0)|(bd.bypass==1),"model"]=="little").all()
    split=bd[bd.plan=="pair"]
    assert split.policy.isin(["gate","gateDual"]).all() and (split.conflict==1).all()
    assert (split.n==2).all() and (split.feasible==1).all() and (split.margin>0).all()
    assert (bd[bd.policy=="shape"].combo.str.len()==1).all()
    for p,path in [("dual","dual"),("gateDual","dual"),("pad","pad")]:
        assert bd[(bd.policy==p)&(bd.combo.str.len()>1)].plan.isin([path,"pair"]).all()
    if test:
        assert len(o)==cfg["jobs"]
        assert set(o.seed)==set(cfg["test"]) and not set(cfg["test"])&set(cfg["development"])
        assert (o.groupby(J).rep.nunique()==3).all() and (o.groupby(L).seed.nunique()==6).all()
        assert hashlib.sha256(json.dumps(o.values.tolist()).encode()).hexdigest()==cfg["order_digest"]
        for p,h in cfg["sha256_lf"].items():
            check_archive_hash(p,hashlib.sha256(Path(p).read_bytes().replace(b"\r\n",b"\n")).hexdigest(),h)
        for field,threshold in [("B1","high_async"),("B2","high_sync"),("P2","high_sync")]:
            v=bd[bd.group==field]
            assert ((v.sustained>=cfg["config"][threshold])==v.pressure).all()
        verify_head(a,bd)
    a=a[a.id>=100].copy()
    a["lat"]=a.end-a.arrival
    a["miss"]=a.lat>a.slo
    a["tightlat"]=a.lat.where(a.slo==2000)
    dt=np.take([0,500,500,500,1000,0],a.ds)
    step=np.where(dt,np.ceil(a.lat/np.maximum(dt,1)),0).astype(int)
    v=a[["window","k1","k2","k3","k4"]].values[np.arange(len(a)),step.clip(0,4)]
    a["eff"]=np.where(a.miss|(step>4),1,v)
    assert np.isfinite(a.eff).all()
    s=pd.read_csv(root/"runs.csv").set_index(K).sort_index()
    g=a.groupby(K)
    for u,v in [(s.eff,g.eff.mean()),(s.p99,g.lat.quantile(.99)/1000),(s.tight99,g.tightlat.quantile(.99)/1000),
                (s.miss,g.miss.mean()),(s.goodput,(1-g.miss.mean())*900e6/(g.end.max()-g.arrival.min()))]:
        np.testing.assert_allclose(u,v,rtol=1e-6,atol=1e-7)
    z=pd.read_csv(root/"results.csv").set_index(L).sort_index()
    for field in ["eff","miss","p99","tight_miss","tight99","goodput"]:
        np.testing.assert_allclose(s[field].groupby(level=J).median().groupby(level=L).mean(),z[field],rtol=1e-6)
    print(mode,len(o),len(a),len(b),len(bd),len(split),"PASS",flush=True)
def verify_head(a,bd):
    grouped={k:v for k,v in bd.groupby(K)}
    for k,t in a.groupby(K):
        if k not in grouped:continue
        deadline=t.arrival+np.minimum(t.slo,np.take([5000,2000,2000,2000,4000,5000],t.ds))
        order=list(zip(deadline,t.arrival+t.slo,t.id))
        members=[[] for _ in range(t.bid.max()+1)]
        for i,v in enumerate(t.bid):members[v].append(i)
        queue=[]
        incoming=done=0
        for z in grouped[k].itertuples():
            while incoming<done+z.pending:
                bisect.insort(queue,order[incoming])
                incoming+=1
            ids=members[z.bid]
            assert queue[0][2] in ids
            if z.policy!="shape" and z.pending<=4:
                assert max(order[i][:2] for i in ids)==queue[z.n-1][:2]
            for i in ids:queue.remove(order[i])
            done+=len(ids)
        assert not queue and done==1000
if __name__=="__main__":
    for p in Path("scripts/r36").glob("*.py"):ast.parse(p.read_text(encoding="utf8"))
    assert (pd.read_csv(D/"calibration.csv.gz")["sample"]%2==0).all()
    assert len(pd.read_csv(D/"split_time.csv"))==1280
    for mode in sys.argv[1:]:
        if mode=="links":
            for p in [Path("README.md"),D/"README.md"]:
                for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding="utf8")):
                    assert link.startswith("https://") or (p.parent/link).exists(),link
            print("links PASS")
        else:check(mode)
