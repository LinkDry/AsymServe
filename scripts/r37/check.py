"""Independent reconstruction of queues, exclusive execution vs shed, deadlines and scores."""
from analyze import *
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from asset_audit import check_archive_hash
import hashlib, ast, bisect, re
manifest=json.loads((D/"frozen.json").read_text(encoding="utf8"))

def structural():
    for p in Path("scripts/r37").glob("*.py"):ast.parse(p.read_text(encoding="utf8"))
    for p,h in manifest["sha256_lf"].items():
        check_archive_hash(p,hashlib.sha256(Path(p).read_bytes().replace(b"\r\n",b"\n")).hexdigest(),h)
    assert not set(manifest["development"])&set(manifest["test"])
    o=pd.read_csv(R/"order.csv")
    assert hashlib.sha256(json.dumps(o.values.tolist()).encode()).hexdigest()==manifest["order_digest"]
    assert not o.duplicated(K).any()
    assert len(o)==manifest["jobs"]
    assert (o.groupby(J).rep.nunique()==3).all()
    assert (o.groupby(L).seed.nunique()==6).all()
    for _,v in o.groupby(["group","rate","seed","rep"]):
        assert (v.index.max()-v.index.min()+1)==len(v)
    print("Frozen code, inputs, and randomized blocks PASS",flush=True)

def queue_check(a,b,h):
    batches={k:u for k,u in b.groupby(K)}
    shedding={k:u for k,u in h.groupby(K)}
    for k,v in a.groupby(K):
        group,rate,pol,seed,rep=k
        if pol=="guard":continue
        fifo=pol in ("little","fifoShed")
        positions=v.arrival.values
        ddl=positions+np.minimum(v.slo.values,np.take([5000,2000,2000,2000,4000,5000],v.ds))
        entries=list(zip(ddl,positions+v.slo.values,v.id))
        parts=[[] for _ in range(len(batches[k]))]
        for i,bid in enumerate(v.bid):
            if bid>=0:parts[bid].append(i)
        q=[]
        incoming=done=0
        def admit(depth):
            nonlocal incoming
            while incoming<done+depth:
                if fifo:q.append(entries[incoming])
                else:bisect.insort_right(q,entries[incoming])
                incoming+=1
            assert len(q)==depth
        drops=iter(shedding[k].itertuples()) if k in shedding else iter(())
        drop=next(drops,None)
        def peel(bid):
            nonlocal drop,done
            while drop and drop.next_bid==bid:
                ts=drop.tick
                admit(drop.depth)
                while drop and drop.tick==ts:
                    q.remove(entries[drop.id])
                    done+=1
                    drop=next(drops,None)
        for m in batches[k].itertuples():
            peel(m.bid)
            admit(m.pending)
            take=parts[m.bid]
            assert q[0][2] in take
            if not fifo and pol not in ("shape","noShape") and len(q)<=4:
                assert max(entries[i][:2] for i in take)==q[len(take)-1][:2]
            for i in take:q.remove(entries[i])
            done+=len(take)
        peel(len(parts))
        assert done==1000 and not q and drop is None

def one(rep):
    o=pd.read_csv(R/"order.csv")
    a,b,t,h,mem=[load(R,name,rep) for name in ("requests","batches","decisions","drops","mem")]
    # Restore Python float bits before reproducing strict sub-nanosecond comparisons.
    h=pd.read_csv(R/f"drops{rep}.csv.gz",float_precision="round_trip")
    assert o[o.rep==rep][K].reset_index(drop=True).equals(mem[K])
    assert len(a)==864000
    assert np.array_equal(a.id,np.tile(np.arange(1000),864))
    assert (a["sample"]%2==1).all() and set(a.seed)==set(manifest["test"])
    assert (a.groupby(["group","rate","seed","id"])[["slo","ds","sample","arrival"]].nunique()==1).all().all()
    for g,step in manifest["period_us"].items():
        if step:assert (a.loc[a.group==g,"arrival"]%step==0).all()
    assert (a[a.group=="P2U"].slo==5000).all()
    assert (a.end>=a.arrival).all()
    key=K+["bid"]
    gpu=a[a.model!="shed"]
    shed=a[a.model=="shed"]
    assert (shed.bid==-1).all() and (gpu.bid>=0).all()
    assert shed.window.isna().all() and np.isfinite(gpu.window).all()
    assert not shed.policy.isin(["noShed","guard","edfLittle","little","noDual","noPad","noShape"]).any()
    assert not h.duplicated(K+["id"]).any()
    w=shed.merge(h,on=K+["id"],validate="1:1")
    assert len(w)==len(h)==len(shed)
    dt=np.take([0,500,500,500,1000,0],w.ds)
    ddl=np.where((dt>0)&(w.policy!="sloOnly"),np.minimum(4*dt,w.slo),w.slo)
    np.testing.assert_allclose(w.arrival+ddl,w.deadline,atol=.00006,rtol=0)
    assert (w.tick>(w.deadline-w.budget)).all() and (w.returned>=w.tick).all()
    np.testing.assert_allclose(w.end,w.returned,atol=.00006,rtol=0)
    sel=pd.read_csv(C/"selector.csv")
    mincost=sel[(sel["size"]=="little")&(sel.batch==1)].set_index("combo").cal
    host=pd.read_csv(C/"host.csv").query("n==1 and features==0")[manifest["shed"]].item()
    np.testing.assert_allclose(w.budget,np.take(mincost.loc[list("ACBRCA")].values,w.ds)+host)
    j=gpu.merge(b[key+["sent","finish","model"]],on=key,suffixes=("","_batch"),validate="m:1")
    assert len(j)==len(gpu) and (j.model==j.model_batch).all()
    assert (j.end-j.finish).abs().max()<.00006 and (j.sent>=j.arrival-.0001).all()
    del j
    assert (gpu.groupby(key).size()==b.set_index(key).sort_index().n).all()
    bd=b.merge(t,on=key,validate="1:1")
    assert len(t)==len(bd)==(b.policy!="guard").sum()
    assert (bd.loc[(bd.feasible==0)|(bd.bypass==1),"model"]=="little").all()
    assert ((bd.pred+bd["tail"]-bd.host<=bd.slack)==bd.feasible).all()
    for tag in ("dual","pad","shape"):
        pols=[tag,"no"+tag.capitalize()]
        if tag=="shape":assert (bd.loc[bd.policy.isin(pols),"combo"].str.len()==1).all()
        else:assert (bd.loc[bd.policy.isin(pols)&(bd.combo.str.len()>1),"plan"]==tag).all()
    assert not (bd.plan=="pair").any()
    queue_check(a,b,h)
    a=a[a.id>=100].copy()
    dt=np.take([0,500,500,500,1000,0],a.ds)
    delay=a.end-a.arrival
    frame=np.where(dt,np.maximum(1,np.ceil(delay/np.maximum(dt,1))),0).astype(int)
    a["miss"]=(a.bid<0)|(delay>a.slo)
    a["tm"]=a.miss.astype(float).where(a.slo<5000)
    a["lat"]=delay/1000
    err=a["window k1 k2 k3 k4".split()].values[np.arange(len(a)),frame.clip(0,4)]
    a["e"]=np.where(a.miss|(frame>4),1.,err)
    a["aux"]=a.e
    lno=pd.read_csv(C/"lno.csv.gz").set_index(["ds","sample"]).to_dict(orient="index")
    mask=(a.bid<0)&(frame>=1)&(frame<=4)
    a.loc[mask,"aux"]=[lno[SCENES[d],i]["k"+str(k)] for d,i,k in zip(a.loc[mask,"ds"],a.loc[mask,"sample"],frame[mask])]
    assert (a.loc[a.bid<0,"e"]==1.).all()
    r=pd.read_csv(R/"runs.csv")
    r=r[r.rep==rep].set_index(K).sort_index()
    g=a.groupby(K)
    for x,y in [(r.eff,g.e.mean()),(r.aux,g.aux.mean()),(r.miss,g.miss.mean()),(r.tight_miss,g.tm.mean()),
                (r.p99,g.lat.quantile(.99)),(r.goodput,(900-g.miss.sum())*1e6/(g.end.max()-g.arrival.min())),
                (r.gpu_rps,(a.bid>=0).groupby([a[i] for i in K]).sum()*1e6/(g.end.max()-g.arrival.min()))]:
        np.testing.assert_allclose(x,y,rtol=1e-7,atol=1e-8)
    print("pass",rep,"counted",len(a),"batches",len(b),"shed incl warm",len(h),"PASS",flush=True)
    return a.drop_duplicates(["group","rate","seed","id"]).sort_values(["group","rate","seed","id"])[["group","rate","seed","id","arrival","ds","sample","slo"]].reset_index(drop=True)

def main():
    structural()
    ref=one(0)
    for rep in (1,2):assert one(rep).equals(ref)
    x=pd.read_csv(R/"runs.csv")
    s=pd.read_csv(R/"results.csv").set_index(L).sort_index()
    for c in ["eff","aux","miss","tight_miss","gpu_rps","goodput","valid_rps","p99"]:
        np.testing.assert_allclose(x.groupby(J)[c].median().groupby(level=L).mean(),s[c],rtol=2e-7,atol=1e-8)
    print("All summaries PASS")
def links():
    for p in [D/"README.md",Path("README.md")]:
        for u in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding="utf8")):
            assert u.startswith("https://") or (p.parent/u).exists(),u
    print("Links PASS")
if __name__=="__main__":
    if "links" in sys.argv:links()
    else:main()
