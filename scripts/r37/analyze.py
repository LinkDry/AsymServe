"""Audit per repeat, retaining exact counts as well as robust across-repeat summaries."""
from metrics import *
from math import comb
R=D/"test"
def load(root,name,rep):
    return pd.read_csv(root/f"{name}{rep}.csv.gz",low_memory=False)

def contrasts(a):
    # Paired outcomes on the same traffic, never fed to the scheduler.
    pairs=[("v4","noShed"),("edfShed","edfLittle"),("fifoShed","little"),("sloOnly","noShed"),
           ("dual","noDual"),("pad","noPad"),("shape","noShape"),("v4","sloOnly")]
    ids=["group","rate","seed","rep","id"]
    fields=ids+["miss","invalid","tight","shed","eff","temporal","expired","slo","arrival","end"]
    rows=[]
    for target,other in pairs:
        q=a[a.policy==target][fields].merge(a[a.policy==other][fields],on=ids,suffixes=("","_ref"),validate="1:1")
        if q.empty:continue
        q["saved"]=q.miss_ref&~q.miss
        q["lost"]=~q.miss_ref&q.miss
        q["new_shed"]=q.shed&~q.miss_ref
        q["new_shed_fresh"]=q.shed&~q.invalid_ref
        q["new_shed_expired"]=q.shed&~q.miss_ref&q.expired_ref
        q["new_late"]=~q.shed&~q.miss_ref&q.miss
        q["tight_saved"]=q.saved&q.tight
        q["tight_lost"]=q.lost&q.tight
        q["tight_n"]=q.tight
        q["fresh_saved"]=q.invalid_ref&~q.invalid
        q["fresh_lost"]=~q.invalid_ref&q.invalid
        q["count"]=1
        q["net_eff"]=q.eff_ref-q.eff
        q["shed_gain"]=q.net_eff.where(q.shed,0.)
        q["kept_gain"]=q.net_eff.where(~q.shed,0.)
        keys="count tight_n miss_ref miss shed saved lost new_shed new_shed_expired new_shed_fresh new_late tight_saved tight_lost fresh_saved fresh_lost net_eff shed_gain kept_gain".split()
        out=q.groupby(ids[:-1])[keys].sum().reset_index()
        assert (out.miss_ref-out.miss==out.saved-out.lost).all()
        assert (out.new_shed+out.new_late==out.lost).all()
        out["target"]=target;out["ref"]=other
        rows.append(out)
    return pd.concat(rows,ignore_index=True)

def measure(rep):
    a=load(R,"requests",rep)
    b=load(R,"batches",rep)
    d=load(R,"decisions",rep)
    a=labels(a[a.id>=100].copy())
    r=scores(a)
    key=K+["bid"]
    q=a[a.bid>=0].groupby(key).agg(admit=("admission","sum"),cnt=("id","size"))
    b=b.merge(q,on=key,validate="1:1").merge(d,on=key,how="left",validate="1:1")
    b["ctrl"]=b.scheduler+b.admit
    b["host"]=b.ctrl+b.stage+b.launched-b.sent
    b["service"]=b.finish-b.sent
    b["residual"]=b.finish-b.tick-b.pred
    b["bucket"]=b.plan=="bucket"
    b["multi"]=b.combo.str.len()>1
    b["bucket_ue"]=b.cnt*b.bucket
    b["b4"]=b.n>=4
    b["b8"]=b.n>=8
    b["unsafe"]=((b.feasible==1)&(b.finish-b.tick>b.slack)).astype(float).where(b.tick.notna())
    h=b.groupby(K)
    t=h["b4 b8 bucket multi bypass pressure unsafe feasible".split()].mean()
    t["nb"]=h.size()
    t["batch"]=h.n.mean()
    t["bucket_ue"]=h.bucket_ue.sum()/900
    for k in ["ctrl","host","service","residual"]:
        t[k]=h[k].median()
        t[k+"95"]=h[k].quantile(.95)
    t["service_ms"]=h.service.sum()/1000
    t["max_host"]=h.host.max()
    t["max_path"]=h.service.max()
    r=r.merge(t,on=K,validate="1:1")
    assert len(r)==864
    scene=a.groupby(K+["scene"]).agg(n=("id","size"),eff=("eff","mean"),miss=("miss","mean"),
        base=("base","mean"),shed=("shed","mean"),aux=("aux","mean"),invalid=("invalid","mean")).reset_index()
    a["k_shed"]=np.where(a.temporal,a.k.clip(1,5),0)
    v=a[a.shed].groupby(K+["scene","k_shed"]).agg(n=("id","size"),aux=("aux","mean"),late=("late","sum"),
                    tight=("tight","sum"),lat=("lat","mean")).reset_index()
    # Distinguish 2 ms horizons from 4 ms horizons and non-temporal tasks.
    a["horizon"]=np.take(["freq","2ms","2ms","2ms","4ms","freq"],a.ds)
    a["before"]=a.shed&~(a.expired|a.late)
    a["expired_shed"]=a.shed&a.expired
    a["on_time_expired"]=~a.miss&a.expired
    a=a.merge(d[key+["feasible"]],on=key,how="left",validate="m:1")
    a["flagged"]=a.feasible==0
    a["flagged_ok"]=a.flagged&~a.miss
    a["flagged_valid"]=a.flagged&~a.invalid
    a["n"]=1
    horizon=a.groupby(K+["horizon"])["n miss invalid shed before expired_shed gpu_expired on_time_expired flagged flagged_ok flagged_valid eff aux".split()].sum().reset_index()
    paths=b.groupby(K+["plan"]).agg(n=("bid","size"),requests=("cnt","sum"),time_us=("service","sum")).reset_index()
    return r,scene,v,paths,contrasts(a),horizon

def paired(s,x):
    rows=[]
    draws=np.indices((6,)*6).reshape(6,-1)
    for (g,r),u in s.groupby(["group","rate"]):
        w=x[(x.group==g)&(x.rate==r)]
        for metric in ["eff","miss","tight_miss","p99","tight99","gpu99","goodput","gpu_rps","valid_rps","phys_loss","invalid","aux"]:
            y=u.pivot(index="seed",columns="policy",values=metric)
            if y.isna().all().all():continue
            raw=w.pivot(index=["seed","rep"],columns="policy",values=metric)
            tests=[("v4",b) for b in y if b!="v4"]+[("edfShed","edfLittle"),("fifoShed","little"),("sloOnly","noShed"),
                 ("noShed","noDual"),("noShed","noPad"),("noShed","noShape"),("noShed","edfLittle"),("noShed","guard")]
            for p,o in tests:
                if p not in y or o not in y:continue
                sign=1 if metric in ["goodput","gpu_rps","valid_rps"] else -1
                diff=sign*(y[p]-y[o])
                assert len(diff)==6 and diff.notna().all()
                d0=sign*(raw[p]-raw[o])
                loo=(diff.sum()-diff)/5
                boot=diff.values[draws].mean(axis=0)
                wins=int((diff>0).sum());n=int((diff!=0).sum())
                pv=min(1.,2*sum(comb(n,k) for k in range(min(n-wins,wins)+1))/2**n)
                rows.append([g,r,p,o,metric,diff.mean(),wins,6-n,pv,*np.quantile(boot,[.025,.975]),loo.min(),loo.max(),
                            d0.mean(),(d0>0).sum(),(d0==0).sum()])
    save(pd.DataFrame(rows,columns="group rate target other metric gain wins ties sign_p boot025 boot975 loo_min loo_max raw_gain raw_wins raw_ties".split()),R/"paired.csv")

def main():
    tables=[]
    for i in range(3):
        tables.append(measure(i))
        print("scored",i,flush=True)
    x,c,f,p,v,h=[pd.concat(z,ignore_index=True) for z in zip(*tables)]
    save(h,R/"horizon_runs.csv")
    save(h.drop(columns=["seed","rep"]).groupby(L+["horizon"]).sum().reset_index(),R/"horizon.csv")
    save(x,R/"runs.csv")
    save(c,R/"scenes.csv")
    save(f,R/"lno_frames.csv")
    save(p,R/"paths.csv")
    save(v,R/"changes_runs.csv")
    keys=["group","rate","target","ref"]
    total=v.drop(columns=["seed","rep"]).groupby(keys).sum().reset_index()
    save(total,R/"changes.csv")
    s=x.groupby(J).median(numeric_only=True).reset_index().drop(columns="rep")
    save(s,R/"seeds.csv")
    z=s.groupby(L).mean(numeric_only=True).drop(columns="seed")
    z["seed_pass"]=s.groupby(L).pass99.sum()
    z["run_pass"]=x.groupby(L).pass99.sum()
    z["tight_runs"]=x.groupby(L).tightpass.sum(min_count=1)
    for k in ["shed_n","miss_n","tight_miss_n","fallback_n","in_frame_n","gpu_expired_n","invalid_n","tight_n"]:
        z["total_"+k]=x.groupby(L)[k].sum()
    for k in ["eff","miss","tight_miss","p99","gpu99","tight99","shed","invalid","aux","fresh","fresh_aux","goodput","gpu_rps","valid_rps"]:
        z["raw_"+k]=x.groupby(L)[k].mean()
    z["max_miss"]=x.groupby(L).miss.max()
    save(z.reset_index(),R/"results.csv")
    save(x.groupby(L+["rep"]).mean(numeric_only=True).drop(columns="seed").reset_index(),R/"by_rep.csv")
    rows=[]
    for (g,policy),u in z.reset_index().groupby(["group","policy"]):
        for label,mask in [("all18",u.run_pass==18),("all6",u.seed_pass==6),("raw_mean",u.raw_miss<=.01)]:
            t=u[mask]
            rows.append([g,policy,label,t.rate.max(),t.goodput.max()])
    save(pd.DataFrame(rows,columns="group policy test max_rate best_goodput".split()),R/"capacity.csv")
    paired(s,x)
    print(z.eff.unstack().round(4).to_string())

if __name__=="__main__":main()
