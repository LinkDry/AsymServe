"""Derive all scores from the archived per-request measurements."""
from plan import *
import numpy as np,pandas as pd
modes=["matrix","fill","zf","trace","contend","power","offset"]
root=D/"derived"
root.mkdir(exist_ok=True)
def save(t,name):
    t.to_csv(root/(name+".csv"),index=False,float_format="%.10g")
def read(name):return pd.read_csv(root/(name+".csv"))
def rate(x):return float(x.mean()) if len(x) else np.nan
def derive(a,b,d):
    a=a.copy()
    dt=np.take([0,500,500,500,1000,0],a.ds)
    a["lat"]=(a.end-a.arrival)/1000
    a["tight"]=a.slo<5000
    a["freq"]=dt==0
    a["shed"]=a.bid<0
    a["miss"]=a.shed|((a.end-a.arrival)>a.slo)
    a["k"]=np.where(dt,np.maximum(1,np.ceil((a.end-a.arrival)/np.maximum(dt,1))),0).astype(int)
    a["expired"]=a.k>4
    a["valid"]=~(a.miss|a.expired)
    arr=a[["window","k1","k2","k3","k4"]].to_numpy()
    err=arr[np.arange(len(arr)),a.k.clip(0,4).values]
    a["eff"]=np.where(a.valid,err,1.)
    assert np.isfinite(a.eff).all()
    for m in ("little","small","base"):a[m]=a.model==m
    for m in ("bucket","pad","dual","pool"):
        a[m]=a.bid.map(b.plan.eq(m)).eq(True)
    a["bypass"]=a.bid.map(d.bypass)
    a["multi"]=a.bid.map(b.combo.str.len().gt(1)).eq(True)
    return a
def score(a,b,d):
    measured=a[a.bid>=0]
    u=b.loc[measured.bid.unique()]
    q=a[a.tight]
    f=a[a.freq]
    span=(a.end.max()-a.arrival.min())*1e-6
    out=dict(n=len(a),duration=span,actual=len(a)/span,gpu_rps=len(measured)/span,
          goodput=(~a.miss).sum()/span,valid_rps=a.valid.sum()/span,valid_n=a.valid.sum(),
          miss_n=a.miss.sum(),tight_n=len(q),tight_miss_n=q.miss.sum(),shed_n=a.shed.sum(),
          ok=int(a.miss.mean()<=.01),tight_miss=rate(q.miss),tight_eff=rate(q.eff),
          p50=a.lat.median(),p95=a.lat.quantile(.95),p99=a.lat.quantile(.99),tight99=q.lat.quantile(.99),
          gpu99=measured.lat.quantile(.99),argos=rate(f.eff),arg_base=rate(f.base),
          temporal=rate(a.loc[~a.freq,"eff"]),lost=rate((a.shed|a.expired)&~a.freq),
          batch=u.n.mean(),b4=(u.n>=4).mean(),b8=(u.n>=8).mean(),scheduler=u.scheduler.median(),
          service=(u.finish-u.sent).median(),p95service=(u.finish-u.sent).quantile(.95),
          ctrl95=u.scheduler.quantile(.95),admission=a.admission.mean())
    for k in "miss shed expired eff little small base multi bucket pad dual pool bypass".split():out[k]=rate(a[k])
    if len(d):
        t=u.join(d[["tick","pred","feasible","slack"]])
        out["under"]=rate((t.feasible==1)&(t.finish-t.tick>t.slack))
        out["resid95"]=(t.finish-t.tick-t.pred).quantile(.95)
    return out
def timeline(a,job):
    # Mean of individual request errors, latency quantiles by original arrival.
    t=a.arrival.values
    lines=[]
    for end in range(250,10001,50):
        lo,hi=np.searchsorted(t,[(end-250)*1000,end*1000])
        if end==10000:hi=len(a)
        w=a.iloc[lo:hi]
        lines.append(dict(job=job,start_ms=end-250,end_ms=end,n=len(w),rps=4*len(w),
            p99=w.lat.quantile(.99),d19=(w.ds==1).mean(),d18=(w.ds==4).mean(),
            **{c:rate(w[c]) for c in "miss eff little small base bucket bypass valid".split()}))
    return lines
def energy(w,t0,t1):
    z=w.ns.values
    secs=(t1-t0)*1e-9
    assert z[0]<t0<t1<z[-1]
    s=z[(z>t0)&(z<t1)]
    x=np.r_[t0,s,t1]
    o=dict(sec=secs,samples=len(s),max_gap=np.diff(x).max()*1e-6)
    for key in ("instant_mw","usage_mw","average_mw","sm_mhz","temp_c"):
        y=np.interp(x,z,w[key])
        o[key]=np.trapezoid(y,(x-t0)*1e-9)/secs
    a,b=np.interp([t0,t1],z,w.energy_mj)
    o.update(counter_w=(b-a)/secs/1000,counter_j=(b-a)/1000,watts=o["instant_mw"]/1000,
             j=secs*o["instant_mw"]/1000)
    return o
def auxiliary(mode,c,r):
    src=D/mode
    if mode=="power":
        w=pd.read_csv(src/"samples.csv")
        idle=energy(w,*json.loads((src/"idle.json").read_text()))
        save(pd.DataFrame([idle]),"idle")
        t=pd.DataFrame([energy(w,i.start_ns,i.stop_ns) for i in c.itertuples()])
        t["mj"]=t.j*1000/r.valid_n.replace(0,np.nan)
        t["valid_j"]=r.valid_n/t.j
        t["dynamic_w"]=t.watts-idle["watts"]
        t["counter_mj"]=t.counter_j*1000/r.valid_n.replace(0,np.nan)
        t["average_mj"]=t.average_mw*t.sec/r.valid_n.replace(0,np.nan)
        t["net_mj"]=t.dynamic_w*t.sec*1000/r.valid_n.replace(0,np.nan)
        return r.join(t)
    if mode=="contend":
        k=pd.read_csv(src/"bursts.csv")
        ref=k[k.job<0].groupby("job").event_us.median().to_dict()
        rows=[]
        for i in c.itertuples():
            b=k[k.job==i.job]
            duration=(i.stop_ns-i.start_ns)/1000.
            pct=r.loc[i.job,"rep"]
            rows.append(dict(bursts=len(b),demand=100*ref.get(-1-pct//20,0)*len(b)/duration,
                event_span=100*b.event_us.sum()/duration,background_gemm=b.gemm.sum(),
                host_span=100*(b.finish_ns-b.start_ns).sum()/1000/duration,burst95=b.event_us.quantile(.95)))
        return r.join(pd.DataFrame(rows))
    if mode in ("zf","offset"):
        z=pd.read_csv(src/"quartets.csv.gz")
        slots=[]
        for fn in src.glob("requests*.csv.gz"):
            a=pd.read_csv(fn,low_memory=False)
            a=a[a.id>=100].copy()
            a["id"]=a.id//4*4
            a=a.merge(z[["job","id","valid","k"]],on=["job","id"],validate="m:1")
            e=a[["k1","k2","k3","k4"]].values
            a["common_nmse"]=np.where(a.valid,e[np.arange(len(a)),a.k.clip(1,4)-1],1.)
            slots.append(a.groupby(["job","id"]).common_nmse.mean().reset_index())
        z=z.merge(pd.concat(slots),validate="1:1")
        save(z,mode+"_aligned")
        f=z.groupby("job")
        t=f.agg(se=("se","mean"),matched_ceiling=("perfect","mean"),complete=("valid","mean"),valid4=("valid","sum"))
        t["common_nmse"]=f.common_nmse.mean()
        t["conditional_se"]=t.se/t.complete.replace(0,np.nan)
        return r.join(t,on="job")
    return r
def one(mode):
    path=D/mode
    order=pd.read_csv(path/"order.csv")
    # In these panels P2U selected the 2ms cadence but the long generator
    # used the mixed deadline law. Preserve original labels in order.csv.
    if mode in ("power","contend"):
        order.loc[order.group=="P2U","group"]="P2M"
    c=pd.read_csv(path/"clock.csv.gz")
    assert np.array_equal(order.job,c.job)
    rows=[];series=[];scenes=[]
    for fn in sorted(path.glob("requests*.csv.gz")):
        def load(key):return pd.read_csv(path/fn.name.replace("requests",key),low_memory=False)
        req=load("requests");batch=load("batches");dec=load("decisions")
        for j,idx in req.groupby("job"):
            b=batch[batch.job==j].set_index("bid")
            d=dec[dec.job==j].set_index("bid")
            a=derive(idx,b,d)
            if mode in ("matrix","fill","zf","offset"):a=a[a.id>=100]
            rows.append(dict(job=j,**score(a,b,d)))
            if mode=="trace":series.extend(timeline(a,j))
            for ds,q in a.groupby("ds"):
                scenes.append([j,ds,len(q),q.eff.mean(),q.miss.mean(),q.base.mean()])
    r=order.merge(pd.DataFrame(rows),validate="1:1")
    assert len(r)==len(order)
    r=auxiliary(mode,c,r)
    save(r,mode+"_runs")
    save(order.merge(pd.DataFrame(scenes,columns="job ds n eff miss base".split())),mode+"_scene")
    if series:save(order.merge(pd.DataFrame(series)),mode+"_series")
    agg(r,mode)
    return r
def agg(r,m):
    keys=["group","rate","policy"]+(["rep"] if m=="contend" else [])
    u=r.drop(columns=["job","seed"]+([] if m=="contend" else ["rep"])).groupby(keys)
    a=u.mean(numeric_only=True)
    a["runs"]=u.size();a["passed"]=u.ok.sum()
    a["total_n"]=u.n.sum();a["total_misses"]=u.miss_n.sum()
    save(a.reset_index(),m)
def paired(r,m):
    keys=["group","rate"]+(["rep"] if m=="contend" else [])
    results=[]
    ladder=["fifoDual","edfDual","edfLittle","noShed","sloOnly","v4"]
    for k,g in r.groupby(keys):
        policies=list(g.policy.unique())
        metrics="miss tight_miss p99 goodput valid_rps eff argos arg_base".split()+[x for x in ["se","mj","watts","counter_w","valid_j"] if x in g]
        for metric in metrics:
            z=g.pivot(index="seed",columns="policy",values=metric)
            pairs=[("noShed",p) for p in policies if p!="noShed"]+list(zip(ladder[1:4],ladder[:3]))+[("sloOnly","noShed"),("v4","noShed")]
            for a,b in dict.fromkeys(pairs):
                if a not in z or b not in z:continue
                dif=(z[a]-z[b]).dropna()
                if dif.empty:continue
                if metric not in ["goodput","valid_rps","se","valid_j"]:dif=-dif
                results.append([*k,a,b,metric,len(dif),dif.mean(),(dif>0).sum(),(dif==0).sum(),dif.min(),dif.max()])
    save(pd.DataFrame(results,columns=keys+"target other metric n gain wins ties min max".split()),m+"_paired")
def historical():
    a=pd.read_csv("reports/03_7/test/runs.csv")
    a=a[a.group.str.startswith("P2")&a.policy.isin("noShed noDual noPad noShape guard sloOnly v4 edfShed".split())].copy()
    a["origin"]="03_7"
    f=read("fill_runs");f["origin"]="04"
    keys="group rate policy seed rep origin eff miss tight_miss p99 goodput valid_rps".split()
    z=pd.concat([a[keys],f[keys]],ignore_index=True)
    save(z,"historical_runs")
    k=keys[:3]
    x=z.groupby(k+["seed"]).median(numeric_only=True).groupby(level=k).mean().drop(columns="rep")
    x["passed"]=z.assign(ok=z.miss<=.01).groupby(k).ok.sum()
    x["origin"]=z.groupby(k).origin.first()
    save(x.reset_index(),"historical")
if __name__=="__main__":
    import sys
    for mode in sys.argv[1:] or modes:
        r=one(mode)
        if mode=="fill":historical()
        else:paired(r,mode)
        print(mode,len(r),r.n.sum(),flush=True)
