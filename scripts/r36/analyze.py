"""Summarize complete runs before taking any median across repeats."""
from pathlib import Path
import pandas as pd
import numpy as np
import sys,math
D=Path("reports/03_6")
K=["group","rate","policy","seed","rep"]
J=K[:-1]
L=J[:-1]
def save(df,p):
    df.to_csv(p,index=False,float_format="%.10g")
def precision():
    u=pd.read_csv(D/"precision.csv.gz")
    ids=["model","shape","sample"]
    ref=u[u.combo=="one"]
    z=u[u.combo!="one"].merge(ref[ids+["dtype","nmse"]].rename(columns={"nmse":"single"}),on=ids+["dtype"],validate="m:1")
    z=z.merge(ref[ref.dtype=="fp32"][ids+["nmse"]].rename(columns={"nmse":"fp32"}),on=ids,validate="m:1")
    z["delta"]=z.nmse-z.single
    z["abs"]=z.delta.abs()
    z["abs32"]=(z.nmse-z.fp32).abs()
    for name,fields in [("model",["dtype","model"]),("template",["dtype","model","combo","batch"])]:
        r=z.groupby(fields).agg(n=("nmse","size"),single=("single","mean"),packed=("nmse","mean"),shift=("delta","mean"),
            mae=("abs","mean"),p99=("abs",lambda x:x.quantile(.99)),maximum=("abs","max"),
            max_element=("max_abs","max"),mae32=("abs32","mean")).reset_index()
        save(r,D/f"precision_{name}.csv")
        if name=="model":print(r.round(7).to_string(index=False))
    t=pd.read_csv(D/"precision_time.csv")
    r=t.groupby(["model","combo","batch","dtype"]).us.median().unstack()
    r["change_pct"]=100*(r.fp16/r.bf16-1)
    save(r.reset_index(),D/"precision_latency.csv")
    print(r.round(3))

def analyze(mode):
    root=D/mode
    read=lambda f:pd.read_csv(root/(f+".csv.gz"),low_memory=False)
    a=read("requests")
    a["lat"]=(a.end-a.arrival)*.001
    dt=np.take([0,500,500,500,1000,0],a.ds)
    a["miss"]=a.end-a.arrival>a.slo
    a["k"]=np.where(dt,np.ceil((a.end-a.arrival)/np.maximum(1,dt)),0).astype(int)
    a["expire"]=a.k>4
    a["invalid"]=a.expire|a.miss
    v=a["window k1 k2 k3 k4".split()].values[np.arange(len(a)),a.k.clip(0,4)]
    a["eff"]=np.where(a.invalid,1,v)
    a["scene"]=np.take(["Argos_43","D19","D17","RM_070703","D18","Argos_56"],a.ds)
    a["time_nmse"]=a.eff.where(dt>0)
    a["freq_nmse"]=a.eff.where(dt==0)
    a["arg_base"]=(a.model=="base").astype(float).where(dt==0)
    for m in ["little","small","base"]:a[m]=(a.model==m).astype(float)
    a["tight"]=a.slo==2000
    a["tight_miss"]=a.miss.astype(float).where(a.tight)
    a["tight_eff"]=a.eff.where(a.tight)
    a["tight_lat"]=a.lat.where(a.tight)
    a["regular_lat"]=a.lat.where(~a.tight)
    key=K+["bid"]
    admit=a.groupby(key).admission.sum().rename("admit")
    a=a[a.id>=100].copy()
    lno=pd.read_csv(D/"lno.csv.gz").rename(columns={"ds":"scene","k1":"lno"})
    a=a.merge(lno[["scene","sample","lno"]],on=["scene","sample"],how="left",validate="m:1")
    assert np.isfinite(a.eff).all()
    avg="eff window miss expire invalid tight_miss tight_eff time_nmse freq_nmse arg_base little small base lno".split()
    g=a.groupby(K)
    r=g[avg].mean()
    for p in [.5,.95,.99]:r["p"+str(int(100*p))]=g.lat.quantile(p)
    r["tight99"]=g.tight_lat.quantile(.99)
    r["regular99"]=g.regular_lat.quantile(.99)
    r["misses"]=g.miss.sum()
    r["tight_n"]=g.tight.sum()
    r["tight_misses"]=g.tight_miss.sum()
    r["goodput"]=1e6*(g.size()-r.misses)/(g.end.max()-g.arrival.min())
    r["offered"]=1e6*(g.size()-1)/(g.arrival.max()-g.arrival.min())
    r["pass99"]=r.miss<=.01
    r["tightpass"]=(r.tight_miss<=.01).astype(float).where(r.tight_n>0)
    r["zero"]=r.misses==0
    save(a.groupby(L+["scene"]).agg(eff=("eff","mean"),base=("base","mean"),miss=("miss","mean"),lno=("lno","mean")).reset_index(),root/"scenes.csv")
    b=read("batches").merge(admit,on=key).merge(a[key].drop_duplicates(),on=key)
    b=b.merge(read("decisions"),on=key,how="left",validate="1:1")
    b["ctrl"]=b.scheduler+b.admit
    b["host_total"]=b.ctrl+b.stage+b.launched-b.sent
    b["service"]=b.finish-b.sent
    b["residual"]=b.finish-b.tick-b.pred
    b["multi"]=b.combo.str.len()>1
    for i in [4,8]:b["b"+str(i)]=b.n>=i
    b["bucket"]=b.plan=="bucket"
    b["split"]=b.plan=="pair"
    b["unsafe"]=((b.feasible==1)&(b.finish-b.tick>b.slack)).astype(float).where(b.tick.notna())
    b["p50unsafe"]=((b.pred<=b.slack)&(b.finish-b.tick>b.slack)).astype(float).where(b.tick.notna())
    b["spill"]=((b.finish-b.tick)>b.next_us).astype(float).where(b.next_us>0)
    h=b.groupby(K)
    z=h["b4 b8 multi bucket bypass unsafe p50unsafe feasible pressure spill".split()].mean()
    z["batch"]=h.n.mean()
    z["nb"]=h.size()
    z["splits"]=h.split.sum()
    z["conflicts"]=h.conflict.sum()
    for c in ["ctrl","host_total","service","residual"]:
        z[c]=h[c].median()
        z[c+"95"]=h[c].quantile(.95)
    z["hostmax"]=h.host_total.max()
    z["pathmax"]=h.service.max()
    save(b.groupby(L+["plan"]).agg(n=("n","size"),batch=("n","mean"),service=("service","median")).reset_index(),root/"paths.csv")
    assert r.index.equals(z.index)
    x=r.join(z).reset_index()
    save(x,root/"runs.csv")
    s=x.groupby(J).median(numeric_only=True).reset_index().drop(columns="rep")
    save(s,root/"seeds.csv")
    t=s.groupby(L).mean(numeric_only=True).drop(columns="seed")
    t["seed_pass"]=s.groupby(L).pass99.sum()
    t["run_pass"]=x.groupby(L).pass99.sum()
    t["run_tightpass"]=x.groupby(L).tightpass.sum()
    t["total_misses"]=x.groupby(L).misses.sum()
    t["total_splits"]=x.groupby(L).splits.sum()
    t["total_conflicts"]=x.groupby(L).conflicts.sum()
    for c in ["eff","p99","tight99","miss","tight_miss","goodput"]:
        t["raw_"+c]=x.groupby(L)[c].mean()
        t["worst_"+c]=x.groupby(L)[c].max() if c!="goodput" else x.groupby(L)[c].min()
    save(t.reset_index(),root/"results.csv")
    print(t.eff.unstack().round(5).to_string())
    if mode=="test":pairs(s,x,root)
def pairs(s,x,root):
    out=[]
    metrics=["eff","miss","tight_miss","p99","tight99","goodput"]
    for (g,r),u in s.groupby(["group","rate"]):
        a=x[(x.group==g)&(x.rate==r)]
        for metric in metrics:
            z=u.pivot(index="seed",columns="policy",values=metric)
            raw=a.pivot(index=["seed","rep"],columns="policy",values=metric)
            tests=[(p,b) for p in ["v3","gate"] if p in z for b in z if b!=p]
            if "gateDual" in z:tests.append(("gateDual","dual"))
            for p,b in tests:
                sign=1 if metric=="goodput" else -1
                d=(z[p]-z[b])*sign
                if d.isna().all():continue
                assert d.notna().all()
                d0=(raw[p]-raw[b])*sign
                loo=(d.sum()-d)/(len(d)-1)
                wins=int((d>0).sum()); n=int((d!=0).sum())
                pval=min(1.,2*sum(math.comb(n,k) for k in range(min(n-wins,wins)+1))/2**n)
                out.append([g,r,metric,p,b,d.mean(),d.median(),wins,len(d)-n,pval,loo.min(),loo.max(),
                            d0.mean(),(d0>0).sum(),(d0==0).sum()])
    save(pd.DataFrame(out,columns="group rate metric target other gain median wins ties sign_p loo_min loo_max raw_gain raw_wins raw_ties".split()),root/"paired.csv")
    sync=s[s.group=="B2"]
    out=[]
    for (rate,seed),u in sync.groupby(["rate","seed"]):
        for m in metrics:
            y=u.set_index("policy")[m]
            # lower cost is better; positive gains favor enabling either component
            if m=="goodput":y=-y
            a=y.v3-y.gate
            b=y.dual-y.gateDual
            c=y.dual-y.v3
            d=y.gateDual-y.gate
            out.append([rate,seed,m,a,b,c,d,a-b,(a+b)/2,(c+d)/2])
    frame=pd.DataFrame(out,columns="rate seed metric split_auto split_dual auto_single auto_gate interaction split_effect auto_effect".split())
    save(frame,root/"factorial.csv")
    save(frame.groupby(["rate","metric"]).mean(numeric_only=True).drop(columns="seed").reset_index(),root/"effects.csv")

if __name__=="__main__":
    if sys.argv[1]=="precision":precision()
    else:analyze(sys.argv[1])
