"""Queue, counterfactual clock, and dispatch statistics. No interpolated service times."""
import numpy as np
import pandas as pd
import sys
import calibrate
if __name__=="__main__" and "--extra" in sys.argv:calibrate.OUT=calibrate.OUT/"extra"
from calibrate import save,OUT,R2
ID=["group","rate","policy","seed"]
KEY=ID[:-1]
DS=["Argos_43","D19","D17","RM_070703","D18","Argos_56"]

def load(name):
    return pd.read_csv(OUT/(name+".csv.gz"))

def value(a,dt):
    k=np.ceil(a.lat.to_numpy()/np.maximum(dt,1)).astype(int)
    k=np.where(a.argos,0,k)
    vals=a["window k1 k2 k3 k4".split()].values[np.arange(len(a)),k.clip(0,4)]
    return np.where(k>4,1.,vals),k>4

def summarize():
    a=load("requests")
    a["lat"]=a.end-a.arrival
    a["miss"]=a.lat>a.slo
    a["tight"]=a.slo==2000
    a["argos"]=a.ds.isin([0,5])
    a["scene"]=np.take(DS,a.ds)
    dt=np.take([0,500,500,500,1000,0],a.ds)
    a["valid_age"],a["expired"]=value(a,dt)
    a["eff"]=a.valid_age.where(~a.miss,1.)
    a["temporal"]=a.valid_age.where(~a.argos)
    a["freq"]=a.window.where(a.argos)
    a["argbase"]=(a.model=="base").astype(float).where(a.argos)
    # Subgroups by SLA, metadata and true offline gain. Never visible to the dispatcher.
    v=pd.read_csv(R2/"v2_samples.csv")
    v=v[(v['mask']==.25)&v.ds.isin(DS)&((v.task=="temporal")|v.ds.str.startswith("Argos"))].copy()
    v["hard"]=(v.small-v.base)>=.05
    a=a.merge(v[["ds","id","hard"]].rename(columns={"ds":"scene","id":"sample"}),on=["scene","sample"],validate="m:1")
    for col in ["hard","tight","argos"]:
        a[col+"_nmse"]=a.eff.where(a[col])
        a[col+"_miss"]=a.miss.astype(float).where(a[col])
    for m in ["base","small","little"]:a[m]=(a.model==m).astype(float)
    for ms in [.5,1.,2.5]:
        z,_=value(a,ms*1000)
        a["dt"+str(ms)]=np.where(a.miss,1.,z)
    a=a[a.id>=100].copy()
    agg={c:(c,"mean") for c in "miss expired eff valid_age window temporal freq hard_nmse tight_nmse argos_nmse hard_miss tight_miss argos_miss argbase little small base dt0.5 dt1.0 dt2.5".split()}
    for q in [.5,.95,.99]:agg["p"+str(int(100*q))]=("lat",lambda x,q=q:x.quantile(q)/1000)
    z=a.groupby(ID).agg(**agg,first=("arrival","min"),last=("end","max"),stop=("arrival","max"),n=("lat","size")).reset_index()
    z["offered"]=(z.n-1)*1e6/(z.stop-z["first"])
    z["goodput"]=z.n*(1-z.miss)*1e6/(z["last"]-z["first"])
    z["pass99"]=z.miss<=.01
    save(z,"seeds")
    means=z.groupby(KEY).mean(numeric_only=True).drop(columns=["seed","first","last","stop"]).reset_index()
    save(means,"results")
    save(a.groupby(KEY+["scene"]).agg(n=("id","size"),eff=("eff","mean"),miss=("miss","mean"),
         age=("valid_age","mean"),p99=("lat",lambda x:x.quantile(.99)/1000),base=("base","mean")).reset_index(),"scenes")
    bb=load("batches")
    bk=ID+["bid"]
    ab=a.groupby(bk).admission.sum().rename("total_admit")
    b=bb.join(ab,on=bk,how="inner")
    b["cpu"]=b.total_admit+b.scheduler
    b["host"]=b.cpu+b.stage+b.launched-b.sent
    b["service"]=b.finish-b.sent
    b["multi"]=b.combo.str.len()>1
    b["is_bucket"]=b.plan=="bucket"
    b["b8"]=b.n>=8
    save(b.groupby(KEY+["plan"]).agg(batches=("bid","size"),requests=("n","sum"),batch=("n","mean"),
        service=("service","median")).reset_index(),"paths")
    save(b.groupby(KEY).agg(batch=("n","mean"),mixed=("multi","mean"),bucket=("is_bucket","mean"),b8=("b8","mean"),
        scheduler=("scheduler","median"),admission=("total_admit","median"),cpu=("cpu","median"),
        cpu95=("cpu",lambda x:x.quantile(.95)),cpu99=("cpu",lambda x:x.quantile(.99)),stage=("stage","median"),
        host=("host","median"),lookup_ns=("lookup_ns","median"),lookup95=("lookup_ns",lambda x:x.quantile(.95))).reset_index(),"cpu")
    diffs=[]
    for (g,r),w in z.groupby(["group","rate"]):
        for m in ["eff","miss","p99","goodput","tight_nmse","hard_nmse"]:
            t=w.pivot(index="seed",columns="policy",values=m)
            for s in t.columns:
                if s!="asym" and t[s].notna().all():
                    gain=(t[s]-t.asym)*(-1 if m=="goodput" else 1)
                    diffs.append([g,r,m,s,gain.mean(),gain.min(),gain.max(),(gain>0).sum()])
    save(pd.DataFrame(diffs,columns="group rate metric opponent gain lo hi wins".split()),"paired")
    lim=[]
    for (g,p),t in means.groupby(["group","policy"]):
        ok=t[t.pass99==1]
        lim.append([g,p,ok.rate.max(),ok.goodput.max(),t.loc[t.miss<=.01,'rate'].max()])
    save(pd.DataFrame(lim,columns="group policy max_rate_all99 max_goodput_all99 max_rate_mean99".split()),"capacity")
    print(means[means.policy=="asym"][["group","rate","p99","eff","miss","pass99","goodput"]].round(4))
if __name__=="__main__": summarize()
