"""One row per request. Data-driven counterfactuals are kept separate from live results."""
from pathlib import Path
import numpy as np
import pandas as pd
D=Path("reports/03_5")
K=["group","rate","policy","seed"]
def save(z,name):
    z.to_csv(name,index=False,float_format="%.9g")
def numeric():
    z=pd.read_csv(D/"precision.csv.gz")
    t=pd.read_csv(D/"precision_time.csv").groupby(["model","dtype","combo","batch"]).us.agg(["mean","median",lambda x:x.quantile(.95)]).reset_index()
    t.columns=["model","dtype","combo","batch","mean","median","p95"]
    save(t,D/"precision_latency.csv")
    ids=["model","shape","sample"]
    r=z[z.combo=="one"]
    u=z[z.combo!="one"].merge(r[ids+["dtype","nmse"]].rename(columns={"nmse":"single"}),on=ids+["dtype"],validate="m:1")
    u=u.merge(r.query('dtype=="fp32"')[ids+["nmse"]].rename(columns={"nmse":"ref"}),on=ids,validate="m:1")
    u["delta"]=u.nmse-u.single
    u["abs"]=u.delta.abs()
    u["fp32_abs"]=(u.nmse-u.ref).abs()
    a=dict(n=("nmse","size"),nmse=("nmse","mean"),single=("single","mean"),delta=("delta","mean"),
       mae=("abs","mean"),p95=("abs",lambda x:x.quantile(.95)),p99=("abs",lambda x:x.quantile(.99)),
       maxdiff=("abs","max"),fp32_mae=("fp32_abs","mean"),fp32_p99=("fp32_abs",lambda x:x.quantile(.99)),
       max_element=("max_abs","max"),packed99=("nmse",lambda x:x.quantile(.99)),single99=("single",lambda x:x.quantile(.99)))
    save(u.groupby(["dtype","model","combo","batch","shape"]).agg(**a).reset_index(),D/"precision_effect.csv")
    save(u.groupby(["dtype","model"]).agg(**a).reset_index(),D/"precision_by_model.csv")
    print(u.groupby(["dtype","model"]).agg(**a).round(6).to_string())
    print(t.pivot(index=["model","combo","batch"],columns="dtype",values="median"))
    print(u.nlargest(1,"max_abs").to_string(index=False))
def score(root):
    read=lambda f:pd.read_csv(root/(f+".csv.gz"))
    a=read("requests")
    a["lat"]=a.end-a.arrival
    a["miss"]=a.lat>a.slo
    a["tight"]=a.slo==2000
    a["scene"]=np.take(["Argos_43","D19","D17","RM_070703","D18","Argos_56"],a.ds)
    a["temporal"]=a.k1.notna()
    a["dt"]=np.take([0,500,500,500,1000,0],a.ds)
    a["k"]=np.where(a.temporal,np.ceil(a.lat/np.maximum(a.dt,1)),0).astype(int)
    a["expire"]=a.k>4
    a["late"]=a.miss|a.expire
    val=a["window k1 k2 k3 k4".split()].values[np.arange(len(a)),a.k.clip(0,4)]
    a["eff"]=np.where(a.late,1,val)
    a["time_nmse"]=a.eff.where(a.temporal)
    a["freq_nmse"]=a.eff.where(~a.temporal)
    a["arg_base"]=(a.model=="base").astype(float).where(~a.temporal)
    for m in ["little","base","small"]:a[m]=(a.model==m).astype(float)
    lno=pd.read_csv(D/"lno.csv.gz").rename(columns={"ds":"scene"})
    a=a.merge(lno,on=["scene","sample"],how="left",suffixes=("","_last"),validate="m:1")
    a["lno_first"]=a.k1_last
    a["lno_same"]=np.where(a.late,1.,a["k1_last k2_last k3_last k4_last".split()].values[np.arange(len(a)),a.k.clip(1,4)-1]).astype(float)
    a["lno_same"]=a.lno_same.where(a.temporal)
    a["tight_lat"]=a.lat.where(a.tight)
    a["tight_miss"]=a.miss.astype(float).where(a.tight)
    a["tight_eff"]=a.eff.where(a.tight)
    a["regular_miss"]=a.miss.astype(float).where(~a.tight)
    a["regular_eff"]=a.eff.where(~a.tight)
    a=a[a.id>=100]
    avg="eff window miss expire late tight_eff tight_miss regular_miss regular_eff time_nmse freq_nmse arg_base base small little lno_first lno_same".split()
    agg={c:(c,"mean") for c in avg}
    for q in [.5,.95,.99]:
        agg["p"+str(int(100*q))]=("lat",lambda x,q=q:x.quantile(q)/1000)
    s=a.groupby(K).agg(**agg,tight99=("tight_lat",lambda x:x.quantile(.99)/1000),n=("lat","size"),
         first=("arrival","min"),stop=("arrival","max"),last=("end","max")).reset_index()
    s["goodput"]=s.n*(1-s.miss)*1e6/(s["last"]-s["first"])
    s["offered"]=(s.n-1)*1e6/(s.stop-s["first"])
    s["pass99"]=s.miss<=.01
    s["tight99ok"]=s.tight_miss<=.01
    save(s,root/"seeds.csv")
    z=s.groupby(K[:-1]).mean(numeric_only=True).reset_index().drop(columns=["first","stop","last","seed"])
    save(z,root/"results.csv")
    save(a.groupby(K[:-1]+["scene"]).agg(n=("id","size"),eff=("eff","mean"),miss=("miss","mean"),expire=("expire","mean"),
           base=("base","mean"),p99=("lat",lambda x:x.quantile(.99)/1000),lno_first=("lno_first","mean"),
           lno_same=("lno_same","mean")).reset_index(),root/"scenes.csv")
    k=K+["bid"]
    b=read("batches").merge(a.groupby(k).admission.sum().rename("admit").reset_index(),on=k)
    b["ctrl"]=b.scheduler+b.admit
    b["host_total"]=b.ctrl+b.stage+b.launched-b.sent
    b["service"]=b.finish-b.sent
    b["multi"]=b.combo.str.len()>1
    b["b4"]=b.n>=4
    b["b8"]=b.n>=8
    b["bucket"]=b.plan=="bucket"
    b["split"]=b.plan=="pair"
    b=b.merge(read("decisions"),on=k,how="left",validate="1:1")
    b["residual"]=b.finish-b.tick-b.pred
    b["unsafe"]=((b.feasible==1)&(b.finish-b.tick>b.slack)).astype(float).where(b.tick.notna())
    b["shadow_arrivals"]=np.nan
    alltimes={key:v.arrival.sort_values().values for key,v in a.groupby(K)}
    for key,part in b.groupby(K):
        times=alltimes[key]
        b.loc[part.index,"shadow_arrivals"]=np.searchsorted(times,part.finish,side="right")-np.searchsorted(times,part.sent,side="right")
    stats=b.groupby(K[:-1]).agg(batches=("bid","size"),mean_batch=("n","mean"),b4=("b4","mean"),b8=("b8","mean"),
          multi=("multi","mean"),bucket=("bucket","mean"),bypass=("bypass","mean"),unsafe=("unsafe","mean"),
          feasible=("feasible","mean"),conflict=("conflict","sum"),split=("split","sum"),
          ctrl=("ctrl","median"),ctrl95=("ctrl",lambda x:x.quantile(.95)),host=("host_total","median"),
          service=("service","median"),residual=("residual","median"),res95=("residual",lambda x:x.quantile(.95))).reset_index()
    save(stats,root/"runtime.csv")
    save(b.groupby(K[:-1]+["plan"]).agg(n=("bid","size"),batch=("n","mean"),cost=("service","median")).reset_index(),root/"paths.csv")
    save(b.groupby(K[:-1]+["model"]).agg(n=("bid","size"),service=("service","mean"),
         arrivals=("shadow_arrivals","mean"),control=("ctrl","median")).reset_index(),root/"blocking.csv")
    cap=[]
    for (g,p),u in z.groupby(["group","policy"]):
        v=u[u.pass99==1]
        cap.append([g,p,v.rate.max(),v.goodput.max(),u.loc[u.miss<=.01,"rate"].max(),u.loc[u.tight99ok==1,"rate"].max()])
    save(pd.DataFrame(cap,columns="group policy strict_rate strict_goodput avg_rate tight_rate".split()),root/"capacity.csv")
    pairs=[]
    for (g,r),u in s.groupby(["group","rate"]):
        for key in ["eff","p99","tight99","miss","tight_miss","goodput"]:
            scores=u.pivot(index="seed",columns="policy",values=key)
            for p in scores:
                if p=="v2":continue
                gain=(scores[p]-scores.v2)*(-1 if key=="goodput" else 1)
                pairs.append([g,r,key,p,gain.mean(),gain.min(),gain.max(),(gain>0).sum(),(gain==0).sum()])
    save(pd.DataFrame(pairs,columns="group rate metric baseline mean low high wins ties".split()),root/"paired.csv")
    print(z.pivot(index="policy",columns=["group","rate"],values="eff").round(4))
if __name__=="__main__":
    import sys
    if sys.argv[1]=="numeric":numeric()
    else:score(D/sys.argv[1])
