"""Aggregate results without merging task or mask protocols."""
import numpy as np
import pandas as pd
from assets import OUT

def read(name):return pd.read_csv(OUT/f"{name}.csv")

def stats(df,cols):
    return df.groupby(cols).us.agg(n="size",mean="mean",median="median",p95=lambda a:a.quantile(.95),
                                   p99=lambda a:a.quantile(.99)).reset_index()

def save(df,name):
    df.to_csv(OUT/f"{name}.csv",index=False,float_format="%.8g")

def spectrum(gens):
    a=pd.concat([read(g+"_accuracy").assign(gen=g) for g in gens])
    t=pd.concat([read(g+"_timing").assign(gen=g) for g in gens])
    k=["gen","ds","task","mask"]
    z=stats(t,k+["size","batch"]).merge(a,on=k+["size"],validate="m:1")
    z=z.sort_values(k+["batch","median","nmse"])
    z["front"]=z.groupby(k+["batch"]).nmse.cummin()==z.nmse
    z["gen"]=z.gen.replace("ce","v2")
    save(z,"spectrum")
    save(stats(read("depth"),["size","enc","dec","batch"]),"depth_summary")
    return z

def analysis():
    spectrum(["v1","v2","ce"])
    r=read("runtime")
    ks=["gen","mix","batch"]
    s=stats(r,ks+["plan"])
    s["req_s"]=s.batch*1e6/s["mean"]
    s=s.merge(r.groupby(ks+["plan"]).rel_l2.max().reset_index())
    base=s[s.plan.isin(["serial","dual","split_graph"])].groupby(ks).agg(best_split=("median","min"),
              best_split_p99=("p99","min")).reset_index()
    s=s.merge(base,on=ks)
    s["saved"]=100*(1-s["median"]/s.best_split)
    s["saved_p99"]=100*(1-s.p99/s.best_split_p99)
    save(s,"runtime_summary")
    save(stats(read("feature_time"),["task","batch"]),"feature_summary")
    pool=read("pool")
    k=["task","batch","plan"]
    save(stats(pool,k).merge(pool.groupby(k)[["window_nmse","first","last"]].mean().reset_index()),"pool_summary")
    kd=read("kd_results")
    kd=pd.concat([kd,read("keep14_results")])
    lat=stats(pd.concat([read("kd_timing"),read("keep14_timing")]),["size","enc","dec","ds","arm","batch"])
    ks=["size","enc","dec","ds"]
    z=lat.merge(kd.query('phase=="post"'),on=ks+["arm"])
    baseline=read("spectrum").query('gen=="v1" and task=="temporal"')
    groups=[]
    for name in ["tiny","little","small","base"]:
        ref=baseline[baseline["size"]==name][["ds","batch","median","nmse"]]
        v=z.merge(ref,on=["ds","batch"],suffixes=("","_ref"))
        v["vs"]=name
        v["wins"]=(v["median"]<v.median_ref)&(v.nmse<v.nmse_ref)
        groups.append(v)
    save(pd.concat(groups),"kd_front")
    save(read("live_seeds").groupby("mode")[["p95","p99","miss","nmse"]].mean().reset_index(),"live")
if __name__=="__main__": analysis()
