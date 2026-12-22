"""Summaries and sanity checks for round 1."""
from pathlib import Path
import pandas as pd
import numpy as np

out = Path("reports/01")
keys = ["dataset","size","dtype","mode","backend","batch"]
t = pd.read_csv(out/"timing.csv")
s = pd.read_csv(out/"segments.csv")
assert not t.duplicated(keys+["method","rep","i"]).any()
assert t.groupby(keys+["method"]).size().eq(120).all()
assert (t.wall_ms>=t.submit_ms).all() and t.submit_ms.min()>0
a = t.groupby(keys+["method"]).agg(median_ms=("wall_ms","median"),mean_ms=("wall_ms","mean"),
        p95_ms=("wall_ms",lambda x:x.quantile(.95)),p99_ms=("wall_ms",lambda x:x.quantile(.99)),
        submit_ms=("submit_ms","median"),GFLOPs=("gflops_per_item","first")).reset_index()
ref = a[a["mode"]=="full"].drop(columns="mode")
j = [k for k in keys if k!="mode"]+["method"]
a=a.merge(ref[j+["median_ms","GFLOPs"]].rename(columns={"median_ms":"ref","GFLOPs":"gf"}),on=j,validate="m:1")
a["saved_pct"] = 100*(1-a.median_ms/a.ref)
a["flops_saved_pct"] = 100*(1-a.GFLOPs/a.gf)
a.drop(columns=["ref","gf"]).to_csv(out/"latency.csv",index=False,float_format="%.7g")
assert s.groupby(keys+["segment"]).size().eq(60).all()
m = s.groupby(keys+["segment"]).us.median().unstack()
others = m.pop("outer")
total = m.sum(axis=1)
assert total.min()>0 and m.min().min()>0
p = m.div(total,axis=0)*100
p["enc_pct"]=p.filter(regex="^Enc").sum(axis=1)
p["dec_pct"]=p.filter(regex="^Dec").sum(axis=1)
p["outer_us"]=others
p["sum_us"]=total
p["instrument_delta_pct"]=100*(total/others-1)
p.to_csv(out/"shares.csv",float_format="%.7g")
m.to_csv(out/"layer_us.csv",float_format="%.7g")
print(len(t),len(s),len(a),len(p))
print(p[["Dec1","enc_pct","dec_pct","outer_us","instrument_delta_pct"]].round(2))
