"""Offline consistency checks on round 02 artifacts, no GPU or network required."""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from summary2 import OUT, read, stats

def check_times(raw, summary, keys, repeats, groups):
    assert len(raw)==groups*repeats and (raw.us>0).all()
    a=stats(raw,keys).set_index(keys).sort_index()
    b=summary.set_index(keys).sort_index()
    assert len(a)==groups and a.index.equals(b.index) and (a.n==repeats).all()
    np.testing.assert_allclose(a,b[a.columns],rtol=1e-6)

def main():
    for path in [OUT/"README.md",Path("README.md")]:
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding="utf-8")):
            if not link.startswith("https://"):
                assert (path.parent/link).exists(),link
    assert len(json.loads((OUT/"inputs.json").read_text()))==42
    assert len(json.loads((OUT/"training_inputs.json").read_text()))==8
    keys=["ds","task","mask"]
    table=read("spectrum")
    assert len(table)==1168
    for g,n in [("v1",180),("v2",88),("ce",24)]:
        acc=read(g+"_accuracy")
        samples=read(g+"_samples")
        assert len(acc)==n and acc.max_abs.max()<1e-3
        assert not samples.duplicated(keys+["id"]).any()
        for row in acc.itertuples():
            v=samples[(samples.ds==row.ds)&(samples.task==row.task)&(samples["mask"]==row.mask)][row.size]
            assert len(v)==row.N and np.isfinite(v).all()
            np.testing.assert_allclose(v.mean(),row.nmse,rtol=1e-6)
        summary=table[table.gen==("v1" if g=="v1" else "v2")]
        summary=summary[summary.task.isin(acc.task.unique())]
        check_times(read(g+"_timing"),summary,keys+["size","batch"],32,n*4)
        print(g,n,"score cells,",len(samples),"windows")
    check_times(read("depth"),read("depth_summary"),["size","enc","dec","batch"],48,156)
    check_times(read("runtime"),read("runtime_summary"),["gen","mix","batch","plan"],300,129)
    assert read("runtime").rel_l2.max()<.06
    for name,count in [("kd",9),("keep14",1)]:
        a=read(name+"_samples")
        k=["size","enc","dec","arm","phase","ds"]
        assert len(a)==count*4000
        b=a.groupby(k).nmse.mean()
        np.testing.assert_allclose(b,read(name+"_results").set_index(k).sort_index().nmse,rtol=1e-6)
        assert (read(name+"_train").groupby(k[:4]).step.max()==256).all()
    z=read("kd_front")
    assert len(z)==160 and (z.wins==((z["median"]<z.median_ref)&(z.nmse<z.nmse_ref))).all()
    print("strict wins",z[z.wins][["arm","ds","batch","vs"]].values.tolist())
    a=read("paired")
    d=a.tiny_nmse-a.keep14_nmse
    assert len(d)==1000
    print("paired NMSE gain",d.mean(),t.interval(.95,len(d)-1,d.mean(),d.sem()))
    for prefix,n in [("live",7),("matched_live",3)]:
        a=read(prefix+"_requests")
        assert len(a)==n*3000 and (a.miss==(a.latency>4)).all() and (a[a.miss].nmse==1).all()
        np.testing.assert_allclose(a.end_ms-a.arrival_ms,a.latency,atol=2e-6)
        agg=a[a.id>=100].groupby(["mode","seed"]).agg(p95=("latency",lambda x:x.quantile(.95)),
            p99=("latency",lambda x:x.quantile(.99)),miss=("miss","mean"),nmse=("nmse","mean"))
        np.testing.assert_allclose(agg,read(prefix+"_seeds").set_index(["mode","seed"]).sort_index(),rtol=1e-6)
    print("OK - timings, windows, KD, queue, links")

if __name__=="__main__":
    main()
