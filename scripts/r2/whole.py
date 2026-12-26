"""Diagnostic random whole-batch mixing using observed costs. No queue simulation."""
from summary2 import read,save
import pandas as pd
import numpy as np
p=read("pool")
data=[]
for (task,b),x in p.groupby(["task","batch"]):
    u=x.groupby("plan")[["us","window_nmse"]].mean()
    s,r,c=(u.loc[k] for k in ("small","route","base"))
    share=(r.us-s.us)/(c.us-s.us)
    assert 0<share<1
    equal=s.window_nmse*(1-share)+c.window_nmse*share
    # Inverse empirical CDF of a mixture of two measured wall distributions.
    def mixture(q):
        vals=x[x.plan.isin(["small","base"])].sort_values("us")
        mass=vals.plan.map({"small":1-q,"base":q}).to_numpy()/(len(vals)/2)
        return vals.us.iloc[np.searchsorted(mass.cumsum(),.99)]
    data.append(dict(task=task,batch=b,mean_us=r.us,route_nmse=r.window_nmse,route_p99=x[x.plan=="route"].us.quantile(.99),
       matched_share=share,mix_nmse=equal,mix_p99=mixture(share),quarter_us=.75*s.us+.25*c.us,
       quarter_nmse=.75*s.window_nmse+.25*c.window_nmse,quarter_p99=mixture(.25)))
out=pd.DataFrame(data)
save(out,"whole_batch")
print(out.round(4).to_string(index=False))
