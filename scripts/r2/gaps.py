"""Within-stratum paired differences. Calibration and evaluation use disjoint IDs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, t

OUT=Path("reports/02")
FEATURES=["time_diff","freq_diff","power_cv","power"]

def auc(x,y):
    p=y.sum()
    n=len(y)-p
    if not p or not n: return np.nan
    return (rankdata(x)[y].sum()-p*(p+1)/2)/(p*n)

def analyze(gen):
    data=pd.read_csv(OUT/f"{gen}_samples.csv")
    rows=[]
    for (ds,task,ratio),g in data.groupby(["ds","task","mask"]):
        cal=g[g.id%2==0]
        test=g[g.id%2==1]
        for a,b in [("tiny","small"),("little","small"),("small","base"),("small","large"),("tiny","little")]:
            if b not in g: continue
            val=(g[a]-g[b]).to_numpy()
            half=t.ppf(.975,len(g)-1)*val.std(ddof=1)/np.sqrt(len(g))
            early=(cal[a]-cal[b]).to_numpy()
            gain=(test[a]-test[b]).to_numpy()
            cut=np.quantile(early,.75)
            best=None
            for feature in FEATURES:
                raw=cal[feature].to_numpy()
                if np.ptp(raw)==0: continue
                c=auc(raw,early>=cut)
                if best is None or abs(c-.5)>abs(best[0]-.5): best=(c,feature)
            c,ft=best
            sign=1 if c>=.5 else -1
            x=sign*test[ft].to_numpy()
            predict=x>=np.quantile(sign*cal[ft],.75)
            top=gain>=cut
            n=len(gain)
            k=predict.sum()
            oracle=np.sort(gain)[n-k:].sum()/n
            actual=gain[predict].sum()/n
            rand=gain.mean()*k/n
            rows.append(dict(ds=ds,task=task,mask=ratio,source=a,target=b,N=len(g),gap=val.mean(),
                lo=val.mean()-half,hi=val.mean()+half,win=(val>0).mean(),gt02=(val>.02).mean(),
                q10=np.quantile(val,.1),q90=np.quantile(val,.9),feature=ft,sign=sign,
                cal_auc=max(c,1-c),auc=auc(x,top),rho=spearmanr(x,gain).statistic,
                q4=gain[x>=np.quantile(x,.75)].mean(),q1=gain[x<=np.quantile(x,.25)].mean(),
                fraction=predict.mean(),random_gain=rand,rule_gain=actual,oracle_gain=oracle,
                extra=actual-rand,**{f"auc_{v}":auc(test[v].to_numpy(),top) for v in FEATURES}))
    r=pd.DataFrame(rows)
    r.to_csv(OUT/f"{gen}_gaps.csv",index=False,float_format="%.8g")
    print(r.query('source=="small" and target=="base"')[["ds","task","mask","gap","lo","hi","feature","sign","auc","extra"]].round(4).to_string(index=False))

if __name__=="__main__":
    for gen in sys.argv[1:] or ("v1","v2","ce"): analyze(gen)
