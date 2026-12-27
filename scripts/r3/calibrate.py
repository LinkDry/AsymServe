"""Offline calibration, only on even IDs, joint time and frequency differences. No learned network or dataset ID in the score."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from itertools import combinations
OUT=Path("reports/03")
R2=Path("reports/02")
META=[
("D17","QC17",.5,16,8,64),("D18","QC18",1,16,16,64),("D19","QC19",.5,16,16,64),
("Argos_43","AC6",None,4,96,52),("Argos_56","AC7",None,4,96,52),
("RM_070703","RMC8",.5,16,4,64),("RM_070704","RMC9",.5,16,4,64),
("O1drone","DEC3",.029,16,16,64),("SionnaRT15","RTC3",2,16,8,64),
("D17CE","QF17",.067,12,8,72),("D18CE","QF18",.067,12,16,36),("D19CE","QF19",.033,16,16,72),
("RM_070703_CE","RMF8",.033,28,4,72),("RM_070704_CE","RMF9",.033,28,4,72),
("O1droneCE1","DEF3",.008,12,16,72)]
def save(x,name):
    x.to_csv(OUT/(name+".csv"),index=False,float_format="%.9g")
def auc(x,y):
    y=np.asarray(y)
    n=y.sum()
    if n==0 or n==len(y): return np.nan
    return (rankdata(x)[y].sum()-n*(n+1)/2)/n/(len(y)-n)
def profiles():
    meta=pd.DataFrame(META,columns="ds paper dt_ms paper_T paper_H paper_W".split())
    a=pd.concat([pd.read_csv(R2/f"{n}_accuracy.csv") for n in ("v2","ce")])
    a=a[(a['size']=="small")&(a['mask']<.5)][["ds","task","T","H","W","visible","total"]].merge(meta)
    a['matched']=(a['T']==a.paper_T)&(a.H==a.paper_H)&(a.W==a.paper_W)
    a['horizon_ms']=np.where(a.task=="temporal",4*a.dt_ms,np.nan)
    save(a,"protocol")
    x=pd.concat([pd.read_csv(R2/f"{n}_samples.csv") for n in ("v2","ce")])
    x=x[x["mask"]<.5].merge(a)
    x['gain']=x.small-x.base
    x['ls']=x.little-x.small
    rows=[]
    for keys,z in x.groupby(["task","T","H","W"]):
        cal=z[z.id%2==0]
        cuts=[np.quantile(cal[f],np.arange(1,9)/9) for f in ("time_diff","freq_diff")]
        def code(frame):
            return 9*np.searchsorted(cuts[0],frame.time_diff)+np.searchsorted(cuts[1],frame.freq_diff)
        idx=code(cal)
        pred=code(z)
        for j in range(81):
            g=cal[idx==j]
            fallback=cal[idx//9==j//9]
            if len(fallback)==0: fallback=cal
            vals=[(v.sum()+5*b.mean())/(len(v)+5) for v,b in (
                (g.gain,fallback.gain),(g.ls,fallback.ls),(g.gain<0,fallback.gain<0))]
            rows.append([*keys,j,np.r_[cuts[0],np.inf][j//9],np.r_[cuts[1],np.inf][j%9],len(g),*vals])
            x.loc[z.index[pred==j],["score","ls_score","risk"]]=vals
        x.loc[z.index,"meta"]=cal.gain.mean()
    save(pd.DataFrame(rows,columns="task T H W bin time_upper freq_upper n gain ls risk".split()),"bins")
    tests=[]
    mix=x[((x.ds.isin(["D17","D18","D19","RM_070703"]))&(x.task=="temporal"))|x.ds.str.startswith("Argos")]
    groups=[("all",x),("cell",mix)]+list(x.groupby("task"))+[(d+"-"+t,z) for (d,t),z in x.groupby(["ds","task"])]
    for name,z in groups:
        cal=z[z.id%2==0]
        u=z[z.id%2==1]
        q=cal.gain.quantile(.75)
        high=u.gain>=q
        k=len(u)//4
        for f in ["time_diff","freq_diff","power_cv","power","meta","score"]:
            sign=1 if auc(cal[f],cal.gain>=q)>=.5 else -1
            if f in ("meta","score"):sign=1
            ranked=u.sample(frac=1,random_state=97).sort_values(f,ascending=sign<0,kind="stable")[:k]
            tests.append([name,f,len(u),sign,u.gain.mean(),(u.gain<0).mean(),q,auc(sign*u[f],high),
                          auc(-sign*u[f],u.gain<0),auc(u.risk,u.gain<0),ranked.gain.mean(),
                          (ranked.gain<0).mean(),ranked.ds.str.startswith("Argos").mean(),
                          (u.score>0).mean(),u.gain.where(u.score>0,0).mean()])
    save(pd.DataFrame(tests,columns="group feature n sign gain negative cut auc neg_auc risk_auc top_gain top_negative top_argos score_positive gain_positive_rule".split()),"profile")

def selector():
    a=pd.read_csv(OUT/"lut.csv")
    key=["size","combo","batch","counts","plan"]
    t=a.groupby(key+[(a.rep>=2).rename("test")]).us.median().unstack().reset_index().rename(columns={False:"cal",True:"held"})
    t["selected"]=t.cal==t.groupby(key[:-1]).cal.transform("min")
    t["oracle"]=t.groupby(key[:-1]).held.transform("min")
    t["regret"]=100*(t.held/t.oracle-1)
    t["shapes"]=t.combo.str.len()
    save(t,"selector")
    u=t[t.selected]
    print(u.groupby("shapes").regret.agg(["size","mean","median",lambda x:(x==0).mean(),lambda x:(x<=5).mean()]))
    print(u[u.shapes>1].groupby(["batch","plan"]).size().unstack())
    print(pd.read_csv(OUT/"profile.csv").query('group=="cell"').round(4).to_string(index=False))
if __name__=="__main__":
    profiles()
    selector()
