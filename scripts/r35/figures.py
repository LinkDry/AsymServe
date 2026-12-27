"""Measured seed means, no interpolated acceptance regions."""
import pandas as pd
import numpy as np
from analyze import D
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#94a2b3","axes.titleweight":"bold","text.color":"#19344e","axes.titlecolor":"#19344e",
    "axes.labelcolor":"#263d52","axes.titlepad":7})
NAMES={"v2":"v2","guard":"Guard","little":"Little","small":"Small","asym":"3-Queue",
       "pool":"Pool","whole":"Whole","dual":"Dual","pad":"Pad","shape":"Same shape",
       "strict":"Strict EDF","gate":"Gated split","noShadow":"No shadow","noBypass":"No bypass","edfLittle":"EDF Little"}
COL=dict(zip(NAMES,["#cb303c","#283d57","#007e74","#8263a5","#965831","#c68613","#4d93c3",
                    "#4d93c3","#9160a2","#985d30","#827675","#6f54aa","#627c93","#b1955d","#189479"]))
def save(fig,n):
    for a in fig.axes:a.grid(axis="y",alpha=.16)
    fig.savefig(D/(n+".png"),dpi=155,bbox_inches="tight")
    plt.close(fig)
def curve(a,r,pol,m,label):
    for i,p in enumerate(pol):
        z=r[r.policy==p].sort_values("rate")
        a.plot(z.rate,z[m]*(100 if m.endswith("miss") else 1),color=COL[p],lw=2.4 if p=="v2" else 1.4,
               marker="os^DvXP>"[i],ms=4.5,label=NAMES[p],ls="-" if p in ["v2","guard","little"] else "--",
               zorder=6 if p=="v2" else 3)
    a.set_xticks(sorted(r.rate.unique()))
    a.set(ylabel=label,xlabel="Nominal requests/s")
def queue(z,g):
    f,aa=plt.subplots(2,2,figsize=(10.2,6.5))
    pol=["little","small","guard","whole","pool","asym","v2"]
    if g=="B2":pol=["little","guard","dual","pad","shape","strict","v2"]
    for a,k,label in zip(aa.flat,["eff","tight99","miss","p99"],
            ["Effective NMSE","Tight P99 (ms)","Global SLO misses (%)","Overall P99 (ms)"]):
        curve(a,z[z.group==g],pol,k,label)
        if k=="miss":
            a.set_yscale("symlog",linthresh=1)
            a.set_yticks([0,.5,1,5,20,100],["0","0.5","1","5","20","100"])
            a.axhline(1,color="#777",lw=1,ls=":")
        if k in ["tight99","p99"]:
            a.set_yscale("log")
            if k=="tight99":a.axhline(2,color="#777",lw=1,ls=":")
            mx=a.get_ylim()[1]
            ticks=[n for n in [1,1.5,2,3,5,10,20,50,100,200] if n<=mx]
            a.set_yticks(ticks,[str(n) for n in ticks])
            a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    f.subplots_adjust(top=.89,wspace=.25,hspace=.39)
    f.legend(*aa[0,0].get_legend_handles_labels(),ncol=7,loc="upper center",frameon=False)
    save(f,g)

def diagnostics(z,r):
    f,axs=plt.subplots(1,3,figsize=(12.7,3.7),layout="constrained")
    for i,g in enumerate(["B1","B2"]):
        sub=r[(r.policy=="v2")&(r.group==g)]
        for j,what in enumerate(["b4","b8","bucket","bypass"]):
            axs[i].plot(sub.rate,sub[what]*100,marker="os^D"[j],lw=1.7,ms=4,
                        color=list(COL.values())[j],label=["B >= 4","B >= 8","Bucket","Bypass"][j])
        for row in sub[sub.pass99==1].itertuples():
            axs[i].scatter([row.rate],[row.b4*100],facecolor="none",edgecolor="black",s=85)
        axs[i].set(xlabel="Nominal requests/s",ylabel="Batches (%)",title=g+"   /   v2 batch mix",ylim=(-4,106))
        axs[i].legend(ncol=2,frameon=False,fontsize=8)
    sel=z[(z.group=="B1")&z.rate.isin([1200,2000,3200])]
    curve(axs[2],sel,["noShadow","noBypass","gate","edfLittle","v2"],"eff","Effective NMSE")
    axs[2].set_title("B1   /   controls")
    axs[2].legend(frameon=False,fontsize=8)
    save(f,"diagnostics")
def delta():
    z=pd.read_csv(D/"precision_by_model.csv")
    t=pd.read_csv(D/"precision_latency.csv")
    f,axs=plt.subplots(1,3,figsize=(11.6,3.5),layout="constrained")
    for j,d in enumerate(["bf16","fp16"]):
        u=z[z.dtype==d].set_index("model").loc[["little","small","base"]]
        for i,(y,label) in enumerate([("p99","P99 |NMSE shift| vs. same dtype"),("fp32_mae","Mean |NMSE shift| vs. FP32")]):
            axs[i].bar(np.arange(3)+j*.34,u[y]*1e3,.32,color=["#265784","#009889"][j],label=d.upper())
            axs[i].set_xticks(np.arange(3)+.17,["Little","Small","Base"])
            axs[i].set(title=label,ylabel="NMSE × 1000")
        v=t[(t.dtype==d)&(t.combo=="ACBR")&(t.batch==16)].set_index("model").loc[["little","small","base"]]
        axs[2].bar(np.arange(3)+j*.34,v["median"]/1000,.32,color=["#265784","#009889"][j],label=d.upper())
        axs[2].set_xticks(np.arange(3)+.17,["Little","Small","Base"])
        axs[2].set(title="Four shapes   /   batch 16",ylabel="Median (ms)")
    axs[0].legend(frameon=False)
    save(f,"precision")
def paired(z):
    f,aa=plt.subplots(1,3,figsize=(11.6,3.3),layout="constrained")
    for i,m in enumerate(["eff","tight99","miss"]):
        for j,p in enumerate(["little","guard","v2"]):
            a=z[(z.group=="B1")&(z.rate==3200)&(z.policy==p)].sort_values("seed")
            y=a[m].values*(100 if m=="miss" else 1)
            aa[i].scatter(range(1,6),y,marker="os^"[j],color=COL[p],label=NAMES[p],s=28)
        aa[i].set_xticks(range(1,6),[str(i) for i in a.seed])
        aa[i].set(title=["Effective NMSE","Tight P99 (ms)","SLO misses (%)"][i],xlabel="Test seed")
        if m=="miss":aa[i].axhline(1,color="#888",ls=":")
        if m=="tight99":aa[i].axhline(2,color="#888",ls=":")
    aa[0].legend(frameon=False,ncol=3,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.21))
    save(f,"paired")
def synchronous():
    s=pd.read_csv(D/"test/seeds.csv")
    u=s[(s.group=="B2")&(s.rate==3000)].merge(pd.read_csv(D/"test/tails.csv"))
    f,aa=plt.subplots(1,3,figsize=(11.5,3.4),layout="constrained")
    for a,m,title in zip(aa,["eff","tight_miss","control50"],["Effective NMSE","Tight SLO misses (%)","Median host control (µs)"]):
        for j,p in enumerate(["guard","dual","gate","v2"]):
            r=u[u.policy==p].sort_values("seed")
            a.scatter(np.arange(5)+.1*(j-1.5),r[m]*(100 if m=="tight_miss" else 1),
                      color=COL[p],marker="soD^"[j],label=NAMES[p],s=28)
        a.set_xticks(range(5),r.seed.astype(str))
        a.set(title=title,xlabel="Test seed")
        if m=="tight_miss": a.axhline(1,color="#777",lw=1,ls=":")
    aa[0].legend(frameon=False,ncol=2,fontsize=8)
    save(f,"sync")

if __name__=="__main__":
    import sys
    delta()
    if "numeric" not in sys.argv:
        z=pd.read_csv(D/"test/results.csv")
        for g in ["B1","B2"]:queue(z,g)
        diagnostics(z,pd.read_csv(D/"test/runtime.csv").merge(z))
        synchronous()
        paired(pd.read_csv(D/"test/seeds.csv"))
